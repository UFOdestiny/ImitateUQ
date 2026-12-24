"""The judge-imitating probe F_theta (paper Section 3.2, "Judge-Imitating Probes"; architecture in Appendix
"Hidden-State Probing").

Two branches read cached backbone features of a response:

* token branch: a two-layer Transformer encoder over the response tokens with a learned embedding of the
  conclusion mask (``TokenBranch``);
* layer branch: per-layer normalized hidden states at the position that predicts the first conclusion
  token and at the last conclusion token, mixed by learned softmax weights over layers.

A sigmoid gate fuses the two branches into the gated state h^b. During training, branch dropout sets the gate
to 1 (token branch only) or 0 (layer branch only) for a random half of the responses, so the fusion cannot rely
on the branch that fits the source dataset best.

The probe has three heads:

* correctness head: the score s = sigmoid(MLP_o(h^b)) (``forward``);
* verdict head: a categorical distribution q(L | h) over the four verdict levels, a linear softmax layer on h^b
  (``forward_all``);
* step head: q(z_k = 1 | h) for reasoning step k, the token branch with the step mask and the step-type
  embedding, followed by MLP_o (``step_logits``).

The verdict and step heads are trained by their negative log-likelihood (the imitation loss). The judge outputs
are needed only during training; unlabeled responses contribute the imitation loss alone. With
``imitation=False`` the probe has no verdict head, and ``step_logits`` scores a step like a conclusion.
``head_dim`` is the probe width d_h.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from imitateuq.probes.token_branch import CONCLUSION, REASONING, TokenBranch

VERDICT_LEVELS = 4  # levels of the judge's verbalized verdict (edges in imitateuq.registry.VERDICT_EDGES)


class JudgeImitatingProbe(nn.Module):
    verdict_levels = VERDICT_LEVELS
    exact_imitation = True  # unweighted, unsmoothed step-label likelihood in the imitation loss

    def __init__(
        self, feature_dim: int, hidden_size: int, n_layers: int, head_dim: int, imitation: bool = True, branch_dropout: float = 0.5, dropout: float = 0.1
    ):
        super().__init__()
        self.branch_dropout, self.imitation = branch_dropout, imitation
        self.token = TokenBranch(feature_dim, head_dim, dropout=dropout)
        self.layer_norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.layer_logits = nn.Parameter(torch.zeros(2, n_layers + 1))
        self.layer_proj = nn.Sequential(nn.Linear(2 * hidden_size, head_dim), nn.GELU(), nn.Dropout(dropout))
        self.gate = nn.Linear(2 * head_dim, head_dim)
        self.out = nn.Sequential(nn.LayerNorm(head_dim), nn.Linear(head_dim, head_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(head_dim, 1))
        if imitation:
            self.verdict = nn.Linear(head_dim, VERDICT_LEVELS)

    def layer_state(self, batch):
        x = torch.stack([batch["layers_anchor"], batch["layers_concl_last"]], dim=1).float()  # [B, 2, L+1, d]
        w = torch.softmax(self.layer_logits, dim=-1)  # [2, L+1]
        mixed = (self.layer_norm(x) * w[None, :, :, None]).sum(2)  # [B, 2, d]
        return self.layer_proj(mixed.flatten(1))

    def token_state(self, batch, span_key: str = "concl_mask", span_type: int = CONCLUSION):
        return self.token(batch["tok"], batch["attn"], batch[span_key], span_type)

    def state(self, batch, span_key: str = "concl_mask"):
        tok_h, lay_h = self.token_state(batch, span_key), self.layer_state(batch)
        g = torch.sigmoid(self.gate(torch.cat([tok_h, lay_h], -1)))
        if self.training and self.branch_dropout > 0:
            r = torch.rand(g.shape[0], 1, device=g.device)
            g = torch.where(r < self.branch_dropout / 2, torch.ones_like(g), torch.where(r < self.branch_dropout, torch.zeros_like(g), g))
        return g * tok_h + (1 - g) * lay_h

    def forward(self, batch, span_key: str = "concl_mask"):
        """Correctness-head logit of the response (span ``batch[span_key]`` is the conclusion)."""
        return self.out(self.state(batch, span_key)).reshape(-1)

    def forward_all(self, batch):
        """(correctness logit, [B, levels] verdict-level logits of the verdict head); probes with imitation only."""
        h = self.state(batch)
        return self.out(h).reshape(-1), self.verdict(h)

    def step_logits(self, batch):
        """Step-head logit of the span in ``batch["concl_mask"]`` as a reasoning step.

        With imitation, the probe reads the token-branch state of the span with the step-type embedding; without it,
        the step span is scored exactly like a conclusion.
        """
        if self.imitation:
            return self.out(self.token_state(batch, span_type=REASONING)).reshape(-1)
        return self.forward(batch)
