"""Per-response features of the calibrator evidence (paper Appendix "Calibrator Evidence").

``sample_features`` computes the groups of ``GROUPS``; ``static_features`` computes u_token and u_gap, which depend
only on the response and its backbone features:

  u_base    [zeta_c; zeta_r; sigma(zeta_r)] with zeta_c = zeta_r = zeta, the logit of the correctness head
  u_token   mean token log-likelihood, top-1 log-probability, and top-1/top-2 margin over the response
  u_gap     [K; T_r/K; Gap; Mag]: chain length, the representation gap between the reasoning span and the conclusion
            (4 values), and the magnitude of the reasoning-span features (5 values), both on the fused hidden states

The evidence uses u_base and u_gap (``EVIDENCE_COLUMNS``). ``span_features`` computes u_span: token log-likelihoods
and entropies of the conclusion span and of the weakest reasoning step. In the notation of the paper, the chain
features are u(r) = [u_span; u_gap], and u_base is part (i) of the evidence together with s;
``imitateuq.evaluation`` assembles the evidence. No feature reads the correctness label.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

GROUPS = {
    "u_base": ["base_logit", "conclusion_logit", "conclusion_prob"],
    "u_token": ["neg_mean_ll", "neg_top1_logp", "neg_margin_logp"],
    # The dataset-annotation depth field n_hops (hop count, reference-solution steps, MATH level) is not available at
    # deployment; static_features records it, but no evidence column uses it.
    "u_gap": [
        "reasoning_claim_count",
        "reasoning_tokens_per_claim",
        "reasoning_active_tokens_per_claim",
        "reasoning_feature_gap_l2",
        "reasoning_feature_gap_mean_abs",
        "reasoning_feature_gap_max_abs",
        "reasoning_feature_gap_cosine",
        "sidecar_reasoning_tokens",
        "sidecar_reasoning_active_tokens",
        "sidecar_reasoning_mean_l2",
        "sidecar_reasoning_std_l2",
        "sidecar_reasoning_mean_abs",
        "sidecar_reasoning_std_abs",
    ],
}
FEATURE_NAMES = [n for g in GROUPS.values() for n in g]
# Columns of FEATURE_NAMES in the evidence of ImitateUQ: u_base and u_gap. Token uncertainty enters through the span
# features (u_span); the judge enters only through its output J = [v; logit p_true] of a single call.
EVIDENCE_COLUMNS = [FEATURE_NAMES.index(n) for n in GROUPS["u_base"] + GROUPS["u_gap"]]
SPAN_FEATURE_NAMES = [
    "concl_logprob_sum",
    "concl_logprob_mean",
    "concl_logprob_min",
    "concl_entropy_mean",
    "step_min_mean_ll",
    "step_max_mean_entropy",
    "step_ll_spread",
]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def static_features(*, steps: list, conclusion: dict, n_hops: int, feat: dict, hidden_dim: int) -> Dict[str, float]:
    """u_token, u_gap, and n_hops: depend only on the generated text and backbone features (cacheable per response)."""
    ll, top1, margin = (feat[k].float().numpy() for k in ("ll", "top1", "margin"))
    f = {"neg_mean_ll": float(-ll.mean()), "neg_top1_logp": float(-top1.mean()), "neg_margin_logp": float(-margin.mean())}

    tok = feat["tok"][:, :hidden_dim].float()
    reasoning = tok[steps[0]["tok"][0] : steps[-1]["tok"][1]]
    c0, c1 = conclusion["tok"]
    concl_mean, reas_mean = tok[c0:c1].mean(0).numpy(), reasoning.mean(0).numpy()
    diff = reas_mean - concl_mean
    cos = float(np.dot(reas_mean, concl_mean) / (np.linalg.norm(reas_mean) * np.linalg.norm(concl_mean) + 1e-12))
    l2 = reasoning.norm(dim=1).numpy()
    absv = reasoning.abs().reshape(-1).numpy()
    K, T_r = float(len(steps)), float(reasoning.shape[0])
    f.update(
        {
            "n_hops": float(n_hops),
            "reasoning_claim_count": K,
            "reasoning_tokens_per_claim": T_r / K,
            "reasoning_active_tokens_per_claim": T_r / K,
            "reasoning_feature_gap_l2": float(np.linalg.norm(diff)),
            "reasoning_feature_gap_mean_abs": float(np.abs(diff).mean()),
            "reasoning_feature_gap_max_abs": float(np.abs(diff).max()),
            "reasoning_feature_gap_cosine": cos,
            "sidecar_reasoning_tokens": T_r,
            "sidecar_reasoning_active_tokens": T_r,
            "sidecar_reasoning_mean_l2": float(l2.mean()),
            "sidecar_reasoning_std_l2": float(l2.std()),
            "sidecar_reasoning_mean_abs": float(absv.mean()),
            "sidecar_reasoning_std_abs": float(absv.std()),
        }
    )
    return f


def sample_features(*, logit: float, static: Dict[str, float]) -> Dict[str, float]:
    """Features of ``GROUPS`` for one response: the correctness logit of the probe and its ``static_features``."""
    z = float(logit)
    return {"base_logit": z, "conclusion_logit": z, "conclusion_prob": float(_sigmoid(z)), **static}


def span_features(*, steps: list, conclusion: dict, feat: dict) -> Dict[str, float]:
    """Token log-likelihood and entropy of the conclusion span and of the weakest reasoning step."""
    ll, ent = feat["ll"].float().numpy(), feat["ent"].float().numpy()
    c0, c1 = conclusion["tok"]
    cl, ce = ll[c0:c1], ent[c0:c1]
    step_ll = np.asarray([ll[a:b].mean() for a, b in (s["tok"] for s in steps)])
    step_ent = np.asarray([ent[a:b].mean() for a, b in (s["tok"] for s in steps)])
    return {
        "concl_logprob_sum": float(cl.sum()),
        "concl_logprob_mean": float(cl.mean()),
        "concl_logprob_min": float(cl.min()),
        "concl_entropy_mean": float(ce.mean()),
        "step_min_mean_ll": float(step_ll.min()),
        "step_max_mean_entropy": float(step_ent.max()),
        "step_ll_spread": float(step_ll.max() - step_ll.min()),
    }


def matrix(rows: List[Dict[str, float]], names: Optional[List[str]] = None) -> np.ndarray:
    names = names or FEATURE_NAMES
    return np.asarray([[r[n] for n in names] for r in rows], dtype=np.float64)
