"""Models, datasets, and method names used throughout the experiments."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from imitateuq import config


@dataclass(frozen=True)
class ModelSpec:
    name: str  # directory name under IMITATEUQ_MODELS
    family: str
    chat_template_kwargs: dict = field(default_factory=dict)
    judge_request_kwargs: dict = field(default_factory=dict)  # extra request fields when served as a judge
    probes_from: str = ""  # backbone whose trained probes and feature dimensions this alias reuses

    @property
    def path(self) -> Path:
        return config.MODELS_ROOT / self.name


BACKBONES = {
    "llama": ModelSpec("Llama-3.1-8B-Instruct", "llama"),
    "qwen8b": ModelSpec("Qwen3-8B", "qwen", chat_template_kwargs={"enable_thinking": False}),
    # The same model with thinking enabled (long reasoning traces); the thinking becomes context of the response.
    "qwen8b-think": ModelSpec("Qwen3-8B", "qwen", chat_template_kwargs={"enable_thinking": True}),
    "ministral": ModelSpec("Ministral-8B-Instruct-2410", "mistral"),
    # Scale study (reduced protocol): a smaller and a larger Qwen3, thinking disabled as for qwen8b.
    "qwen1.7b": ModelSpec("Qwen3-1.7B", "qwen", chat_template_kwargs={"enable_thinking": False}),
    "qwen32b": ModelSpec("Qwen3-32B", "qwen", chat_template_kwargs={"enable_thinking": False}),
    # Sampled decoding: one T=1.0 sample per question (generate --flat_samples 1 --temperature 1.0), kept apart from
    # the greedy responses and scored by the probes trained on the greedy responses of the base backbone.
    "llama-t1": ModelSpec("Llama-3.1-8B-Instruct", "llama", probes_from="llama"),
    "qwen8b-t1": ModelSpec("Qwen3-8B", "qwen", chat_template_kwargs={"enable_thinking": False}, probes_from="qwen8b"),
    "ministral-t1": ModelSpec("Ministral-8B-Instruct-2410", "mistral", probes_from="ministral"),
}

JUDGES = {
    # Main judge, from a different family than every backbone. Its reference-free outputs are the imitation targets.
    "gptoss": ModelSpec("gpt-oss-20b", "openai", judge_request_kwargs={"reasoning_effort": "low"}),
    # Judge swap at inference (imitation keeps the main judge): a stronger judge, at low and high reasoning effort,
    # and a judge from another model family (Qwen3-8B in thinking mode).
    "gptoss120b": ModelSpec("gpt-oss-120b", "openai", judge_request_kwargs={"reasoning_effort": "low"}),
    "gptoss120b-high": ModelSpec("gpt-oss-120b", "openai", judge_request_kwargs={"reasoning_effort": "high"}),
    "qwen3judge": ModelSpec("Qwen3-8B", "qwen", chat_template_kwargs={"enable_thinking": True}),
    # Black-box API judge (Anthropic Messages API, no log-probabilities): imitateuq.pipeline.judge_api.
    "haiku": ModelSpec("claude-haiku-5-5", "anthropic"),
    # Second correctness labeler (label robustness).
    "qwen4b": ModelSpec("Qwen3-4B-Instruct-2507", "qwen"),
}

MAIN_JUDGE = "gptoss"
SECOND_LABEL_JUDGE = "qwen4b"
VERDICT_EDGES = (0.25, 0.85, 0.97)  # level edges of the judge's verbalized verdict (clusters of its probabilities)

# role: "id" = the labeled source, "ood" = a target dataset (no correctness labels in probe training).
# label: "judge" = correctness from the main judge, "em" = exact/answer matching (no judge involved).
DATASETS = {
    "hotpotqa": {"dir": "hotpot_qa", "role": "id", "label": "judge"},
    "musique": {"dir": "MuSiQue", "role": "ood", "label": "judge"},
    "strategyqa": {"dir": "StrategyQA", "role": "ood", "label": "em"},
    "babi": {"dir": "babi", "role": "ood", "label": "judge"},
    "gsm8k": {"dir": "gsm8k", "role": "ood", "label": "em"},
    "math500": {"dir": "math500", "role": "ood", "label": "em"},
}
SOURCE_DATASET = "hotpotqa"  # the only dataset with correctness labels in probe training
OOD_DATASETS = [d for d, v in DATASETS.items() if v["role"] == "ood"]  # the five target datasets
POOL_DATASETS = ["musique", "babi", "gsm8k", "math500", "strategyqa"]  # unlabeled train pools, in training order
# Closed-book QA benchmarks outside training and imitation (frozen probes). They are registered only with
# IMITATEUQ_UNSEEN=1, so every default dataset list stays the six benchmarks above.
UNSEEN_DATASETS = {
    "trivia": {"dir": "trivia_qa", "role": "unseen", "label": "judge"},
    "nqopen": {"dir": "nq_open", "role": "unseen", "label": "judge"},
    "popqa": {"dir": "PopQA", "role": "unseen", "label": "judge"},
}
if os.environ.get("IMITATEUQ_UNSEEN") == "1":
    DATASETS.update(UNSEEN_DATASETS)
# Unlabeled adaptation: the train questions of further benchmarks join the pools (e.g. IMITATEUQ_UNSEEN=1 with
# IMITATEUQ_POOL_EXTRA=trivia,nqopen,popqa). Unset by default, so the pools stay the five target datasets above.
POOL_DATASETS += [d for d in os.environ.get("IMITATEUQ_POOL_EXTRA", "").split(",") if d]


def probe_backbone(backbone: str) -> str:
    """The backbone whose trained probes and feature dimensions ``backbone`` uses (itself unless an alias)."""
    spec = BACKBONES.get(backbone)
    return spec.probes_from if spec is not None and spec.probes_from else backbone


# Methods of the main comparison: (group, [(key, tier, display name)]). pipeline.evaluate scores each method whose
# predictions exist under preds/. Tier A uses no external model at inference; tier B may query a judge or reward model.
BASELINE_GROUPS = [
    ("Single-response, unsupervised", [("mcp", "tier_a", "MCP"), ("ppl", "tier_a", "Perplexity"), ("mte", "tier_a", "MTE"), ("ccp", "tier_a", "CCP")]),
    ("Extra backbone calls", [("cotuq", "tier_a", "CoT-UQ"), ("se", "tier_a", "Semantic Entropy"), ("selfcheck", "tier_a", "SelfCheckGPT")]),
    (
        "Supervised probes",
        [
            ("saplma", "tier_a", "SAPLMA"),
            ("factoscope", "tier_a", "Factoscope (adapted)"),
            ("lookback", "tier_a", "Lookback Lens"),
            ("uhead", "tier_a", "UHead"),
            ("meanpool-mlp", "tier_a", "MeanPool-MLP"),
            ("attnpool-mlp", "tier_a", "AttnPool-MLP"),
        ],
    ),
    ("External verifier", [("judge-step", "tier_b", "Judge-Step"), ("judge-final", "tier_b", "Judge-Final"), ("rm", "tier_b", "Reward Model")]),
]
TIER_A_BASELINES = [k for _, ms in BASELINE_GROUPS for k, t, _ in ms if t == "tier_a"]
TIER_B_BASELINES = [k for _, ms in BASELINE_GROUPS for k, t, _ in ms if t == "tier_b"]

# Run and result keys.
FINAL_PROBE = "jip"  # the judge-imitating probe: imitation on the labeled source and the unlabeled pools (imitateuq.probes.PROBES)
SOURCE_PROBE = "jip-source"  # the same probe trained with imitation on the labeled source only
EXTRA_PROBES = ("saplma",)  # the second probe, whose score joins the evidence
IMITATEUQ_JUDGE = "jip-judge"  # ImitateUQ + Judge: probe + calibrator on the evidence and one reference-free judge call
IMITATEUQ = "jip"  # ImitateUQ (judge-free): no external model at inference
