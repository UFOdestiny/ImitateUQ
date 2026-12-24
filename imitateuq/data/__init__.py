"""Benchmark loaders, prompts, and response parsing."""

from imitateuq.data.babi import BAbI
from imitateuq.data.hotpotqa import HotpotQA
from imitateuq.data.math import GSM8K, MATH
from imitateuq.data.musique import MuSiQue
from imitateuq.data.strategyqa import StrategyQA
from imitateuq.data.unseen import NQOpen, PopQA, TriviaQA

LOADERS = {cls.name: cls for cls in (HotpotQA, MuSiQue, StrategyQA, BAbI, GSM8K, MATH, TriviaQA, NQOpen, PopQA)}


def load_dataset(name: str, split: str, max_samples: int = 0, root=None):
    """One split of a prepared benchmark; ``root`` overrides ``IMITATEUQ_DATASETS`` (e.g. the unlabeled pools)."""
    return LOADERS[name](split=split, max_samples=max_samples, root=root)
