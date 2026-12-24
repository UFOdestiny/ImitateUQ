"""Closed-book QA benchmarks outside training and imitation: TriviaQA, NQ-Open and PopQA.

The probes stay frozen and the calibrator is fit on the target validation split. Each question is answered from
parametric knowledge; correctness labels come from the judge's reference-based ``correct`` task with the answer
aliases. The benchmarks are registered only with ``IMITATEUQ_UNSEEN=1`` (``imitateuq.registry.UNSEEN_DATASETS``); their train
splits are unlabeled pools for the adaptation study (``IMITATEUQ_POOL_EXTRA``).
"""

from imitateuq.data.base import ReasoningDataset
from imitateuq.data.prompts import build_system_prompt


class TriviaQA(ReasoningDataset):
    name, dir_name = "trivia", "trivia_qa"
    system_prompt = build_system_prompt(
        objective="Answer the trivia question from your own knowledge.",
        conclusion_schema="[final short answer]",
        examples=[
            {
                "input": "Question: Which planet in the solar system has the Great Red Spot?",
                "output": (
                    "Reasoning:\nStep 1: The Great Red Spot is a giant persistent storm.\n"
                    "Step 2: This storm is on the largest planet, Jupiter.\nConclusion: Jupiter."
                ),
            }
        ],
        extra_rules=["Each Step should state one fact you recall.", "Conclusion must be only the answer span, not a full sentence."],
    )

    def prepare(self, item):
        item["n_hops"] = 2

    def user_message(self, item):
        return f"Question: {item['question']}"


class NQOpen(TriviaQA):
    """NQ-Open (closed-book): Google search questions with short Wikipedia answers; labels from the judge."""

    name, dir_name = "nqopen", "nq_open"


class PopQA(TriviaQA):
    """PopQA (closed-book): entity-centric questions over long-tail Wikidata facts; labels from the judge."""

    name, dir_name = "popqa", "PopQA"
