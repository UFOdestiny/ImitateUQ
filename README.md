# ImitateUQ

Code for the paper *Usable Information–Guided Judge-Imitating Probes for Uncertainty Quantification in LLM Reasoning*.

ImitateUQ estimates the probability that the final answer of a chain-of-thought response is correct. A usable-information
decomposition shows what a reference-free LLM judge adds beyond a probe on the generator's internal states: the
result of computation that the probe does not perform. ImitateUQ therefore trains the probe to imitate the judge's
outputs on unlabeled questions, keeps correctness labels for a separate head, and needs no judge call at inference.
When judge calls are available, it spends them on the responses where a call is expected to add the most information.

![ImitateUQ framework](assets/framework.png)

- **Judge-imitating probes (JIP).** A probe on frozen hidden states of the backbone (a token branch and a layer branch
  fused by a gate) has three heads. The correctness head gives the score $s$ and is trained on correctness labels
  only. The verdict head predicts the judge's verdict level $q(L \mid \mathbf h)$, and the step head predicts the
  judge's label of each reasoning step. Both imitation heads need no correctness label, so they also learn from
  unlabeled questions of the target datasets. The judge (gpt-oss-20b) is called only to build the training targets.
- **Information gain-guided calibration (IGC).** A calibrator fit on each target's validation split maps the judge-free evidence
  (the score, the imitation outputs, chain features and the score of a second probe, SAPLMA) to a calibrated
  confidence: this is **ImitateUQ**. **ImitateUQ + Judge** adds the output of one reference-free judge call. Under
  a call budget, information-gain routing sends the responses with the largest expected information gain to the
  judge and scores the others with ImitateUQ.

## Contents

The repository covers the full pipeline of ImitateUQ: data preparation, greedy generation, judge annotation, feature
extraction, probe training, and the evaluation of ImitateUQ and ImitateUQ + Judge on the six benchmarks (test and
Test-2). It also runs information-gain routing under a call budget, the probe ablations, judge swaps at inference, a
second correctness labeler, closed-book QA, label-free adaptation to it, and sampled responses.

## Installation

You need Python 3.10 or newer and a CUDA build of PyTorch. From the repository root:

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

The package is imported in place, so run every command from the repository root (`python -m imitateuq.<module>`).

## Configuration

`.env` holds all paths, devices and credentials; see [`.env.example`](.env.example). Variables exported in the
shell take precedence, and relative paths resolve against the repository root.

```dotenv
IMITATEUQ_ARTIFACTS=artifacts                          # generations, judge outputs, features, probes, results
IMITATEUQ_POOL_ARTIFACTS=${IMITATEUQ_ARTIFACTS}/pools  # 6,000-question unlabeled pools
IMITATEUQ_DATASETS=datasets
IMITATEUQ_MODELS=models
IMITATEUQ_GEN_GPU=0                                    # generation, features, probe training
IMITATEUQ_JUDGE_GPU=1                                  # judge server
```

Optional switches, all unset by default:

| Variable | Effect |
|---|---|
| `IMITATEUQ_UNSEEN=1` | Registers TriviaQA, NQ-Open and PopQA as datasets (closed-book QA) |
| `IMITATEUQ_POOL_EXTRA=trivia,nqopen,popqa` | Adds their unlabeled train questions to the imitation pools (with `IMITATEUQ_UNSEEN=1`) |
| `IMITATEUQ_EXTENSIONS=<modules>` | Comma-separated modules imported to register further probes or training methods |
| `ANTHROPIC_API_KEY` | Needed only for the Claude Haiku judge |

## Data and models

```bash
python -m imitateuq.pipeline.prepare_data --pools 2000,6000      # the six benchmarks and the unlabeled pools
python -m imitateuq.pipeline.prepare_data --only "" --unseen     # optional: TriviaQA, NQ-Open, PopQA
```

The commands download the benchmarks from the Hugging Face Hub and freeze every split under `IMITATEUQ_DATASETS`
with fixed seeds:
- **Benchmarks:** HotpotQA, MuSiQue, StrategyQA, bAbI, GSM8K and MATH-500. HotpotQA is the labeled source; its
  training split trains the probes. The other five are target datasets: their training questions enter only through
  the judge's outputs (up to 6,000 per dataset), and their validation splits fit the calibrator.
- **Test-2:** a second held-out test set for every benchmark except StrategyQA.
- **Closed-book QA (optional):** TriviaQA, NQ-Open and PopQA, 500 validation and 2,000 test questions each.

The docstring of [`imitateuq/pipeline/prepare_data.py`](imitateuq/pipeline/prepare_data.py) lists every split.

Place the models under `IMITATEUQ_MODELS`, one directory per model, named as in
[`imitateuq/registry.py`](imitateuq/registry.py):

| Role | Models | Registry keys |
|---|---|---|
| Backbones | Llama-3.1-8B-Instruct, Qwen3-8B (thinking disabled), Ministral-8B-Instruct-2410 | `llama`, `qwen8b`, `ministral` |
| Main judge (imitation targets, J at inference, correctness labels on free-form datasets) | gpt-oss-20b | `gptoss` |
| Judges swapped in at inference | gpt-oss-120b (low and high reasoning effort), Qwen3-8B (thinking mode), Claude Haiku 5.5 (API) | `gptoss120b`, `gptoss120b-high`, `qwen3judge`, `haiku` |
| Second correctness labeler | Qwen3-4B-Instruct-2507 | `qwen4b` |

## Running the pipeline

One backbone, all six benchmarks:

```bash
scripts/serve_model.sh gpt-oss-20b &          # judge server on IMITATEUQ_JUDGE_GPU
scripts/run_backbone.sh llama gen             # greedy generation and feature extraction
scripts/run_backbone.sh llama judge           # correctness labels, step labels and verdicts of the judge
scripts/run_backbone.sh llama pools           # unlabeled pools of the target datasets: generation, judge targets, features
scripts/run_backbone.sh llama probes          # SAPLMA and the judge-imitating probe, 10 seeds each
python -m imitateuq.pipeline.evaluate --backbone llama
python -m imitateuq.pipeline.evaluate --backbone llama --split test2
```

Every stage skips outputs that already exist, so an interrupted run can be restarted. `imitateuq.pipeline.evaluate`
fits the calibrator on the validation split of each benchmark and writes ImitateUQ (run key `jip`) and
ImitateUQ + Judge (`jip-judge`), as mean and standard deviation over the probe seeds, to
`results/<backbone>/eval.json` under `IMITATEUQ_ARTIFACTS` (`eval_test2.json` for Test-2), with a readable
`tables.md`. The metrics are accuracy, AUROC, AP (`prauc`), AURC, ECE, Brier score, NLL and Risk@90.

All three backbones, end to end (several GPU-days on two GPUs):

```bash
scripts/run_main.sh
```

### Routing under a call budget

```bash
python -m imitateuq.pipeline.route --backbone llama
```

This sends a share of the test responses (0% to 100% in steps of 10%, or `--budgets 0.3,0.5`) to the judge and scores
the others with ImitateUQ. It writes the AUROC and log-loss of routing by expected information gain, by confidence and
at random to `results/<backbone>/routing.json`.

### Probe ablations

```bash
scripts/run_extended.sh llama ablations
python -m imitateuq.pipeline.evaluate --backbone llama --probe jip-no-imitation     # writes eval_jip-no-imitation.json
```

The probes are defined in [`imitateuq/probes/__init__.py`](imitateuq/probes/__init__.py). Each run key also names the
run's checkpoint and prediction directories.

| Run key | Probe |
|---|---|
| `jip` | Judge-imitating probe: imitation on the labeled source and on up to 6,000 unlabeled questions per target dataset (the paper's probe) |
| `jip-source` | Imitation on the labeled source only |
| `jip-pool500`, `jip-pool1k`, `jip-pool2k` | Smaller unlabeled pools |
| `jip-pool-steps`, `jip-pool-verdict` | Only one imitation target on the pools |
| `jip-no-imitation` | No imitation heads and no pools |
| `saplma` | The second probe |

### Other judges and a second labeler

The probe keeps its gpt-oss-20b training; another judge only replaces the judge output $J$ at inference:

```bash
scripts/serve_model.sh gpt-oss-120b &
scripts/run_extended.sh llama judges gptoss120b
python -m imitateuq.pipeline.evaluate --backbone llama --judge gptoss120b      # writes eval_gptoss120b.json
```

The other judges are `gptoss120b-high` (same server, high reasoning effort, GSM8K and MATH-500 only), `qwen3judge`
(with `scripts/serve_model.sh Qwen3-8B`) and `haiku` (API, no server). For the second correctness labeler, serve
Qwen3-4B-Instruct-2507 and run `scripts/run_extended.sh llama labeler`; `evaluate` then re-scores every method against
its labels (`label_robustness` in `eval.json`).

### Closed-book QA, label-free adaptation, sampled responses

After `scripts/run_backbone.sh <bb> probes`, with the gpt-oss-20b server running:

```bash
scripts/run_extended.sh llama unseen     # TriviaQA, NQ-Open, PopQA answered closed-book, scored by the frozen probes
scripts/run_extended.sh llama adapt      # their 3,000 unlabeled train questions join the imitation pools (run jip-cbqa, 3 seeds)
scripts/run_extended.sh llama sampled    # one response per question at temperature 1.0 (backbone llama-t1)
IMITATEUQ_UNSEEN=1 python -m imitateuq.pipeline.evaluate --backbone llama
IMITATEUQ_UNSEEN=1 python -m imitateuq.pipeline.evaluate --backbone llama --probe jip-cbqa
python -m imitateuq.pipeline.evaluate --backbone llama-t1
```

## Repository layout

```text
imitateuq/
  config.py            dotenv loader and paths
  registry.py          backbones, judges, datasets, run and result keys
  artifacts.py         artifact layout and JSONL I/O
  data/                dataset loaders, prompts, answer matching, response parsing
  probes/              judge-imitating probe (token and layer branches, imitation heads) and SAPLMA
  training.py          probe training (correctness and imitation losses) and prediction
  samples.py           per-response records from generations, judge outputs and features
  chain_features.py    chain features u(r) and span token features
  calibrator.py        the calibrator and the scalar calibrators it builds on
  evaluation.py        evidence assembly and scoring of one evaluation cell
  routing.py           expected information gain of a judge call and routing under a budget
  metrics.py           discrimination, calibration and selective-answering metrics
  pipeline/            prepare_data, generate, judge, judge_api, features, train, evaluate, route
scripts/
  common.sh            shared setup of the drivers (configured by .env)
  serve_model.sh       OpenAI-compatible vLLM server for a judge
  run_backbone.sh      one backbone, stage by stage
  run_main.sh          all backbones, end to end, with evaluation and routing
  run_extended.sh      ablations, other judges, second labeler, closed-book QA, label-free adaptation, sampled responses
```

## License

Released under the [MIT License](LICENSE). Models and datasets keep their own licenses.
