#!/usr/bin/env bash
# Extended experiments of one main backbone, after scripts/run_backbone.sh <bb> probes:
#   unseen     TriviaQA, NQ-Open and PopQA answered closed-book (validation and test), scored by the frozen probes
#   adapt      the 3,000 unlabeled train questions of these benchmarks join the imitation pools; the judge-imitating
#              probe is retrained as run jip-cbqa (3 seeds), with no new correctness labels (run unseen first)
#   ablations  the probe without imitation (10 seeds), with imitation on the labeled source only, with smaller pools,
#              and with one imitation target on the pools (3 seeds each)
#   judges     the verdicts of another judge at inference (third argument: gptoss120b, gptoss120b-high, qwen3judge or
#              haiku); the probe keeps its gpt-oss-20b training
#   labeler    correctness labels of a second labeler, Qwen3-4B-Instruct-2507, on HotpotQA, MuSiQue and bAbI
#   sampled    one response per question at temperature 1.0 (up to 1,000 questions per split) as backbone <bb>-t1,
#              scored by the probes trained on the greedy responses of <bb>
# unseen and adapt need: python -m imitateuq.pipeline.prepare_data --only "" --unseen
# Model server on $JUDGE_PORT (scripts/serve_model.sh <model> &): gpt-oss-20b for unseen, adapt and sampled; the judge
# itself for judges (gpt-oss-120b or Qwen3-8B; none for haiku, which needs ANTHROPIC_API_KEY); Qwen3-4B-Instruct-2507
# for labeler; none for ablations.
# Then evaluate (fits the calibrator on each target's validation split):
#   unseen     IMITATEUQ_UNSEEN=1 python -m imitateuq.pipeline.evaluate --backbone <bb>
#   adapt      IMITATEUQ_UNSEEN=1 python -m imitateuq.pipeline.evaluate --backbone <bb> --probe jip-cbqa
#   ablations  python -m imitateuq.pipeline.evaluate --backbone <bb> --probe <run key>
#   judges     python -m imitateuq.pipeline.evaluate --backbone <bb> --judge <judge>
#   labeler    python -m imitateuq.pipeline.evaluate --backbone <bb>
#   sampled    python -m imitateuq.pipeline.evaluate --backbone <bb>-t1
# Usage: scripts/run_extended.sh <llama|qwen8b|ministral> <unseen|adapt|ablations|judges|labeler|sampled> [judge]
set -euo pipefail
source "$(dirname "$0")/common.sh"
BB=$1; STAGE=$2
LOG="$IMITATEUQ_LOGS/$BB"; mkdir -p "$LOG"
CBQA="trivia nqopen popqa"
judge() { "$PY" -m imitateuq.pipeline.judge --judge gptoss --port $JUDGE_PORT "$@"; }

case $STAGE in
unseen)
  export IMITATEUQ_UNSEEN=1
  stamp "$BB unseen"
  {
    for ds in $CBQA; do
      run $GEN_GPU imitateuq.pipeline.generate --backbone $BB --dataset $ds --splits validation,test
      for task in correct steps final_blind; do judge --task $task --backbone $BB --dataset $ds --splits validation,test; done
      run $GEN_GPU imitateuq.pipeline.features --backbone $BB --dataset $ds --splits validation,test
    done
    run $GEN_GPU imitateuq.pipeline.train --backbone $BB --methods jip,saplma --predict_only --eval_datasets trivia,nqopen,popqa
  } > "$LOG/unseen.log" 2>&1
  ;;
adapt)
  export IMITATEUQ_UNSEEN=1
  stamp "$BB adapt"
  {
    for ds in $CBQA; do
      run $GEN_GPU imitateuq.pipeline.generate --backbone $BB --dataset $ds --splits train
      for task in steps final_blind; do judge --task $task --backbone $BB --dataset $ds --splits train; done
      run $GEN_GPU imitateuq.pipeline.features --backbone $BB --dataset $ds --splits train
    done
    IMITATEUQ_POOL_EXTRA=trivia,nqopen,popqa run $GEN_GPU imitateuq.pipeline.train --backbone $BB --methods jip --tag=-cbqa \
        --seeds $SEEDS3 --eval_datasets "$(echo $DATASETS $CBQA | tr ' ' ,)"
  } > "$LOG/adapt.log" 2>&1
  ;;
ablations)
  stamp "$BB ablations"
  {
    run $GEN_GPU imitateuq.pipeline.train --backbone $BB --methods jip-no-imitation --seeds $SEEDS10
    run $GEN_GPU imitateuq.pipeline.train --backbone $BB --seeds $SEEDS3 \
        --methods jip-source,jip-pool500,jip-pool1k,jip-pool2k,jip-pool-steps,jip-pool-verdict
  } > "$LOG/ablations.log" 2>&1
  ;;
judges)
  JUDGE=${3:?judge key: gptoss120b, gptoss120b-high, qwen3judge or haiku}
  stamp "$BB judges $JUDGE"
  MODULE=judge; ARGS=(--port "$JUDGE_PORT"); TARGETS=$DATASETS
  case $JUDGE in
    gptoss120b-high) ARGS+=(--max_tokens 8192); TARGETS="gsm8k math500" ;;  # high reasoning effort: math datasets only
    qwen3judge) ARGS+=(--max_tokens 3072) ;;
    haiku) MODULE=judge_api; ARGS=() ;;
  esac
  for ds in $TARGETS; do
    "$PY" -m imitateuq.pipeline.$MODULE --judge "$JUDGE" --task final_blind --backbone $BB --dataset $ds --splits validation,test "${ARGS[@]}"
  done > "$LOG/judges_$JUDGE.log" 2>&1
  ;;
labeler)
  stamp "$BB labeler"
  for ds in hotpotqa musique babi; do
    "$PY" -m imitateuq.pipeline.judge --judge qwen4b --task correct --backbone $BB --dataset $ds --splits test --port $JUDGE_PORT
  done > "$LOG/labeler.log" 2>&1
  ;;
sampled)
  stamp "$BB sampled"
  {
    for ds in $DATASETS; do
      run $GEN_GPU imitateuq.pipeline.generate --backbone $BB-t1 --dataset $ds --splits validation,test \
          --max_samples 1000 --flat_samples 1 --temperature 1.0
      case $ds in hotpotqa|musique|babi) TASKS="correct steps final_blind" ;; *) TASKS="steps final_blind" ;; esac
      for task in $TASKS; do judge --task $task --backbone $BB-t1 --dataset $ds --splits validation,test; done
      run $GEN_GPU imitateuq.pipeline.features --backbone $BB-t1 --dataset $ds --splits validation,test
    done
    run $GEN_GPU imitateuq.pipeline.train --backbone $BB-t1 --methods jip,saplma --predict_only
  } > "$LOG/sampled.log" 2>&1
  ;;
*) echo "unknown stage $STAGE" >&2; exit 1 ;;
esac
stamp "$BB $STAGE done"
