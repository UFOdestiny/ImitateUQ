#!/usr/bin/env bash
# End-to-end run for all backbones: data preparation, generation, main-judge annotations and unlabeled pools,
# probe training, then the evaluation of ImitateUQ and ImitateUQ + Judge on test and test2 and of judge-call routing.
set -euo pipefail
source "$(dirname "$0")/common.sh"
"$PY" -m imitateuq.pipeline.prepare_data --pools 2000,6000
serve gpt-oss-20b $JUDGE_PORT $JUDGE_GPU 0.85
for bb in $BACKBONES; do
  scripts/run_backbone.sh $bb gen &   # GPU $GEN_GPU, overlaps with judging of the previous backbone
  GEN_PID=$!
  [ -n "${PREV:-}" ] && scripts/run_backbone.sh $PREV judge
  wait $GEN_PID
  PREV=$bb
done
scripts/run_backbone.sh $PREV judge
for bb in $BACKBONES; do scripts/run_backbone.sh $bb pools; done  # pool generation needs $GEN_GPU as well
stop_server
for bb in $BACKBONES; do scripts/run_backbone.sh $bb probes; done
for bb in $BACKBONES; do
  for split in test test2; do cpu imitateuq.pipeline.evaluate --backbone $bb --split $split > "$IMITATEUQ_LOGS/evaluate_${bb}_$split.log" 2>&1 & done
  cpu imitateuq.pipeline.route --backbone $bb > "$IMITATEUQ_LOGS/route_$bb.log" 2>&1 &
done
wait
stamp "main run done"
