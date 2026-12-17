#!/bin/bash
# Sequential re-run of failed GT arms (one model at a time, no OOM races)
S=/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/exps/exp10/src/gt_probe_generic.py
R=/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/exps/results
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
M=/media/4T/yuntaonie/models
H=/media/4T/yuntaonie/models_heldout
for SPEC in "$M/Qwen2.5-7B-base|" "$M/Qwen2-7B-Instruct|" "$M/Meta-Llama-3.1-8B-Instruct|" "$M/Qwen3-8B|" "$H/InternLM2.5-7B-Chat|trc"; do
  MODEL=${SPEC%%|*}; TRC=${SPEC##*|}
  for KV in bf16 fp8; do
    EXTRA=""; [ "$TRC" = "trc" ] && EXTRA="--trust-remote-code"
    CUDA_VISIBLE_DEVICES=4 python3 $S --model "$MODEL" --kv $KV $EXTRA \
      --out $R/exp10_gt16.jsonl >> $R/exp10_gt16.log 2>&1
  done
done
echo GT_FIX_DONE >> $R/exp10_queue.log
