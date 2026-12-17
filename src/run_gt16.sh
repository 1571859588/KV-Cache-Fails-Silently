#!/bin/bash
# Uniform ground-truth full-FP8 gaps: 12 checkpoints x {bf16, fp8}
S=/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/exps/exp10/src/gt_probe_generic.py
R=/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/exps/results
OUT=$R/exp10_gt16.jsonl
M=/media/4T/yuntaonie/models
H=/media/4T/yuntaonie/models_heldout
C=/home/yuntaonie/yuntaonie/nyt/gpu-infra/experiments/common/models/Qwen2.5-7B-Instruct
run() { # gpu model trust
  for KV in bf16 fp8; do
    EXTRA=""; [ "$3" = "trc" ] && EXTRA="--trust-remote-code"
    CUDA_VISIBLE_DEVICES=$1 python3 $S --model "$2" --kv $KV $EXTRA \
      --out $OUT >> $R/exp10_gt16.log 2>&1
  done
  echo "GT16_DONE $2" >> $R/exp10_queue.log
}
case "$1" in
  a) run 1 "$C" ;;
  b) run 2 "$M/Qwen2.5-7B-base"; run 2 "$M/Qwen2-7B-Instruct" ;;
  c) run 4 "$M/DeepSeek-R1-Distill-Qwen-7B"; run 4 "Qwen/Qwen2.5-3B-Instruct" ;;
  d) run 1 "$H/Qwen2.5-1.5B"; run 1 "$H/Qwen2.5-0.5B" ;;
  e) run 2 "$M/Meta-Llama-3.1-8B-Instruct"; run 2 "$M/Qwen3-8B" ;;
  f) run 4 "$H/Phi-3-mini-4k-instruct"; run 4 "$H/Yi-1.5-6B" ;;
  g) run 1 "$H/InternLM2.5-7B-Chat" trc ;;
esac
