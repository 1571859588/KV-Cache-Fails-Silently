#!/bin/bash
# LongBench safe-model contrast: Yi-1.5-6B (base, no chat template), 2 arms
R=/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/exps/results
Y=/media/4T/yuntaonie/models_heldout/Qwen2.5-1.5B
S=/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/exps/exp10/src/longbench_eval.py
export CUDA_HOME=/usr/local/cuda-13.0
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
SETS="musique,narrativeqa,qasper,multifieldqa_en,triviaqa,hotpotqa,2wikimqa,passage_retrieval_en,samsum"
OUT="$R/exp10_longbench_yi"
rm -f "$OUT.csv" "$OUT_inst.jsonl"
for ARM in bf16 fp8; do
  CUDA_VISIBLE_DEVICES=${YI_GPU:-2} python3 "$S" --model "$Y" --arm $ARM \
    --no-chat --per-set 30 --sets "$SETS" --out "$OUT.csv" \
    >> "$R/exp10_longbench_yi.log" 2>&1
done
echo LB_YI_DONE >> "$R/exp10_queue.log"
