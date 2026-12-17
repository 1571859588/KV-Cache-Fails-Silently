#!/bin/bash
# LongBench paper protocol: 9 tasks x 30 instances x 4 arms (fixed harness)
R=/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/exps/results
Q=/home/yuntaonie/yuntaonie/nyt/gpu-infra/experiments/common/models/Qwen2.5-7B-Instruct
S=/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/exps/exp10/src/longbench_eval.py
export CUDA_HOME=/usr/local/cuda-13.0
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
SETS="musique,narrativeqa,qasper,multifieldqa_en,triviaqa,hotpotqa,2wikimqa,passage_retrieval_en,samsum"
OUT="$R/exp10_longbench_paper"
rm -f "$OUT.csv" "$OUT_inst.jsonl"
for ARM in bf16 fp8 fp8_e5m2 skip0; do
  CUDA_VISIBLE_DEVICES=${LB_GPU:-1} python3 "$S" --model "$Q" --arm $ARM \
    --per-set 30 --sets "$SETS" --out "$OUT.csv" \
    >> "$R/exp10_longbench_paper.log" 2>&1
  echo "LB_ARM_DONE $ARM" >> "$R/exp10_queue.log"
done
echo LB_PAPER_DONE >> "$R/exp10_queue.log"
