#!/bin/bash

export WORLD_SIZE=8

for((i=0; i<${WORLD_SIZE}; i++))
do
    export LOCAL_RANK=$i
    python scripts/split_weight.py --model_path "/npu/d00564369/Mixtral-8x7B-v0.1" --output_path "/npu/d00564369/mixtral_${WORLD_SIZE}p_benchmark_with_gmm_qkv"
done

