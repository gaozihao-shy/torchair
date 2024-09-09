#!/bin/bash

export WORLD_SIZE=8

for((i=0; i<${WORLD_SIZE}; i++))
do
    export LOCAL_RANK=$i
    python scripts/split_weight.py --model-path "path_to_mixtral_model_origin" --output-path "path_to_mixtral_model_after_tp"
done

