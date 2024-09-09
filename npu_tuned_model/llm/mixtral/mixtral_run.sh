#!/bin/bash

# export ASCEND_HOME_PATH=/home/d00564369/Ascend/latest
python -m torch.distributed.launch --nproc_per_node=8 scripts/benchmark_mixtral.py --model_path "/npu/d00564369/mixtral_8p_benchmark_with_gmm_qkv" --execute_mode dynamo