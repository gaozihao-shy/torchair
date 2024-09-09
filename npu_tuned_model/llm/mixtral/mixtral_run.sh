#!/bin/bash

export HCCL_OP_EXPANSION_MODE=AIV
python -m torch.distributed.launch --nproc_per_node=8 scripts/benchmark_mixtral.py --model-path "path_to_mixtral_model_after_tp" --execute-mode dynamo