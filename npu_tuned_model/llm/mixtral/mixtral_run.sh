#!/bin/bash

python -m torch.distributed.launch --nproc_per_node=2 scripts/benchmark_mixtral.py --model_path "/npu/d00564369/mixtral_2p_benchmark" --execute_mode eager