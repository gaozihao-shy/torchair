#!/bin/bash

python3 -m torch.distributed.launch --nproc_per_node=8 scripts/benchmark_mixtral.py --model_path "/npu/d00564369/Mixtral-8x7B-v0.1"W --execute_mode eager