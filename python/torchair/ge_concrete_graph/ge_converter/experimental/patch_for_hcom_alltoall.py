import torch
from torchair._ge_concrete_graph.ge_converter.experimental.hcom_alltoall import npu_all_to_all_patch_dist

__all__ = []

torch.distributed.all_to_all = npu_all_to_all_patch_dist
