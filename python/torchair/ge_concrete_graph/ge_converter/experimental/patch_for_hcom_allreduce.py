import torch

from torchair._ge_concrete_graph.ge_converter.experimental.hcom_allreduce import npu_allreduce_patch_dist
from torchair.core.utils import logger


__all__ = []

torch.distributed.all_reduce = npu_allreduce_patch_dist

try:
    from deepspeed import comm as dist
except:
    logger.info(f'env not import deepspeed, only patch pytorch dist api')
else:
    dist.all_reduce = npu_allreduce_patch_dist
    # Adapt deepspeed version later than v0.10.0,
    # inference_all_reduce and all_reduce have save torch backend implementation.
    dist.inference_all_reduce = npu_allreduce_patch_dist
