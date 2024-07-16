import torch
from torch.distributed.distributed_c10d import _world
from torch.library import Library


npu_define_lib = Library("npu_define", "DEF")


def convert_reduce_op(op):
    if isinstance(op, str):
        return op
    # 无法使用map类型的表驱动，因为torch2.1版本中symbolic_convert中的BUILD_MAP无法处理C++枚举类型的ReduceOp
    if op is torch.distributed.ReduceOp.SUM:
        return "sum"
    elif op is torch.distributed.ReduceOp.AVG:
        return "avg"
    elif op is torch.distributed.ReduceOp.PRODUCT:
        return "product"
    elif op is torch.distributed.ReduceOp.MIN:
        return "min"
    elif op is torch.distributed.ReduceOp.MAX:
        return "max"
    elif op is torch.distributed.ReduceOp.BAND:
        return "bor"
    elif op is torch.distributed.ReduceOp.BXOR:
        return "bxor"
    else:
        raise ValueError(f"Unsupported reduce op: {op}")


def npu_allreduce_patch_dist(tensor, op="sum", group=None, async_op=False):
    op = convert_reduce_op(op)
    if group is None:
        tensor.copy_(torch.distributed._functional_collectives.all_reduce(tensor, op, _world.default_pg))
    else:
        tensor.copy_(torch.distributed._functional_collectives.all_reduce(tensor, op, group))
