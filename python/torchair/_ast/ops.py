from typing import List, Tuple

import torch
from torchair._ast.ast_op_support_declaration import declare_supported
from torchair._ast.core import ast
from torchair._ast.decorators import type_constriants
from torchair._ge_concrete_graph.supported_declaration import F32, Support


def load(index: int, t: torch.Tensor):
    return create_tensor(t.dtype, list(t.size()), f"tensor{index}")

def load_list(index: int, tensor_list: List[torch.Tensor]):
    return [create_tensor(t.dtype, list(t.size()), f"tensor{index}_{j}") for j, t in enumerate(tensor_list)]


@type_constriants
def create_tensor(dtype: torch.dtype, dims: List[int], tensor_name: str):
    return ast.create_tensor(tensor_name, dtype, dims)


@type_constriants
def store(output, value) -> None:
    ast.assign(output, value)


@type_constriants
def broadcast(x, size: List[int]):
    return ast.broadcast(x, size)


@type_constriants
def row_max_expand(x):
    return ast.row_max_expand(x)


@type_constriants
def row_max_single(x):
    return ast.row_max_single(x)


@type_constriants
def row_sum_single(x):
    return ast.row_sum_single(x)


@type_constriants
def row_sum_expand(x):
    return ast.row_sum_expand(x)


@type_constriants
def add(x, y):
    return ast.add(x, y)


@declare_supported(torch.ops.aten.sub.Tensor, [
    Support(F32(64, 64), F32(64, 64), F32(64, 64)),
    # Support(F32(32, 32), F32(32, 32), F32(32, 32))
])
@type_constriants
def sub(x, y):
    return ast.sub(x, y)


@type_constriants
def expand(x, y: List[int]):
    return ast.expand(x, y)


@type_constriants
def div(x, y):
    return ast.div(x, y)


@type_constriants
def exp(x):
    return ast.exp(x)


@type_constriants
def mul(x, y):
    return ast.mul(x, y)


@type_constriants
def reduce_max_expand(x, y: List[int]):
    return ast.reduce_max_expand(x, y)


@type_constriants
def reduce_max(x, y: List[int]):
    return ast.reduce_max(x, y)


@type_constriants
def matmul(x, y):
    return ast.matmul(x, y)


@type_constriants
def reduce_sum_expand(x, y: List[int]):
    return ast.reduce_sum_expand(x, y)


@type_constriants
def reduce_sum(x, y: List[int]):
    return ast.reduce_sum(x, y)


@type_constriants
def a_matmul_bt(x, y):
    return ast.a_matmul_bt(x, y)


@type_constriants
def a_matmul_b(x, y):
    return ast.a_matmul_b(x, y)


@type_constriants
def a_batch_mul_b(x, y, is_transpose=False):
    return ast.a_matmul_b(x, y, is_transpose)


@type_constriants
def reshape(x, new_shape: List[int]):
    return ast.reshape(x, new_shape)


@type_constriants
def rms_norm(x):
    return ast.rms_norm(x)


@type_constriants
def transpose(x, dim: List[int]):
    return ast.transpose(x, dim)


@type_constriants
def q_pe_rope(x, dim: List[int]):
    return ast.q_pe_rope(x, dim)


@type_constriants
def k_pe_rope(x, dim: List[int]):
    return ast.k_pe_rope(x, dim)


@type_constriants
def concat(x, y, dim: int):
    return ast.concat(x, y, dim)


@type_constriants
def scatter_update(x, y, z, dim: int):
    return ast.scatter_update(x, y, z, dim)


@type_constriants
def unsqueeze(x, dim: int):
    return ast.unsqueeze(x, dim)


@type_constriants
def softmax(x):
    return ast.softmax(x)


@type_constriants
def mul_s(x, y):
    return ast.mul_s(x, y)


@type_constriants
def set_vec_tile_shapes(shape: List[int]):
    return ast.ast_set_vec_tile_shapes(shape)


@type_constriants
def set_cube_tile_shapes(x: List[int], y: List[int], z: List[int]):
    if len(x) != 2 or len(y) != 2 or len(z) != 2:
        raise RuntimeError("vec tile shape must be 2-dim!!!")
    return ast.ast_set_cube_tile_shapes(x, y, z)


@type_constriants
def apply_rotary_pos_emb(q, k, cos, sin, position_ids, qembed, kembed, unsqueeze_dim: int = 1,
                         rope_tile_shape_config: List[int] = None):
    return ast.apply_rotary_pos_emb(q, k, cos, sin, position_ids, qembed, kembed, unsqueeze_dim, rope_tile_shape_config)


@type_constriants
def cast(x, dtype: torch.dtype):
    return ast.cast(x, dtype)


@type_constriants
def reciprocal(x):
    return ast.reciprocal(x)


@type_constriants
def vector_max(x, y):
    return ast.vector_max(x, y)


@type_constriants
def view(x, shape: List[int], offset: List[int]):
    return ast.view(x, shape, offset)


@type_constriants
def assemble(tensors: List[Tuple[int, List[int]]]):
    return ast.assemble(tensors)


@type_constriants
def all_gather(tensor, group: str):
    return ast.all_gather(tensor, group)