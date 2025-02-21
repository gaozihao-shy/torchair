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
def row_max_single(x, asix: int = -1):
    return ast.row_max_single(x, asix)


@type_constriants
def row_sum_single(x, asix: int = -1):
    return ast.row_sum_single(x, asix)


@type_constriants
def row_sum_expand(x):
    return ast.row_sum_expand(x)


@declare_supported(torch.ops.aten.add.Tensor, [
    Support(F32(64, 64), F32(64, 64), F32(64, 64))
])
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
def expand(x, data_type: str, y: List[int]):
    return ast.expand(x, data_type, y)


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
def a_batch_mul_b(data_type: str, x, y, bmm_tile_shape_config: ast.BMMTileShapeConfig = None):
    return ast.a_batch_mul_b(x, y, bmm_tile_shape_config)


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
def concat(tensor_list: List[torch.Tensor], axis: int):
    return ast.concat(tensor_list, axis)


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
                         rope_tile_shape_config: ast.RoPETileShapeConfig = None):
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
def floor(x, data_type: str):
    return ast.floor(x, data_type)


@type_constriants
def round(x, data_type: str):
    return ast.round(x, data_type)


@type_constriants
def sqrt(x):
    return ast.sqrt(x)


@type_constriants
def logical_not(x):
    return ast.logical_not(x)


@type_constriants
def duplicate(x):
    return ast.duplicate(x)


@type_constriants
def gather(x, y, axis: int):
    return ast.gather(x, y, axis)


@type_constriants
def gather_element(x, y, axis: int):
    return ast.gather_element(x, y, axis)


@type_constriants
def index_put(src, indices: List[torch.Tensor], values):
    return ast.index_put(src, indices, values)


@type_constriants
def compact(x):
    return ast.compact(x)


@type_constriants
def tensor_index(params, indices):
    return ast.tensor_index(params, indices)


@type_constriants
def scatter_update(dst, index, src, axis: int = -1):
    return ast.scatter_update(dst, index, src, axis)


@type_constriants
def sin(operand):
    return ast.sin(operand)


@type_constriants
def cos(operand):
    return ast.cos(operand)


@type_constriants
def new_compact(operand):
    return ast.new_compact(operand)


@type_constriants
def pad(old, shape: List[int]):
    return ast.pad(old, shape)


@type_constriants
def reshape(operand, dst_shape: List[int]):
    return ast.reshape(operand, dst_shape)


@type_constriants
def arg_sort(operand, axis: int):
    return ast.sin(operand, axis)


@type_constriants
def softmax_new(operand):
    return ast.sin(operand)


@type_constriants
def rms_norm_new(operand):
    return ast.rms_norm_new(operand)


@type_constriants
def rotate_half(operand):
    return ast.rotate_half(operand)


@type_constriants
def sigmoid(operand):
    return ast.sigmoid(operand)


@type_constriants
def a_mul_b(datatype: str, operand1, operand2):
    return ast.a_mul_b(datatype, operand1, operand2)


@type_constriants
def a_mul_bt(datatype: str, operand1, operand2):
    return ast.a_mul_bt(datatype, operand1, operand2)


@type_constriants
def a_mul_bt_fa2(operand1, operand2):
    return ast.a_mul_bt_fa2(operand1, operand2)


@type_constriants
def all_gather(tensor, group: str):
    return ast.all_gather(tensor, group)


@type_constriants
def reduce_scatter(input: List[torch.Tensor], group: str, op: str):
    return ast.reduce_scatter(input, group, op)


@type_constriants
def all_reduce(input, group: str, op: str):
    return ast.all_reduce(input, group, op)


@type_constriants
def all_to_all(input: List[torch.Tensor], group: str):
    return ast.all_to_all(input, group)

@type_constriants
def send(input, group: str):
    return ast.send(input, group)


@type_constriants
def recv(input, group: str):
    return ast.recv(input, group)
