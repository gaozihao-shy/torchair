from torchair.ge_concrete_graph.ge_graph import Tensor, is_sym, DataType
from . import ge_apis as ge


def is_contiguous(stride, shape):
    if len(stride) != len(shape):
        return False
    if stride[-1] != 1:
        return False
    for i in range(len(shape) - 1):
        if stride[i] != stride[i + 1] * shape[i + 1]:
            return False
    return True


def compute_contiguous_stride(npu_shape):
    npu_stride = [1]
    for i in reversed(npu_shape):
        npu_stride.insert(0, npu_stride[0] * i)
    npu_stride.pop(0)
    return npu_stride


def get_sym_node_from_graph_inputs(symbol_dim, graph_inputs):
    for input in graph_inputs:
        if input.symsize is None:
            continue
        find_sym_in_inputs = False
        for dim_idx, dim_val in enumerate(input.symsize):
            if is_sym(dim_val) and dim_val == symbol_dim:
                find_sym_in_inputs = True
                return ge.Gather(ge.Shape(input, dtype=DataType.DT_INT32), dim_idx)
        if not find_sym_in_inputs:
            raise AssertionError("unsupported case for reshape.")


def build_reshape_node(npu_input, meta_input, graph_inputs):
    if all([not is_sym(meta_dim) for meta_dim in meta_input.size()]):
        return ge.Reshape(npu_input, ge.Const(meta_input.size(), dtype=DataType.DT_INT64))

    target_shape = []
    for meta_dim in meta_input.size():
        if not is_sym(meta_dim):
            target_shape.append(ge.Const(meta_dim, dtype=DataType.DT_INT64))
        else:
            target_shape.append(get_sym_node_from_graph_inputs(meta_dim, graph_inputs))
    return ge.Reshape(npu_input, ge.Pack(target_shape, N=len(target_shape), axis=0))


def contiguous(npu_input, meta_input, graph_inputs):
    # todo: why we need check symsize is None ?
    if not isinstance(npu_input, Tensor) or is_sym(meta_input) or npu_input.symsize is None:
        return npu_input

    npu_shape = npu_input.symsize
    npu_stride = compute_contiguous_stride(npu_shape)
    meta_shape = list(meta_input.size())
    meta_stride = list(meta_input.stride())
    meta_offset = int(meta_input.storage_offset())
    if meta_shape == npu_shape and meta_stride == npu_stride and meta_offset == 0:
        return npu_input

    if is_contiguous(meta_stride, meta_shape):
        npu_input = build_reshape_node(npu_input, meta_input, graph_inputs)
    else:
        # check transpose and slice
        raise AssertionError

    return npu_input
