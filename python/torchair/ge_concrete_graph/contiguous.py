import copy
from math import perm
import sympy
from torchair.ge_concrete_graph.ge_graph import Tensor, is_sym, DataType
from . import ge_apis as ge

param_needtranspose = False
param_needstridedslice = False
param_needreshape =False


def is_contiguous(stride, shape):
    if len(stride) != len(shape):
        return False
    if stride[-1] != 1:
        return False
    for i in range(len(shape) - 1):
        if stride[i] != stride[i + 1] * shape[i + 1]:
            return False
    return True


def gen_contiguous_storagesize(shapes):
    if not isinstance(shapes, (tuple, list)):
        raise AssertionError(f"Invalid shape type:{type(shapes)} to generate contiguous stride.")
    
    if not shapes:
        return []
    storage_size = [1]
    for i in shapes:
        storage_size[0] *= i
    return storage_size


def gen_contiguous_stride(shapes):
    if not isinstance(shapes, (tuple, list)):
        raise AssertionError(f"Invalid shape type:{type(shapes)} to generate contiguous stride.")

    if not shapes:
        return []
    strides = [1]
    for i in reversed(shapes[1:]):
        strides.insert(0, strides[0] * i)
    return strides


def get_sym_node_from_graph_inputs(npu_input, symbol_dim, graph_inputs):
    for input in graph_inputs:
        if input.symsize is None:
            continue
        find_sym_in_inputs = False
        for dim_idx, dim_val in enumerate(input.symsize):
            if is_sym(dim_val) and dim_val == symbol_dim:
                find_sym_in_inputs = True
                return ge.Gather(ge.Shape(input, dtype=DataType.DT_INT32), dim_idx)
    for dim_idx, dim_val in enumerate(npu_input.symsize):
        if is_sym(dim_val) and dim_val == symbol_dim:
            find_sym_in_inputs = True
            return ge.Gather(ge.Shape(npu_input, dtype=DataType.DT_INT32), dim_idx)
    if not find_sym_in_inputs:
        raise AssertionError("unsupported case for reshape.")


def build_slice_node(npu_input, offsets, dstsliceshape, graph_inputs):
    if all([not sympy.simplify(str(meta_dim)).has(sympy.Symbol) for meta_dim in dstsliceshape]):
        return ge.Slice(npu_input, offsets, ge.Const(dstsliceshape, dtype=DataType.DT_INT64))
    
    target_shape = []
    for meta_dim in dstsliceshape:
        if not sympy.simplify(str(meta_dim)).has(sympy.Symbol):
            target_shape.append(ge.Const(meta_dim, dtype=DataType.DT_INT64))
        else:
            target_shape.append(get_sym_node_from_graph_inputs(npu_input, meta_dim, graph_inputs))
    return ge.Slice(npu_input, offsets,  ge.Pack(target_shape, N=len(target_shape), axis=0))


def build_reshape_node(npu_input, meta_size, graph_inputs):
    if all([not sympy.simplify(str(meta_dim)).has(sympy.Symbol) for meta_dim in meta_size]):
        return ge.Reshape(npu_input, ge.Const(meta_size, dtype=DataType.DT_INT64))

    target_shape = []
    for meta_dim in meta_size:
        if not sympy.simplify(str(meta_dim)).has(sympy.Symbol):
            target_shape.append(ge.Const(meta_dim, dtype=DataType.DT_INT64))
        else:
            target_shape.append(get_sym_node_from_graph_inputs(npu_input, meta_dim, graph_inputs))
    return ge.Reshape(npu_input, ge.Pack(target_shape, N=len(target_shape), axis=0))


def build_valid_stride(stride, shape):
    global param_needtranspose
    last_stride = 9223372036854775807
    simplestride, simpleshape, intstride = [], [], []
    strideindexdicts = {}

    for i,j in zip(stride, shape):
        if i != 0 and j != 1:
            simplestride.append(i)
            simpleshape.append(j)
            intstride.append(copy.deepcopy(i))
    for index in range(len(simplestride)):
        strideindexdicts[index] = [simplestride[index], simpleshape[index], intstride[index]]
        if last_stride < int(intstride[index]):
            param_needtranspose = True
        last_stride = int(intstride[index])
    
    return strideindexdicts


def build_transpose_perm(strideindexdicts):
    permidx = []
    srctransshape = []
    dsttransshape = []
    for values in strideindexdicts.values():
        dsttransshape.append(values[1])
    strideindexdicts = dict(sorted(strideindexdicts.items(), key = lambda strideindexdicts:int(strideindexdicts[1][2]), \
        reverse = True))
    for indexes in strideindexdicts.keys():
        permidx.append(int(indexes))
    for values in strideindexdicts.values():
        srctransshape.append(values[1])
    perm = [None] * len(permidx)
    for i, value in enumerate(permidx):
        perm[value] = i
    return perm, strideindexdicts, srctransshape, dsttransshape


def can_optimize_slice(strideindexdicts):
    simplemeta = list(strideindexdicts.values())
    last_stride = int(simplemeta[0][2])
    param_needstridedslice = True if simplemeta[-1][0] == 1 else False
    for i in range(1, len(simplemeta) - 1):
        if last_stride % int(simplemeta[i][2]):
            param_needstridedslice = False
        if last_stride < int(simplemeta[i][2]) * (int(simplemeta[i + 1][2]) - 1):
            return AssertionError("unsupported case for slice")
        last_stride = int(simplemeta[i][2])
    return param_needstridedslice


def build_slice_param(strideindexdicts, meta_offset, meta_storage_size):
    global param_needstridedslice
    offsets = [None] * len(strideindexdicts)
    dstsliceshape = [None] * len(strideindexdicts)
    srcsliceshape = [None] * len(strideindexdicts)
    offset = int(meta_offset)
    stridepairs = list(strideindexdicts.items())
    for index, meta in enumerate(stridepairs):
        offsets[index] = offset // int(meta[1][2])
        offset = offset % int(meta[1][2])
        dstsliceshape[index] = meta[1][1]
    shapesize = 1
    for i in range(len(strideindexdicts) - 2, -1, -1):
        srcsliceshape[i + 1] = stridepairs[i][1][0] // stridepairs[i + 1][1][0]
        shapesize *= srcsliceshape[i + 1]
    srcsliceshape[0] = meta_storage_size // shapesize
    if dstsliceshape == srcsliceshape:
        param_needstridedslice = False
    return offsets, dstsliceshape, srcsliceshape


def is_need_reshape(srcshape, dstshape):
    return srcshape != dstshape


def contiguous(npu_input, meta_input, graph_inputs):
    # todo: why we need check symsize is None ?
    if not isinstance(npu_input, Tensor) or is_sym(meta_input) or npu_input.symsize is None:
        if isinstance(npu_input, (list, tuple)):
            return [contiguous(arg, meta, graph_inputs) for arg, meta in zip(npu_input, meta_input)]
        return npu_input

    npu_shape = npu_input.symsize
    npu_stride = gen_contiguous_stride(npu_shape)
    meta_shape = list(meta_input.size())
    meta_stride = list(meta_input.stride())
    meta_offset = meta_input.storage_offset()
    meta_storage_size = meta_input.storage().size()

    if meta_shape == npu_shape and meta_stride == npu_stride and meta_offset == 0:
        return npu_input

    if is_contiguous(meta_stride, meta_shape):
        npu_input = build_reshape_node(npu_input, meta_input.size(), graph_inputs)
    else:
        global param_needtranspose
        global param_needstridedslice
        global param_needreshape
        strideindexdicts = build_valid_stride(meta_stride, meta_shape)

        if param_needtranspose:
            perm, strideindexdicts, srctransshape, dsttransshape = build_transpose_perm(strideindexdicts)
            param_needreshape = is_need_reshape(npu_shape, srctransshape)
        
        param_needstridedslice = can_optimize_slice(strideindexdicts)
        if param_needstridedslice:
            offsets, dstsliceshape, srcsliceshape = build_slice_param(strideindexdicts, meta_offset, meta_storage_size)
            param_needreshape = is_need_reshape(npu_shape, srcsliceshape)

        if param_needstridedslice:
            if param_needreshape:
                npu_input = build_reshape_node(npu_input, srcsliceshape, graph_inputs)
            slice_outputs = build_slice_node(npu_input, offsets, dstsliceshape, graph_inputs)
            if param_needtranspose:
                npu_input = ge.Transpose(slice_outputs, perm)
                if is_need_reshape(meta_shape, dsttransshape):
                    npu_input = build_reshape_node(npu_input, meta_shape, graph_inputs)
            else:
                npu_input = slice_outputs
                if is_need_reshape(meta_shape, dstsliceshape):
                    npu_input = build_reshape_node(npu_input, meta_shape, graph_inputs)
        
        else:
            if param_needreshape:
                npu_input = build_reshape_node(npu_input, srctransshape, graph_inputs)
            if param_needtranspose:
                npu_input = ge.Transpose(npu_input, perm)
            if is_need_reshape(meta_shape, dsttransshape):
                npu_input = build_reshape_node(npu_input, meta_shape, graph_inputs)

    npu_input.set_meta(meta_input)
    return npu_input
