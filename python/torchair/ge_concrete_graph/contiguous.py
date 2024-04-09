from audioop import reverse
from torchair.ge_concrete_graph.ge_graph import Tensor, is_sym, DataType
from . import ge_apis as ge

param_needtranspose = False
param_needstridedslice = False


def is_contiguous(stride, shape):
    if len(stride) != len(shape):
        return False
    if stride[-1] != 1:
        return False
    for i in range(len(shape) - 1):
        if stride[i] != stride[i + 1] * shape[i + 1]:
            return False
    return True


def gen_contiguous_stride(shapes):
    if not isinstance(shapes, (tuple, list)):
        raise AssertionError(f"Invalid shape type:{type(shapes)} to generate contiguous stride.")

    if not shapes:
        return []
    strides = [1]
    for i in reversed(shapes[1:]):
        strides.insert(0, strides[0] * i)
    return strides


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


def build_valid_stride(stride, shape, srcstride, srcshape):
    global param_needtranspose
    last_stride = 9223372036854775807
    simplestride, simpleshape, srcsimplestride, srcsimpleshape = [], [], [], []
    strideindexdicts, srcstrideindexdicts = {}, {}

    for i,j in zip(stride, shape):
        if i != 0 and j != 1:
            simplestride.append(int(i))
            simpleshape.append(int(j))
    for index in range(len(simplestride)):
        strideindexdicts[index] = [simplestride[index], simpleshape[index]]
        if last_stride < simplestride[index]:
            param_needtranspose = True
        last_stride = simplestride[index]
    
    for i,j in zip(srcstride, srcshape):
        if i != 0 and j != 1:
            srcsimplestride.append(int(i))
            srcsimpleshape.append(int(j))
    for index in range(len(srcsimplestride)):
        srcstrideindexdicts[index] = [srcsimplestride[index], srcsimpleshape[index]]
    
    return strideindexdicts, srcstrideindexdicts


def build_transpose_perm(strideindexdicts):
    perm = []
    strideindexdicts = dict(sorted(strideindexdicts.items(), key = lambda strideindexdicts:strideindexdicts[1][0], \
        reverse = True))
    for indexes in strideindexdicts.keys():
        perm.append(int(indexes))
    return perm, strideindexdicts

def can_optimize_slice(strideindexdicts, srcstrideindexdicts):
    simplemeta = list(strideindexdicts.values())
    srcsimplemeta = list(srcstrideindexdicts.values())
    last_stride = simplemeta[0][0]
    param_needstridedslice = True if simplemeta[-1][0] == 1 else False
    for i in range(1, len(simplemeta) - 1):
        if last_stride % simplemeta[i][0]:
            param_needstridedslice = False
        if last_stride < simplemeta[i][0] * (simplemeta[i + 1][0] - 1):
            return AssertionError("unsupported case for slice")
    if simplemeta == srcsimplemeta:
        param_needstridedslice = False
    return param_needstridedslice


def build_slice_param(strideindexdicts, meta_offset):
    offsets = [None] * len(strideindexdicts)
    srcsliceshape = [None] * len(strideindexdicts)
    offset = meta_offset
    for meta in strideindexdicts.items():
        offsets[meta[0]] = offset / meta[1][0]
        offset = offset % meta[1][0]
        srcsliceshape[meta[0]] = meta[1][1]
    return offsets, srcsliceshape


def contiguous(npu_input, meta_input, graph_inputs):
    # todo: why we need check symsize is None ?
    if not isinstance(npu_input, Tensor) or is_sym(meta_input) or npu_input.symsize is None:
        return npu_input

    npu_shape = npu_input.symsize
    npu_stride = gen_contiguous_stride(npu_shape)
    meta_shape = list(meta_input.size())
    meta_stride = list(meta_input.stride())
    meta_offset = int(meta_input.storage_offset())
    if meta_shape == npu_shape and meta_stride == npu_stride and meta_offset == 0:
        return npu_input

    if is_contiguous(meta_stride, meta_shape):
        npu_input = build_reshape_node(npu_input, meta_input, graph_inputs)
    else:
        global param_needtranspose
        global param_needstridedslice
        strideindexdicts, srcstrideindexdicts = build_valid_stride(meta_stride, meta_shape, npu_stride, npu_shape)
        if param_needtranspose:
            perm, strideindexdicts = build_transpose_perm(strideindexdicts)
        param_needstridedslice = can_optimize_slice(strideindexdicts, srcstrideindexdicts)
        if param_needstridedslice:
            offsets, srcsliceshape = build_slice_param(strideindexdicts, meta_offset)

        if param_needstridedslice:
            slice_outputs = ge.SliceD(npu_input, offsets, srcsliceshape)

            if param_needtranspose:
                npu_input = ge.Transpose(slice_outputs, perm)
            else:
                npu_input = slice_outputs
        
        if param_needtranspose:
            npu_input = ge.Transpose(npu_input, perm)

    return npu_input
