import copy
import sympy
from torch.fx.experimental.symbolic_shapes import hint_int
from torchair.core.concrete_graph import ValuePack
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


#获取动态shape，若遇到动态shape需要从graph_inputs和npu_input中获取，除此之外的动态shape目前不支持构造节点
def get_sym_node_from_graph_inputs(npu_input, symbol_dim, graph_inputs):
    for graph_input in graph_inputs:
        if graph_input.symsize is None:
            continue
        for dim_idx, dim_val in enumerate(graph_input.symsize):
            if is_sym(dim_val) and dim_val == symbol_dim:
                return ge.Gather(ge.Shape(graph_input, dtype=DataType.DT_INT32), dim_idx)
    for dim_idx, dim_val in enumerate(getattr(npu_input, "Srcshape")):
        if is_sym(dim_val) and dim_val == symbol_dim:
            return ge.Gather(ge.Shape(npu_input, dtype=DataType.DT_INT32), dim_idx)
    raise AssertionError("unsupported case for reshape.")


def _build_slice_node(npu_input, offsets, dstsliceshape, graph_inputs):
    if all([not sympy.simplify(str(meta_dim)).has(sympy.Symbol) for meta_dim in dstsliceshape]):
        return ge.Slice(npu_input, offsets, ge.Const(dstsliceshape, dtype=DataType.DT_INT64))
    
    target_shape = []
    for meta_dim in dstsliceshape:
        if not sympy.simplify(str(meta_dim)).has(sympy.Symbol):
            target_shape.append(ge.Const(meta_dim, dtype=DataType.DT_INT64))
        else:
            target_shape.append(get_sym_node_from_graph_inputs(npu_input, meta_dim, graph_inputs))
    return ge.Slice(npu_input, offsets, ge.Pack(target_shape, N=len(target_shape), axis=0))


def _build_reshape_node(npu_input, meta_size, graph_inputs):
    if all([not sympy.simplify(str(meta_dim)).has(sympy.Symbol) for meta_dim in meta_size]):
        return ge.Reshape(npu_input, ge.Const(meta_size, dtype=DataType.DT_INT64))

    target_shape = []
    for meta_dim in meta_size:
        if not sympy.simplify(str(meta_dim)).has(sympy.Symbol):
            target_shape.append(ge.Const(meta_dim, dtype=DataType.DT_INT64))
        else:
            target_shape.append(get_sym_node_from_graph_inputs(npu_input, meta_dim, graph_inputs))
    return ge.Reshape(npu_input, ge.Pack(target_shape, N=len(target_shape), axis=0))


def _build_valid_stride(stride, shape, operator_need):
    last_stride = 9223372036854775807
    simplestride, simpleshape, intstride = [], [], []
    strideindexdicts = {}
    if all([dim == 1 for dim in shape]) or len(shape) == 2:
        for i, j in zip(stride, shape):
            simplestride.append(i)
            simpleshape.append(j)
            intstride.append(copy.deepcopy(i))
    elif len(shape) == 1:
        shape.append(1)
        stride.append(1)
        for i, j in zip(stride, shape):
            simplestride.append(i)
            simpleshape.append(j)
            intstride.append(copy.deepcopy(i))
    else:
        for i, j in zip(stride, shape):
            if i != 0 and j != 1:
                simplestride.append(i)
                simpleshape.append(j)
                intstride.append(copy.deepcopy(i))
    for index, stride in enumerate(intstride):
        strideindexdicts[index] = [simplestride[index], simpleshape[index], intstride[index]]
        if last_stride < int(stride):
            operator_need["need_transpose"] = True
        last_stride = int(stride)
    
    return strideindexdicts, operator_need


def _get_transpose_stride(strideindexdicts:dict):
    dsttransshape = []
    for values in strideindexdicts.values():
        dsttransshape.append(values[1])
    strideindexdicts_temp = sorted(strideindexdicts.items(), key=lambda \
        s:int(s[1][2]), reverse=True)
    return dict(strideindexdicts_temp), dsttransshape


def _build_transpose_perm(strideindexdicts):
    permidx = []
    srctransshape = []
    for indexes in strideindexdicts.keys():
        permidx.append(int(indexes))
    for values in strideindexdicts.values():
        srctransshape.append(values[1])
    permlist = [None] * len(permidx)
    for i, value in enumerate(permidx):
        permlist[value] = i
    return permlist, srctransshape


#检查是否存在合法的slice
def _can_optimize_slice(strideindexdicts, operator_need):
    simplemeta = list(strideindexdicts.values())
    last_stride = int(simplemeta[0][2])
    operator_need["need_slice"] = True if simplemeta[-1][0] == 1 else False
    for i in range(1, len(simplemeta) - 1):
        if last_stride % int(simplemeta[i][2]):
            operator_need["need_slice"] = False
        if last_stride < int(simplemeta[i][2]) * (hint_int(simplemeta[i][1]) - 1):
            return AssertionError("unsupported case for slice")
        last_stride = int(simplemeta[i][2])
    return operator_need


def _build_slice_param(strideindexdicts, meta_offset, meta_storage_size):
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
    return offsets, dstsliceshape, srcsliceshape


def _is_need_reshape(srcshape, dstshape):
    return srcshape != dstshape


def _optimize_non_contiguous(npu_input, meta_input, graph_inputs, operator_need):
    npu_shape = getattr(npu_input, "Srcshape")
    meta_shape = list(meta_input.size())
    meta_stride = list(meta_input.stride())
    meta_offset = meta_input.storage_offset()
    meta_storage_size = meta_input.storage().size()

    #剔除shape为1的stride，并记录shape、stride与index的映射关系，同时判断是否存在transpose
    strideindexdicts, operator_need = _build_valid_stride(meta_stride, meta_shape, operator_need)

    #存在transpose，则计算transpose的相关参数
    if operator_need["need_transpose"]:
        strideindexdicts, dsttransshape = _get_transpose_stride(strideindexdicts)
        permlist, srctransshape = _build_transpose_perm(strideindexdicts)
        operator_need["need_reshape"] = _is_need_reshape(npu_shape, srctransshape)
    
    #存在slice，则计算slice的相关参数
    operator_need = _can_optimize_slice(strideindexdicts, operator_need)
    if operator_need["need_slice"]:
        offsets, dstsliceshape, srcsliceshape = _build_slice_param(strideindexdicts, meta_offset, meta_storage_size)
        operator_need["need_slice"] = _is_need_reshape(srcsliceshape, dstsliceshape)
        operator_need["need_reshape"] = _is_need_reshape(npu_shape, srcsliceshape)

    #根据计算的参数插入节点，输出时插入reshape返还一开始剔除的shape
    if operator_need["need_slice"]:
        if operator_need["need_reshape"]:
            npu_input = _build_reshape_node(npu_input, srcsliceshape, graph_inputs)
        slice_outputs = _build_slice_node(npu_input, offsets, dstsliceshape, graph_inputs)
        if operator_need["need_transpose"]:
            npu_input = ge.Transpose(slice_outputs, permlist)
            if _is_need_reshape(meta_shape, dsttransshape):
                npu_input = _build_reshape_node(npu_input, meta_shape, graph_inputs)
        else:
            npu_input = slice_outputs
            if _is_need_reshape(meta_shape, dstsliceshape):
                npu_input = _build_reshape_node(npu_input, meta_shape, graph_inputs)
    
    if operator_need["need_transpose"]:
        if operator_need["need_reshape"]:
            npu_input = _build_reshape_node(npu_input, srctransshape, graph_inputs)
        npu_input = ge.Transpose(npu_input, permlist)
        if _is_need_reshape(meta_shape, dsttransshape):
            npu_input = _build_reshape_node(npu_input, meta_shape, graph_inputs)
    else:
        npu_input = _build_reshape_node(npu_input, meta_shape, graph_inputs)

    return npu_input


def contiguous(npu_input, graph_inputs):
    if isinstance(npu_input, ValuePack):
        npu_input = npu_input.npu
    #非Tensor的arg直接返回
    if not hasattr(npu_input, "Fake"):
        if isinstance(npu_input, (list, tuple)):
            return [contiguous(arg, graph_inputs) for arg in npu_input]
        return npu_input

    npu_shape = getattr(npu_input, "Srcshape")
    npu_stride = gen_contiguous_stride(npu_shape)
    meta_input = getattr(npu_input, "Fake")
    meta_shape = list(meta_input.size())
    meta_stride = list(meta_input.stride())
    meta_offset = meta_input.storage_offset()

    operator_need = {"need_transpose":False, "need_slice":False, "need_reshape":False}
    #未经过view类操作的arg直接返回
    if meta_shape == npu_shape and meta_stride == npu_stride and meta_offset == 0:
        return npu_input

    #经过view类操作的arg判断是否为连续，若为连续则只经过Reshape；若为非连续则进入反推判断
    if is_contiguous(meta_stride, meta_shape):
        npu_input = _build_reshape_node(npu_input, meta_input.size(), graph_inputs)
    else:
        npu_input = _optimize_non_contiguous(npu_input, meta_input, graph_inputs, operator_need)

    #经过反推后，arg的meta信息应与实际的meta信息一致，重新刷新
    npu_input.set_meta(meta_input)
    return npu_input
