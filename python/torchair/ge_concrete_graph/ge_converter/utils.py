import torch
from torchair.ge_concrete_graph import ge_apis as ge
from torchair.ge_concrete_graph.ge_graph import DataType
from torchair.ge_concrete_graph.utils import dtype_promote



def ge_transpose_optimized(self, dims, meta_outputs):
    dim_shape_self, dim_shape_meta, axis_dim, axis_unsqueeze = [], [], [], []
    for i, index in enumerate(dims):
        if index < 0:
            dims[i] = index + len(dims)
    for index, size in enumerate(self.symsize):
        if size != 1:
            dim_shape_self.append(index)
        else:
            axis_dim.append(index)
    dim_shape_meta = [i for i in dims if i not in axis_dim]
    for index, size in enumerate(meta_outputs.symsize):
        if size == 1:
            axis_unsqueeze.append(index)
    if dim_shape_self == dim_shape_meta:
        res_squeeze = ge.Squeeze(self)
        return ge.Unsqueeze(res_squeeze, axes=axis_unsqueeze)
    dims = dtype_promote(dims, target_dtype=DataType.DT_INT64)
    return ge.Transpose(self, dims)
    