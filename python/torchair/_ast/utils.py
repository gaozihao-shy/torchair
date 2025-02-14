import torch


class DataType:
    AST_FLOAT8 = "AST2_FP8"  # fp8 type, 暂不支持
    AST_FLOAT16 = "AST2_FP16"  # fp16 type
    AST_FLOAT32 = "AST2_FP32"  # float32 type
    AST_BFLOAT16 = "AST2_BF16"  # bf16 type
    AST_INT64 = "AST2_INT64"  # int64 type
    AST_INT32 = "AST2_INT32"  # int32 type
    AST_INT4 = "AST2_INT4"  # int4 type, 暂不支持
    AST_INT8 = "AST2_INT8"  # int8 type
    AST_INT16 = "AST2_INT16"  # int16 type
    AST_UINT16 = "AST2_UINT16"  # uint16 type
    AST_UINT8 = "AST2_UINT4"  # uint8 type
    AST_UINT32 = "AST2_UINT32"  # unsigned int32
    AST_UINT64 = "AST2_UINT64"  # unsigned int64
    AST_HF8 = "AST2_HF8"  # hf8, 暂不支持
    AST_HF4 = "AST2_HF4"  # hf4, 暂不支持


def torch_type_to_ast_type(dtype, m=DataType):
    if dtype is None:
        return m.AST_FLOAT32
    if dtype == torch.float32 or dtype == torch.float:
        return m.AST_FLOAT32
    if dtype == torch.float16:
        return m.AST_FLOAT16
    if dtype == torch.bfloat16:
        return m.AST_BFLOAT16
    if dtype == torch.int64:
        return m.AST_INT64
    if dtype == torch.int32 or dtype == torch.int:
        return m.AST_INT32
    if dtype == torch.int8:
        return m.AST_INT8
    if dtype == torch.int16:
        return m.AST_INT16
    if dtype == torch.uint8:
        return m.AST_UINT8
    if dtype == torch.uint16:
        return m.AST_UINT16
    if dtype == torch.uint32:
        return m.AST_UINT32
    if dtype == torch.uint64:
        return m.AST_UINT64
    raise RuntimeError(f"Unsupported torch type {dtype} by ast")

def ast_type_to_torch_type(dtype, m=DataType):
    if dtype == m.AST_FLOAT32:
        return torch.float32
    if dtype == m.AST_FLOAT16:
        return torch.float16
    if dtype == m.AST_BFLOAT16:
        return torch.bfloat16
    if dtype == m.AST_INT64:
        return torch.int64
    if dtype == m.AST_INT32:
        return torch.int32
    if dtype == m.AST_INT8:
        return torch.int8
    if dtype == m.AST_INT16:
        return torch.int16
    if dtype == m.AST_UINT8:
        return torch.uint8
    if dtype == m.AST_UINT16:
        return torch.uint16
    if dtype == m.AST_UINT32:
        return torch.uint32
    if dtype == m.AST_UINT64:
        return torch.uint64
    raise RuntimeError(f"Unsupported torch type {dtype} by ast")