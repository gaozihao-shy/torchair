#pragma once

#include <string>
#include <stdexcept>
#include <cassert>

namespace ascend {
enum DataType {
    AST2_INT4,
    AST2_INT8,
    AST2_INT16,
    AST2_INT32,
    AST2_INT64,
    AST2_UINT8,
    AST2_UINT16,
    AST2_UINT32,
    AST2_UINT64,
    AST2_BOOL,
    AST2_DOUBLE,
    AST2_FP8,
    AST2_FP16,
    AST2_FP32,
    AST2_BF16,
    AST2_HF4,
    AST2_HF8,
    AST2_DT_BOTTOM
};

enum class NodeType { LOCAL, INCAST, OUTCAST };

enum MemoryType {
    MEM_UB = 0,
    MEM_L1,
    MEM_L0A,
    MEM_L0B,
    MEM_L0C,
    MEM_L2,
    MEM_L3,
    MEM_DEVICE_DDR,
    MEM_HOST1,
    MEM_FAR1,
    MEM_FAR2,
    MEM_UNKNOWN
};

inline std::string NodeType2String(NodeType n) {
    switch (n) {
        case NodeType::LOCAL: return "LOCAL";
        case NodeType::INCAST: return "INCAST";
        case NodeType::OUTCAST: return "OUTCAST";
        default: throw std::invalid_argument("Unknown NodeType");
    }
}

inline std::string DataType2String(DataType t) {
    switch (t) {
        case AST2_INT4: return "AST2_INT4";
        case AST2_INT8: return "AST2_INT8";
        case AST2_INT16: return "AST2_INT16";
        case AST2_INT32: return "AST2_INT32";
        case AST2_FP8: return "AST2_FP8";
        case AST2_FP16: return "AST2_FP16";
        case AST2_FP32: return "AST2_FP32";
        case AST2_BF16: return "AST2_BF16";
        case AST2_HF8: return "AST2_HF8";
        case AST2_HF4: return "AST2_HF4";
        default: throw std::invalid_argument("Unknown DataType");
    }
}

inline DataType String2DataType(const std::string &str) {
    if (str == "AST2_INT4")
        return AST2_INT4;
    if (str == "AST2_INT8")
        return AST2_INT8;
    if (str == "AST2_INT16")
        return AST2_INT16;
    if (str == "AST2_INT32")
        return AST2_INT32;
    if (str == "AST2_FP8")
        return AST2_FP8;
    if (str == "AST2_FP16")
        return AST2_FP16;
    if (str == "AST2_FP32")
        return AST2_FP32;
    if (str == "AST2_BF16")
        return AST2_BF16;
    if (str == "AST2_HF8")
        return AST2_HF8;
    if (str == "AST2_HF4")
        return AST2_HF4;
    throw std::invalid_argument("Unknown DataType string");
}

inline std::string DataType2CCEStr(DataType t) {
    switch (t) {
        case AST2_INT4: return "int4";
        case AST2_INT8: return "int8_t";
        case AST2_INT16: return "int16_t";
        case AST2_INT32: return "int32_t";
        case AST2_FP8: return "float8_t";
        case AST2_FP16: return "half";
        case AST2_FP32: return "float";
        case AST2_BF16: return "bfloat16_t";
        case AST2_HF8: return "hfloat8";
        case AST2_HF4: return "hfloat4";
        default: throw std::invalid_argument("Unknown DataType");
    }
}

inline std::string MemoryTypeToString(MemoryType mt) {
    switch (mt) {
        case MEM_UB: return "MEM_UB";
        case MEM_L1: return "MEM_L1";
        case MEM_L0A: return "MEM_L0A";
        case MEM_L0B: return "MEM_L0B";
        case MEM_L0C: return "MEM_L0C";
        case MEM_L2: return "MEM_L2";
        case MEM_L3: return "MEM_L3";
        case MEM_DEVICE_DDR: return "MEM_DEVICE_DDR";
        case MEM_HOST1: return "MEM_HOST1";
        case MEM_FAR1: return "MEM_FAR1";
        case MEM_FAR2: return "MEM_FAR2";
        default: return "MEM_UNKNOWN";
    }
#undef CASE
}

inline size_t BytesOf(DataType t) {
    switch (t) {
        case AST2_INT4:
        case AST2_HF4: return 1; // 4bits still need 1 byte
        case AST2_INT8:
        case AST2_FP8:
        case AST2_HF8: return 1;
        case AST2_INT16:
        case AST2_FP16:
        case AST2_BF16: return 2;
        case AST2_INT32:
        case AST2_FP32: return 4;
        default: throw std::invalid_argument("Unknown DataType");
    }
}
} // namespace ascend
