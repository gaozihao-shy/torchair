#ifndef __EXT_GRAPH_H__
#define __EXT_GRAPH_H__

#include "graph/graph.h"

namespace extgraph {

template<const char* ATTR_NAME, typename T>
struct ExtOperatorAttr {
    ge::Operator* op;

public:
    void operator=(const T& other) {
        op->SetAttr(ATTR_NAME, other);
    }

    operator T() const {
        T value;
        op->GetAttr(ATTR_NAME, value);
        return value;
    };
};

template<const uint32_t OUTPUT_INDEX>
struct ExtOperatorOutput {
    ge::Operator* op;

};

template<const uint32_t INPUT_INDEX>
struct ExtOperatorInput {
    ge::Operator* op;

public:
    template<const uint32_t OUTPUT_INDEX>
    void operator=(const ExtOperatorOutput<OUTPUT_INDEX>& output) {
        this->op->SetInput(INPUT_INDEX, *output.op);
    }

    void operator=(const ge::Operator& op) {
        this->op->SetInput(INPUT_INDEX, op, 0);
    }
};

template<const int32_t OP_OUTPUT_INDEX, const char* ATTR_NAME, typename T>
struct ExtTensorAttr {
    ge::Operator* op;

public:
    void operator=(const T& other) {
        op->SetOutputAttr(OP_OUTPUT_INDEX, ATTR_NAME, other);
    }

    operator T() const {
        T value;
        op->GetOutputAttr(OP_OUTPUT_INDEX, ATTR_NAME, value);
        return value;
    };
};

template<const char* ATTR_NAME, typename T>
struct ExtGraphAttr {
    ge::Operator* op;

public:
    void operator=(const T& other) {
        op->SetAttr(ATTR_NAME, other);
    }

    operator T() const {
        T value;
        op->GetAttr(ATTR_NAME, value);
        return value;
    };
};
}
#endif
