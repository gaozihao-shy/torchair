#ifndef _AST_OP_H_
#define _AST_OP_H_

namespace ascend {

Tensor Add(const Tensor &operand1, const Tensor &operand2);
Tensor Sub(const Tensor &operand1, const Tensor &operand2);
Tensor Div(const Tensor &operand1, const Tensor &operand2);
Tensor Mul(const Tensor &operand1, const Tensor &operand2);

}

#endif