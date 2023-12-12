#ifndef __ASCIR_OPS_H__
#define __ASCIR_OPS_H__

#include "ascir.h"

REG_OPS(Data)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
    .END_OPS(Data)

namespace ascir::ops {
struct Data : public ge::op::Data {
  union {
    ge::Operator* __op;
    ascir::OperatorAttr attr;
    ascir::OperatorInput<0> x;
    ascir::OperatorOutput<0> y;
  };

  inline Data(const char* name) : ge::op::Data(name), __op(this) {}
};
};

REG_OPS(Load)
  .INPUT(x, TensorType::ALL())
  .OUTPUT(y, TensorType::ALL())
  .END_OPS(Load);

namespace ascir::ops {
struct Load : public ge::op::Load {
  union {
    ge::Operator* __op;
    ascir::OperatorAttr attr;
    ascir::OperatorInput<0> x;
    ascir::OperatorOutput<0> y;
  };

  inline Load(const char* name) : ge::op::Load(name), __op(this) {}
};
}

REG_OPS(Abs)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
    .END_OPS(Abs);

namespace ascir::ops {
struct Abs : public ge::op::Abs {
  union {
    ge::Operator* __op;
    ascir::OperatorAttr attr;
    ascir::OperatorInput<0> x;
    ascir::OperatorOutput<0> y;
  };

  inline Abs(const char* name) : ge::op::Abs(name), __op(this) {}
};
}

REG_OPS(Store)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
    .END_OPS(Store);

namespace ascir::ops {
struct Store : public ge::op::Store {
  union {
    ge::Operator* __op;
    ascir::OperatorAttr attr;
    ascir::OperatorInput<0> x;
    ascir::OperatorOutput<0> y;
  };

  inline Store(const char* name) : ge::op::Store(name), __op(this) {}
};
}

#endif
