#ifndef __ASCIR_OPS_H__
#define __ASCIR_OPS_H__

#include "ascir.h"

namespace ge {
REG_OP(Data)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG(Data)
}

namespace ascir::ops {
REG_OPS(Data)
  OPS_INPUT(0, x)
  OPS_OUTPUT(0, y)
END_OPS(Data)
}

namespace ge {
REG_OP(Load)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG(Load);
}

namespace ascir::ops {
REG_OPS(Load)
  OPS_INPUT(0, x)
  OPS_OUTPUT(0, y)
END_OPS(Load)
}  // namespace ascir::ops

namespace ge {
REG_OP(Abs)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG(Abs);
}

namespace ascir::ops {
REG_OPS(Abs)
  OPS_INPUT(0, x)
  OPS_OUTPUT(0, y)
END_OPS(Abs)
}  // namespace ascir::ops

namespace ge {
REG_OP(Store)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG(Store)
}

namespace ascir::ops {
REG_OPS(Store)
  OPS_INPUT(0, x)
  OPS_OUTPUT(0, y)
END_OPS(Store)
}  // namespace ascir::ops

#endif
