#ifndef __ASCIR_OPS_H__
#define __ASCIR_OPS_H__

#include "ascir.h"

namespace ascir::ops {
    class Data : public ascir::Operator {};
    class Load : public ascir::Operator {};
    class Abs : public ascir::Operator {};
    class Store : public ascir::Operator {};
};

#endif
