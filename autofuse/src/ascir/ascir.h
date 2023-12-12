#ifndef __ASCIR_H__
#define __ASCIR_H__

#include <vector>
#include "graph/graph.h"
#include "ext_graph.h"

namespace ascir {
using EnumValue = int64_t;

// Start: As extend to AscendC Api
using ComputeUnit = int64_t;
enum : int64_t {
  UNIT_MTE,
  UNIT_SCALAR,
  UNIT_VECTOR,
  UNIT_CUBE,
};

using ApiType = int64_t;
enum : int64_t {
  API_TYPE_BUFFER,
  API_TYPE_COMPUTE
};

// Start: Ascir it's self needs
using Identifier = int64_t;
enum : Identifier {
  ID_NONE = -1,
};

using SizeVarId = Identifier;
struct SizeVar {
  using Type = int64_t;
  enum : int64_t {
    SIZE_TYPE_VAR = 0,
    SIZE_TYPE_CONST = 1,
  };

  SizeVarId id;
  std::string name;

  Type type;
  int64_t value; /**< for SIZE_TYPE_CONST */
};

struct SizeExpr {
  std::vector<SizeVarId> nums;
  std::vector<SizeVarId> dens;
};

using AxisId = Identifier;
struct Axis {
  using Type = int64_t;
  enum : int64_t {
    AXIS_TYPE_ORIGINAL,
    AXIS_TYPE_BLOCK_OUTER,
    AXIS_TYPE_BLOCK_INNER,
    AXIS_TYPE_TILE_OUTER,
    AXIS_TYPE_TILE_INNER,
    AXIS_TYPE_MERGED
  };

  AxisId id;
  std::string name;

  Type type;
  SizeExpr size;
  std::vector<AxisId> from;
};

};

namespace extgraph {
template<const char* ATTR_NAME>
struct ExtOperatorAttr<ATTR_NAME, std::vector<ascir::Identifier>> {
  ge::Operator* op;

 public:
  void operator=(std::initializer_list<int64_t>&& values) {
    op->SetAttr(ATTR_NAME, std::move(values));
  }
};

template<int OUTPUT_INDEX, const char* ATTR_NAME_PREFIX>
struct ExtTensorAttr<OUTPUT_INDEX, ATTR_NAME_PREFIX, std::vector<ascir::SizeExpr>> {
  ge::Operator* op;
 public:
  static const std::string NUM_OF_FACTOR;
  static const std::string NUMS;
  static const std::string DENS;
  void operator=(std::initializer_list<ascir::SizeExpr>&& values) {
    op->SetAttr(NUM_OF_FACTOR.c_str(), (int64_t)values.size());

    std::vector<std::vector<ascir::SizeVarId>> nums;
    std::vector<std::vector<ascir::SizeVarId>> dens;
    for (auto expr : values) {
      nums.push_back(expr.nums);
      dens.push_back(expr.dens);
    }
  }
};

template<int OUTPUT_INDEX, const char* ATTR_NAME_PREFIX>
const std::string ExtTensorAttr<OUTPUT_INDEX, ATTR_NAME_PREFIX, std::vector<ascir::SizeExpr>>::NUM_OF_FACTOR{std::string(ATTR_NAME_PREFIX) + ".num_of_factor"};
template<int OUTPUT_INDEX, const char* ATTR_NAME_PREFIX>
const std::string ExtTensorAttr<OUTPUT_INDEX, ATTR_NAME_PREFIX, std::vector<ascir::SizeExpr>>::NUMS{std::string(ATTR_NAME_PREFIX) + ".nums"};
template<int OUTPUT_INDEX, const char* ATTR_NAME_PREFIX>
const std::string ExtTensorAttr<OUTPUT_INDEX, ATTR_NAME_PREFIX, std::vector<ascir::SizeExpr>>::DENS{std::string(ATTR_NAME_PREFIX) + ".dens"};
};

namespace ascir {

/**
 * Tensor are follow the output
 */
template <int OUTPUT_INDEX>
union OutputTensorAttr {
    static constexpr char AXIS[] = "ascir.tensor.axis";
    extgraph::ExtTensorAttr<OUTPUT_INDEX, AXIS, std::vector<AxisId>> axis;

    static constexpr char REPEATS[] = "ascir.tensor.repeats";
    extgraph::ExtTensorAttr<OUTPUT_INDEX, REPEATS, std::vector<SizeExpr>> repeats;

    static constexpr char STRIDES[] = "ascir.tensor.strides";
    extgraph::ExtTensorAttr<OUTPUT_INDEX, REPEATS, std::vector<SizeExpr>> strides;
};

template <int OUTPUT_INDEX>
struct OperatorOutput : public extgraph::ExtOperatorOutput<OUTPUT_INDEX>
{
    OutputTensorAttr<OUTPUT_INDEX> attr;
};

class Tensor : public ge::TensorDesc {
};

union OperatorAttr {
  union Sched {
    static constexpr char EXEC_ORDER[] = "ascir.op.sched.exec_order";
    extgraph::ExtOperatorAttr<EXEC_ORDER, int64_t> exec_order;

    static constexpr char AXIS[] = "ascir.op.sched.axis";
    extgraph::ExtOperatorAttr<AXIS, std::vector<AxisId>> axis;
  };

    union Api {
      static constexpr char UNIT[] = "ascir.op.api.unit";
      extgraph::ExtOperatorAttr<UNIT, ComputeUnit> unit;

      static constexpr char TYPE[] = "ascir.op.api.type";
      extgraph::ExtOperatorAttr<TYPE, ApiType> type;
    };

    union Hint {};

    union Impl {};

    ge::Operator* self;
    Sched sched;
    Api api;
    Hint hint;
    Impl impl;
};

struct Operator {
 public:
  OperatorAttr attr;
};

class Graph : public ge::Graph {
public:
 union Attr {
    union SizeVar {
      static constexpr char NUM[] = "ascir.graph.size_var.num";
      static constexpr char NAME[] = "ascir.graph.size_var.name";
      static constexpr char TYPE[] = "ascir.graph.size_var.type";
      static constexpr char VALUE[] = "ascir.graph.size_var.value";
    };
    union Axis {
      static constexpr char NUM[] = "ascir.graph.axis.num";
      static constexpr char NAME[] = "ascir.graph.axis.name";
      static constexpr char TYPE[] = "ascir.graph.axis.type";
      static constexpr char SIZE_NUM[] = "ascir.graph.axis.size_num";
      static constexpr char SIZE_DEN[] = "ascir.graph.axis.size_den";
      static constexpr char FROM[] = "ascir.graph.axis.from";
    };
 };

 SizeVar CreateSizeVar(const std::string& name, SizeVar::Type type, int64_t value);
 SizeVar CreateSizeVar(const std::string& name);
 SizeVar CreateSizeVar(const std::string& name, const int64_t value);

 /**
  * Construct a new ORIGINAL axis.
  * @detail
  *   This will automatically increase the number of axis_id.
  *   And set the "from" fields to empty sets;
  */
 Axis CreateAxis(const std::string& name, Axis::Type type, const SizeExpr& size, const std::vector<AxisId>&& from);
 Axis CreateAxis(const std::string& name, const SizeExpr& size);

 explicit Graph(const char* name);
};
};  // namespace ascir

// Operator register
#include "graph/operator_reg.h"
#define REG_OPS(type) \
  namespace ge {      \
    REG_OP(type)

#define END_OPS(type)                                                       \
  OP_END_FACTORY_REG(type)                                                  \
  };

#endif
