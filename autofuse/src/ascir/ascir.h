#ifndef __ASCIR_H__
#define __ASCIR_H__

#include <vector>
#include "graph/graph.h"
#include "ext_graph.h"

#include "compute_graph.h"
#include "op_desc_utils.h"

namespace ascir {
using EnumValue = int32_t;

// Start: As extend to AscendC Api
using ComputeUnit = EnumValue;
enum : EnumValue {
  UNIT_MTE,
  UNIT_SCALAR,
  UNIT_VECTOR,
  UNIT_CUBE,
};

using ApiType = EnumValue;
enum : EnumValue {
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
  using Type = EnumValue;
  enum : EnumValue {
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

/** Using Empty set as size ONE*/
const std::vector<SizeVarId> SIZE_ONE;

using AxisId = Identifier;
struct Axis {
  using Type = EnumValue;
  enum : EnumValue {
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

namespace ascir {
template<typename Holder, const char* ATTR_NAME, typename FieldType>
struct AttrField;

template<typename Holder, const char* ATTR_NAME>
struct AttrField<Holder, ATTR_NAME, int64_t> {
    Holder holder;

public:
    void operator=(const int64_t& other) {
        ge::AttrUtils::SetInt(holder, ATTR_NAME, other);
    }

    int64_t operator()() const {
        int64_t value;
        ge::AttrUtils::GetInt(holder, ATTR_NAME, value);
        return value;
    }

    operator int64_t() const {
      return this->operator()();
    };
};


template <typename Holder, const char* ATTR_NAME>
struct AttrField<Holder, ATTR_NAME, vector<Identifier>> {
  Holder holder;

public:
    void operator=(const vector<Identifier>& other) {
        ge::AttrUtils::SetListInt(holder, ATTR_NAME, other);
    }

   Identifier operator[](int index) const {
      vector<Identifier> values;
      ge::AttrUtils::GetListInt(holder, ATTR_NAME, values);
      return values[index];
   }

   vector<Identifier> operator()() const {
      vector<Identifier> value;
      ge::AttrUtils::GetListInt(holder, ATTR_NAME, value);
      return value;
   };

    operator vector<Identifier>() const {
      return this->operator()();
    };
};

template<typename Holder, const char* ATTR_NAME_PREFIX>
struct AttrField<Holder, ATTR_NAME_PREFIX, std::vector<ascir::SizeExpr>> {
  Holder holder;
 public:
  static const std::string NUM_OF_FACTOR;
  static const std::string NUMS;
  static const std::string DENS;
  void operator=(std::initializer_list<ascir::SizeExpr>&& values) {
    ge::AttrUtils::SetInt(holder, NUM_OF_FACTOR, values.size());

    std::vector<std::vector<ascir::SizeVarId>> nums;
    std::vector<std::vector<ascir::SizeVarId>> dens;
    for (auto expr : values) {
      nums.push_back(expr.nums);
      dens.push_back(expr.dens);
    }

    ge::AttrUtils::SetListListInt(holder, NUMS.c_str(), nums);
    ge::AttrUtils::SetListListInt(holder, DENS.c_str(), dens);
  }

  vector<SizeExpr> operator()() const {
    std::vector<std::vector<ascir::SizeVarId>> nums;
    std::vector<std::vector<ascir::SizeVarId>> dens;
    ge::AttrUtils::GetListListInt(holder, NUMS.c_str(), nums);
    ge::AttrUtils::GetListListInt(holder, DENS.c_str(), dens);

    std::vector<ascir::SizeExpr> result;
    result.reserve(nums.size());
    for (size_t i = 0; i < nums.size(); ++i) {
      ascir::SizeExpr expr;
      expr.nums = nums[i];
      expr.dens = dens[i];
      result.push_back(expr);
    }
    return result;
  };

  SizeExpr operator[](int index) const {
    return this->operator()()[index];
  }
};

template<typename Holder, const char* ATTR_NAME_PREFIX>
const std::string AttrField<Holder, ATTR_NAME_PREFIX, std::vector<ascir::SizeExpr>>::NUM_OF_FACTOR{std::string(ATTR_NAME_PREFIX) + ".num_of_factor"};
template<typename Holder, const char* ATTR_NAME_PREFIX>
const std::string AttrField<Holder, ATTR_NAME_PREFIX, std::vector<ascir::SizeExpr>>::NUMS{std::string(ATTR_NAME_PREFIX) + ".nums"};
template<typename Holder, const char* ATTR_NAME_PREFIX>
const std::string AttrField<Holder, ATTR_NAME_PREFIX, std::vector<ascir::SizeExpr>>::DENS{std::string(ATTR_NAME_PREFIX) + ".dens"};

class TensorAttr {
  public:
    template <const char* ATTR_NAME, typename T>
    using Fields = AttrField<ge::GeTensorDesc*, ATTR_NAME, T>;

    static constexpr char AXIS[] = "ascir.tensor.axis";
    static constexpr char REPEATS[] = "ascir.tensor.repeats";
    static constexpr char STRIDES[] = "ascir.tensor.strides";

    union {
      ge::GeTensorDesc* desc;
      Fields<AXIS, vector<AxisId>> axis;
      Fields<REPEATS, vector<SizeExpr>> repeats;
      Fields<STRIDES, vector<SizeExpr>> strides;
    };

    inline TensorAttr(ge::GeTensorDesc* desc) : desc(desc) {}
};

/**
 * Tensor are follow the output
 */
template<const int32_t OP_OUTPUT_INDEX, const char* ATTR_NAME, typename T>
class OutputAttrField {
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

template<int OUTPUT_INDEX, const char* ATTR_NAME_PREFIX>
struct OutputAttrField<OUTPUT_INDEX, ATTR_NAME_PREFIX, std::vector<ascir::SizeExpr>> {
  ge::Operator* op;
 public:
  static const std::string NUM_OF_FACTOR;
  static const std::string NUMS;
  static const std::string DENS;
  void operator=(std::initializer_list<ascir::SizeExpr>&& values) {
    op->SetOutputAttr(OUTPUT_INDEX, NUM_OF_FACTOR.c_str(), (int64_t)values.size());

    std::vector<std::vector<ascir::SizeVarId>> nums;
    std::vector<std::vector<ascir::SizeVarId>> dens;
    for (auto expr : values) {
      nums.push_back(expr.nums);
      dens.push_back(expr.dens);
    }

    auto opdesc = ge::OpDescUtils::GetOpDescFromOperator(*op);
    ge::AttrUtils::SetListListInt(opdesc->MutableOutputDesc(0), NUMS.c_str(), nums);
    ge::AttrUtils::SetListListInt(opdesc->MutableOutputDesc(0), DENS.c_str(), dens);
  }
};

template<int OUTPUT_INDEX, const char* ATTR_NAME_PREFIX>
const std::string OutputAttrField<OUTPUT_INDEX, ATTR_NAME_PREFIX, std::vector<ascir::SizeExpr>>::NUM_OF_FACTOR{std::string(ATTR_NAME_PREFIX) + ".num_of_factor"};
template<int OUTPUT_INDEX, const char* ATTR_NAME_PREFIX>
const std::string OutputAttrField<OUTPUT_INDEX, ATTR_NAME_PREFIX, std::vector<ascir::SizeExpr>>::NUMS{std::string(ATTR_NAME_PREFIX) + ".nums"};
template<int OUTPUT_INDEX, const char* ATTR_NAME_PREFIX>
const std::string OutputAttrField<OUTPUT_INDEX, ATTR_NAME_PREFIX, std::vector<ascir::SizeExpr>>::DENS{std::string(ATTR_NAME_PREFIX) + ".dens"};

template <int OUTPUT_INDEX>
struct OutputAttrDataType {
  ge::Operator* op;

 public:
    void operator=(const ge::DataType& other) {
        auto desc = ge::OpDescUtils::GetOpDescFromOperator(*op);
        desc->MutableOutputDesc(OUTPUT_INDEX)->SetDataType(other);
    }

    operator ge::DataType() const {
        auto desc = ge::OpDescUtils::GetOpDescFromOperator(*op);
        return desc->GetOutputDesc(OUTPUT_INDEX).GetDataType();
    };
};

template <int OUTPUT_INDEX>
union OperatorOutput
{
    ge::Operator* __op;
    OutputAttrDataType<OUTPUT_INDEX> dtype;

    static constexpr char AXIS[] = "ascir.tensor.axis";
    OutputAttrField<OUTPUT_INDEX, AXIS, std::vector<AxisId>> axis;

    static constexpr char REPEATS[] = "ascir.tensor.repeats";
    OutputAttrField<OUTPUT_INDEX, REPEATS, std::vector<SizeExpr>> repeats;

    static constexpr char STRIDES[] = "ascir.tensor.strides";
    OutputAttrField<OUTPUT_INDEX, STRIDES, std::vector<SizeExpr>> strides;
};

template <int INPUT_INDEX>
struct OperatorInput {
protected:
    ge::Operator* op;

public:
    template<const int OUTPUT_INDEX>
    void operator=(const OperatorOutput<OUTPUT_INDEX>& output) {
        this->op->SetInput((uint32_t)INPUT_INDEX, *output.__op, OUTPUT_INDEX);
    }

    void operator=(const ge::Operator& op) {
        this->op->SetInput((uint32_t)INPUT_INDEX, op, 0);
    }
};

struct NodeAttr {
  static constexpr char EXEC_ORDER[] = "ascir.op.sched.exec_order";
  static constexpr char AXIS[] = "ascir.op.sched.axis";

  static constexpr char UNIT[] = "ascir.op.api.unit";
  static constexpr char TYPE[] = "ascir.op.api.type";

  union {
    ge::OpDesc* __opdesc;
    union {
      AttrField<ge::OpDesc*, EXEC_ORDER, int64_t> exec_order;
      AttrField<ge::OpDesc*, AXIS, vector<AxisId>> axis;
    } sched;

    union {

    } api;

    union {

    } hint;

    union {

    } impl;
  };

  inline NodeAttr(ge::NodePtr node) {
    this->__opdesc = node->GetOpDescBarePtr();
  }
  inline NodeAttr(ge::Operator op) {
    this->__opdesc = ge::OpDescUtils::GetOpDescFromOperator(op).get();
  }
};

struct TensorView : public TensorAttr {
    ge::OutDataAnchorPtr __anchor;
    inline TensorView(ge::OutDataAnchorPtr anchor)
        : __anchor(anchor),
          TensorAttr(anchor->GetOwnerNode()
                         ->GetOpDescBarePtr()
                         ->MutableOutputDesc(anchor->GetIdx())
                         .get()) {}
};

struct TensorPtr {
    ge::InDataAnchorPtr __anchor;
};

inline bool operator==(const TensorView& lhs, const TensorPtr& rhs) {
    if (lhs.__anchor == nullptr || rhs.__anchor == nullptr) {
      throw std::runtime_error("TensorView and TensorPtr can not be null");
    }

    return rhs.__anchor->GetPeerOutAnchor() == lhs.__anchor;
}

inline bool operator==(const TensorPtr& lhs, const TensorView& rhs) {
    if (lhs.__anchor == nullptr || rhs.__anchor == nullptr) {
      throw std::runtime_error("TensorView and TensorPtr can not be null");
    }

    return lhs.__anchor->GetPeerOutAnchor() == rhs.__anchor;
}

struct InputsView {
    ge::NodePtr __node;

    inline InputsView(ge::NodePtr node) : __node(node) {}

    inline TensorPtr operator[](int index) const {
      if (index >= __node->GetAllInDataAnchorsSize()) {
        throw std::out_of_range(std::to_string(index));
      }

      return TensorPtr{__node->GetInDataAnchor(index)};
    };
};

struct OutputsView {
    ge::NodePtr __node;

    inline OutputsView(ge::NodePtr node) : __node(node) {}

    inline TensorView operator[](int index) {
      if (index >= __node->GetAllOutDataAnchorsSize()) {
          throw std::out_of_range(std::to_string(index));
      }

      return TensorView{__node->GetOutDataAnchor(index)};
    }
};

struct NodeView {
    NodeAttr attr;
    InputsView inputs;
    OutputsView outputs;

    NodeView(ge::NodePtr node) : attr(node), inputs(node), outputs(node) {};
};

class NodeViewIter : protected ge::ComputeGraph::Vistor<ge::NodePtr>::Iterator {
   public:
     NodeViewIter(ge::ComputeGraph::Vistor<ge::NodePtr>::Iterator&& iter);
     NodeViewIter& operator++();
     NodeView operator*();
     bool operator!=(const NodeViewIter& other) const;
};

class NodeViewVisitor : protected ge::ComputeGraph::Vistor<ge::NodePtr> {
  public:
    using Iterator = ge::ComputeGraph::Vistor<ge::NodePtr>::Iterator;
    NodeViewIter begin();
    NodeViewIter end();

    NodeViewVisitor(ge::ComputeGraph::Vistor<ge::NodePtr>&& visitor);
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

 using ge::Graph::SetInputs;
 using ge::Graph::SetOutputs;

 explicit Graph(const char* name);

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

 NodeView Find(const char* name);
 NodeViewVisitor GetAllNodes();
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
