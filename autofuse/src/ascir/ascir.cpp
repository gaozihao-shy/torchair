#include "ascir.h"

#include "graph_utils_ex.h"

using namespace ascir;

Graph::Graph(const char* name) : ge::Graph(name) {
  holder = &tmp_attr_holder;
}

Graph &Graph::SetInputs(const std::vector<ge::Operator> &inputs) {
  auto compute_graph = ge::GraphUtilsEx::GetComputeGraph(*this);

  if (compute_graph != nullptr) {
    ge::AttrUtils::ClearAllAttrs(this->tmp_attr_holder);
    this->tmp_attr_holder.CopyAttrsFrom(*compute_graph);
    this->holder = &this->tmp_attr_holder;
  }

  // Will build new compute_graph after set inputs
  ge::Graph::SetInputs(inputs);
  compute_graph = ge::GraphUtilsEx::GetComputeGraph(*this);
  if (compute_graph == nullptr) {
    return *this;
  }

  compute_graph->CopyAttrsFrom(*this->holder);

  this->holder = compute_graph.get();
  return *this;
}

SizeVar Graph::CreateSizeVar(const std::string& name, SizeVar::Type type, int64_t value) {
    int64_t num_of_size_var = 0;
    ge::AttrUtils::GetInt(this->holder, this->size_var.NUM, num_of_size_var);

    SizeVar new_size;
    new_size.id = num_of_size_var;
    new_size.name = name;
    new_size.type = type;
    new_size.value = value;

    vector<string> size_names;
    vector<Axis::Type> size_types;
    vector<int64_t> size_values;

    ge::AttrUtils::GetListStr(this->holder, this->size_var.NAME, size_names);
    ge::AttrUtils::GetListInt(this->holder, this->size_var.TYPE, size_types);
    ge::AttrUtils::GetListInt(this->holder, this->size_var.VALUE, size_values);

    size_names.push_back(name);
    size_types.push_back(type);
    size_values.push_back(value);

    ge::AttrUtils::SetListStr(this->holder, this->size_var.NAME, size_names);
    ge::AttrUtils::SetListInt(this->holder, this->size_var.TYPE, size_types);
    ge::AttrUtils::SetListInt(this->holder, this->size_var.VALUE, size_values);

    ge::AttrUtils::SetInt(this->holder, this->size_var.NUM, num_of_size_var + 1);

    return new_size;
}

SizeVar Graph::CreateSizeVar(const std::string& name) {
    return Graph::CreateSizeVar(name, SizeVar::SIZE_TYPE_VAR, 0);
}

SizeVar Graph::CreateSizeVar(const std::string& name, const int64_t value) {
    return Graph::CreateSizeVar(name, SizeVar::SIZE_TYPE_CONST, value);
}

Axis Graph::CreateAxis(const std::string& name, Axis::Type type, const SizeExpr& size, const vector<AxisId>&& from) {
    int64_t num_of_axis = 0;
    ge::AttrUtils::GetInt(this->holder, this->axis.NUM, num_of_axis);

    Axis new_axis;
    new_axis.id = num_of_axis;
    new_axis.type = type;
    new_axis.name = name;
    new_axis.size = size;
    new_axis.from = from;

    vector<string> axis_names;
    vector<Axis::Type> axis_types;
    vector<vector<SizeVarId>> axis_size_num;
    vector<vector<SizeVarId>> axis_size_den;
    vector<vector<AxisId>> axis_from;

    ge::AttrUtils::GetListStr(this->holder, this->axis.NAME, axis_names);
    ge::AttrUtils::GetListInt(this->holder, this->axis.TYPE, axis_types);
    ge::AttrUtils::GetListListInt(this->holder, this->axis.SIZE_NUMS, axis_size_num);
    ge::AttrUtils::GetListListInt(this->holder, this->axis.SIZE_DENS, axis_size_den);
    ge::AttrUtils::GetListListInt(this->holder, this->axis.FROM, axis_from);

    axis_names.push_back(name);
    axis_types.push_back(Axis::AXIS_TYPE_ORIGINAL);
    axis_size_num.push_back(size.nums);
    axis_size_den.push_back(size.dens);
    axis_from.push_back({});

    ge::AttrUtils::SetListStr(this->holder, this->axis.NAME, axis_names);
    ge::AttrUtils::SetListInt(this->holder, this->axis.TYPE, axis_types);
    ge::AttrUtils::SetListListInt(this->holder, this->axis.SIZE_NUMS, axis_size_num);
    ge::AttrUtils::SetListListInt(this->holder, this->axis.SIZE_DENS, axis_size_den);
    ge::AttrUtils::SetListListInt(this->holder, this->axis.FROM, axis_from);

    ge::AttrUtils::SetInt(this->holder, this->axis.NUM, num_of_axis + 1);
    return new_axis;
}

Axis Graph::CreateAxis(const std::string& name, const SizeExpr& size) {
    return CreateAxis(name, Axis::AXIS_TYPE_ORIGINAL, size, {});
}

std::tuple<Axis, Axis> Graph::BlockSplit(AxisId axis) {
    return std::make_tuple(Axis{}, Axis{});
}

std::tuple<Axis, Axis> Graph::TileSplit(AxisId axis) {
    return std::make_tuple(Axis{}, Axis{});
}

Axis Graph::MergeAxis(std::initializer_list<AxisId> axis) {
    return Axis{};
}

void Graph::ApplySplit(NodeView& node, AxisId outter, AxisId inner,
                       AxisId original) {
    return;
}
void Graph::ApplyMerge(NodeView& node, AxisId new_axis,
                       std::initializer_list<AxisId> original) {
    return;
}

NodeView Graph::Find(const char* name) {
    auto graph = ge::GraphUtilsEx::GetComputeGraph(*this);
    auto node = graph->FindNode(name);
    if (node == nullptr) {
      return NodeView{nullptr};
    }

    return NodeView{node};
}

NodeViewVisitor Graph::GetAllNodes() {
    auto graph = ge::GraphUtilsEx::GetComputeGraph(*this);
    return NodeViewVisitor{graph->GetAllNodes()};
}

NodeViewIter::NodeViewIter(NodeViewVisitor::Iterator&& iter)
    : ge::ComputeGraph::Vistor<ge::NodePtr>::Iterator(iter) {}

NodeViewIter& NodeViewIter::operator++() {
    ge::ComputeGraph::Vistor<ge::NodePtr>::Iterator::operator++();
    return *this;
}

NodeView NodeViewIter::operator*() {
  return ge::ComputeGraph::Vistor<ge::NodePtr>::Iterator::operator*();
}

bool NodeViewIter::operator!=(const NodeViewIter& other) const {
  return static_cast<const NodeViewVisitor::Iterator&>(*this) != static_cast<const NodeViewVisitor::Iterator&>(other);
}

NodeViewVisitor::NodeViewVisitor(ge::ComputeGraph::Vistor<ge::NodePtr>&& visitor)
    : ge::ComputeGraph::Vistor<ge::NodePtr>(visitor) {}

NodeViewIter NodeViewVisitor::begin() {
    return NodeViewIter(ge::ComputeGraph::Vistor<ge::NodePtr>::begin());
}

NodeViewIter NodeViewVisitor::end() {
    return NodeViewIter(ge::ComputeGraph::Vistor<ge::NodePtr>::end());
}


