#include "ascir.h"

#include "graph_utils_ex.h"

using namespace ascir;

Graph::Graph(const char* name) : ge::Graph(name) {}

SizeVar Graph::CreateSizeVar(const std::string& name, SizeVar::Type type, int64_t value) {
    auto graph = ge::GraphUtilsEx::GetComputeGraph(*this);

    int64_t num_of_size_var = 0;
    ge::AttrUtils::GetInt(graph, Graph::Attr::SizeVar::NUM, num_of_size_var);

    SizeVar new_size;
    new_size.id = num_of_size_var;
    new_size.name = name;
    new_size.type = type;
    new_size.value = value;

    vector<string> size_names;
    vector<Axis::Type> size_types;
    vector<int64_t> size_values;

    ge::AttrUtils::GetListStr(graph, Graph::Attr::SizeVar::NAME, size_names);
    ge::AttrUtils::GetListInt(graph, Graph::Attr::SizeVar::TYPE, size_types);
    ge::AttrUtils::GetListInt(graph, Graph::Attr::SizeVar::VALUE, size_values);

    size_names.push_back(name);
    size_types.push_back(type);
    size_values.push_back(value);

    ge::AttrUtils::SetListStr(graph, Graph::Attr::SizeVar::NAME, size_names);
    ge::AttrUtils::SetListInt(graph, Graph::Attr::SizeVar::TYPE, size_types);
    ge::AttrUtils::SetListInt(graph, Graph::Attr::SizeVar::VALUE, size_values);

    ge::AttrUtils::SetInt(graph, Graph::Attr::SizeVar::NUM, num_of_size_var + 1);

    return new_size;
}

SizeVar Graph::CreateSizeVar(const std::string& name) {
    return Graph::CreateSizeVar(name, SizeVar::SIZE_TYPE_VAR, 0);
}

SizeVar Graph::CreateSizeVar(const std::string& name, const int64_t value) {
    return Graph::CreateSizeVar(name, SizeVar::SIZE_TYPE_CONST, value);
}

Axis Graph::CreateAxis(const std::string& name, Axis::Type type, const SizeExpr& size, const vector<AxisId>&& from) {
    auto graph = ge::GraphUtilsEx::GetComputeGraph(*this);

    int64_t num_of_axis = 0;
    ge::AttrUtils::GetInt(graph, Graph::Attr::Axis::NUM, num_of_axis);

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

    ge::AttrUtils::GetListStr(graph, Graph::Attr::Axis::NAME, axis_names);
    ge::AttrUtils::GetListInt(graph, Graph::Attr::Axis::TYPE, axis_types);
    ge::AttrUtils::GetListListInt(graph, Graph::Attr::Axis::SIZE_NUM,
                                  axis_size_num);
    ge::AttrUtils::GetListListInt(graph, Graph::Attr::Axis::SIZE_DEN,
                                  axis_size_den);
    ge::AttrUtils::GetListListInt(graph, Graph::Attr::Axis::FROM, axis_from);

    axis_names.push_back(name);
    axis_types.push_back(Axis::AXIS_TYPE_ORIGINAL);
    axis_size_num.push_back(size.nums);
    axis_size_den.push_back(size.dens);
    axis_from.push_back({});

    ge::AttrUtils::SetListStr(graph, Graph::Attr::Axis::NAME, axis_names);
    ge::AttrUtils::SetListInt(graph, Graph::Attr::Axis::TYPE, axis_types);
    ge::AttrUtils::SetListListInt(graph, Graph::Attr::Axis::SIZE_NUM,
                                  axis_size_num);
    ge::AttrUtils::SetListListInt(graph, Graph::Attr::Axis::SIZE_DEN,
                                  axis_size_den);
    ge::AttrUtils::SetListListInt(graph, Graph::Attr::Axis::FROM, axis_from);

    ge::AttrUtils::SetInt(graph, Graph::Attr::Axis::NUM, num_of_axis + 1);
    return new_axis;
}

Axis Graph::CreateAxis(const std::string& name, const SizeExpr& size) {
    return CreateAxis(name, Axis::AXIS_TYPE_ORIGINAL, size, {});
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
