from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter as _register_fx_node_ge_converter

__all__ = ["register_fx_node_ge_converter"]


def register_fx_node_ge_converter(aten_op):
    return _register_fx_node_ge_converter(aten_op)
