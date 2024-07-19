import pkgutil
import importlib
from typing import Callable
import inspect
import os
import json
import unittest
from pathlib import Path

import torchair


def _discover_path_importables(pkg_pth, pkg_name):
    """Yield all importables under a given path and package.

    This is like pkgutil.walk_packages, but does *not* skip over namespace
    packages.
    """
    for dir_path, _d, file_names in os.walk(pkg_pth):
        pkg_dir_path = Path(dir_path)

        if pkg_dir_path.parts[-1] == '__pycache__':
            continue

        if all(Path(_).suffix != '.py' for _ in file_names):
            continue

        rel_pt = pkg_dir_path.relative_to(pkg_pth)
        pkg_pref = '.'.join((pkg_name,) + rel_pt.parts)
        yield from (
            pkg_path
            for _, pkg_path, _ in pkgutil.walk_packages(
            (str(pkg_dir_path),), prefix=f'{pkg_pref}.', onerror=lambda x: print(f'Failed import {x}')
        )
        )


def _read_allow_api_json():
    with open(os.path.join(os.path.dirname(__file__), 'allowlist_for_publicAPI.json')) as allow_file_json:
        allow_api_dict = json.load(allow_file_json)
        allow_api = []
        for key, values in allow_api_dict.items():
            allow_api.extend([f'{key}.{value}' for value in values])
    return allow_api


def _is_alias(public_api_fun_name, public_api):

    if public_api.split('.')[-1] in public_api_fun_name:
        return True
    return False


SKIP_CHECK_MODULES = [
    "torchair._ge_concrete_graph.ge_converter.aten",
    "torchair._ge_concrete_graph.ge_converter.prims",
    "torchair._ge_concrete_graph.auto_generated_ge_raw_ops",
    "torchair._ge_concrete_graph.ge_converter.quantized",
    "torchair._ge_concrete_graph.ge_apis",
    "_ge_concrete_graph.ge_converter.builtin_converters",
    "torchair._ge_concrete_graph.ge_converter.c10d_functional.c10d_functional",
    "torchair._ge_concrete_graph.ge_converter.higher_order",
]


LEGACY_PUBLIC_APIS = [
    "torchair._ge_concrete_graph.continguous.DataType",
    "torchair._ge_concrete_graph.continguous.Tensor",
    "torchair._ge_concrete_graph.continguous.ValuePack",
    "torchair._ge_concrete_graph.continguous.force_op_unknown_shape",
    "torchair._ge_concrete_graph.continguous.hint_int",
    "torchair._ge_concrete_graph.continguous.is_host_data_tensor",
    "torchair._ge_concrete_graph.continguous.is_sym",
    "torchair._ge_concrete_graph.continguous_utils.Any",
    "torchair._ge_concrete_graph.continguous_utils.Argument",
    "torchair._ge_concrete_graph.continguous_utils.Callable",
    "torchair._ge_concrete_graph.continguous_utils.Dict",
    "torchair._ge_concrete_graph.continguous_utils.FakeTensor",
    "torchair._ge_concrete_graph.continguous_utils.List",
    "torchair._ge_concrete_graph.continguous_utils.Target",
    "torchair._ge_concrete_graph.continguous_utils.Tensor",
    "torchair._ge_concrete_graph.continguous_utils.Tuple",
    "torchair._ge_concrete_graph.continguous_utils.Union",
    "torchair._ge_concrete_graph.continguous_utils.detect_fake_mode",
    "torchair._ge_concrete_graph.continguous_utils.gen_contiguous_storagesize",
    "torchair._ge_concrete_graph.continguous_utils.gen_contiguous_stride",
    "torchair._ge_concrete_graph.continguous_utils.is_sym",
    "torchair._ge_concrete_graph.continguous_utils.optimize_view",
    "torchair._ge_concrete_graph.dynamic_output_ops.Any",
    "torchair._ge_concrete_graph.dynamic_output_ops.Callable",
    "torchair._ge_concrete_graph.dynamic_output_ops.DataType",
    "torchair._ge_concrete_graph.dynamic_output_ops.Dict",
    "torchair._ge_concrete_graph.dynamic_output_ops.GraphDef",
    "torchair._ge_concrete_graph.dynamic_output_ops.List",
    "torchair._ge_concrete_graph.dynamic_output_ops.OpDef",
    "torchair._ge_concrete_graph.dynamic_output_ops.Optional",
    "torchair._ge_concrete_graph.dynamic_output_ops.Tensor",
    "torchair._ge_concrete_graph.dynamic_output_ops.TensorDef",
    "torchair._ge_concrete_graph.dynamic_output_ops.TensorDescriptor",
    "torchair._ge_concrete_graph.dynamic_output_ops.TensorSpec",
    "torchair._ge_concrete_graph.dynamic_output_ops.Tuple",
    "torchair._ge_concrete_graph.dynamic_output_ops.Union",
    "torchair._ge_concrete_graph.dynamic_output_ops.auto_convert_to_tensor",
    "torchair._ge_concrete_graph.dynamic_output_ops.compat_as_bytes",
    "torchair._ge_concrete_graph.dynamic_output_ops.compat_as_bytes_list",
    "torchair._ge_concrete_graph.dynamic_output_ops.get_default_ge_graph",
    "torchair._ge_concrete_graph.dynamic_output_ops.next_unique_name",
    "torchair._ge_concrete_graph.dynamic_output_ops.trans_to_list_list_float",
    "torchair._ge_concrete_graph.dynamic_output_ops.trans_to_list_list_int",
    "torchair._ge_concrete_graph.export_config_generete.Dict",
    "torchair._ge_concrete_graph.export_config_generete.List",
    "torchair._ge_concrete_graph.export_config_generete.PathManager",
    "torchair._ge_concrete_graph.export_config_generete.Set",
    "torchair._ge_concrete_graph.export_config_generete.get_export_rank_file_name",
    "torchair._ge_concrete_graph.fx2ge_converter.Any",
    "torchair._ge_concrete_graph.fx2ge_converter.Argument",
    "torchair._ge_concrete_graph.fx2ge_converter.Callable",
    "torchair._ge_concrete_graph.fx2ge_converter.CompilerConfig",
    "torchair._ge_concrete_graph.fx2ge_converter.ConcreteGraphBase",
    "torchair._ge_concrete_graph.fx2ge_converter.DataType",
    "torchair._ge_concrete_graph.fx2ge_converter.Dict",
    "torchair._ge_concrete_graph.fx2ge_converter.FakeTensor",
    "torchair._ge_concrete_graph.fx2ge_converter.Format",
    "torchair._ge_concrete_graph.fx2ge_converter.GeGraph",
    "torchair._ge_concrete_graph.fx2ge_converter.GeTensor",
    "torchair._ge_concrete_graph.fx2ge_converter.GraphDef",
    "torchair._ge_concrete_graph.fx2ge_converter.List",
    "torchair._ge_concrete_graph.fx2ge_converter.OpDef",
    "torchair._ge_concrete_graph.fx2ge_converter.OpOverload",
    "torchair._ge_concrete_graph.fx2ge_converter.OpOverloadPacket",
    "torchair._ge_concrete_graph.fx2ge_converter.Placement",
    "torchair._ge_concrete_graph.fx2ge_converter.Support",
    "torchair._ge_concrete_graph.fx2ge_converter.Target",
    "torchair._ge_concrete_graph.fx2ge_converter.Tensor",
    "torchair._ge_concrete_graph.fx2ge_converter.TensorDef",
    "torchair._ge_concrete_graph.fx2ge_converter.TensorDescriptor",
    "torchair._ge_concrete_graph.fx2ge_converter.TensorSpec",
    "torchair._ge_concrete_graph.fx2ge_converter.Tuple",
    "torchair._ge_concrete_graph.fx2ge_converter.Optional",
    "torchair._ge_concrete_graph.fx2ge_converter.Union",
    "torchair._ge_concrete_graph.fx2ge_converter.ValuePack",
    "torchair._ge_concrete_graph.fx2ge_converter.assert_args_checkout",
    "torchair._ge_concrete_graph.fx2ge_converter.attr_scope",
    "torchair._ge_concrete_graph.fx2ge_converter.compat_as_bytes",
    "torchair._ge_concrete_graph.fx2ge_converter.compute_value_of_sym",
    "torchair._ge_concrete_graph.fx2ge_converter.contextmanager",
    "torchair._ge_concrete_graph.fx2ge_converter.convert_to_tensorboard",
    "torchair._ge_concrete_graph.fx2ge_converter.datetime",
    "torchair._ge_concrete_graph.fx2ge_converter.default_ge_graph",
    "torchair._ge_concrete_graph.fx2ge_converter.defaultdict",
    "torchair._ge_concrete_graph.fx2ge_converter.dump_graph",
    "torchair._ge_concrete_graph.fx2ge_converter.force_op_unknown_shape",
    "torchair._ge_concrete_graph.fx2ge_converter.frozen_data_by_constplaceholder",
    "torchair._ge_concrete_graph.fx2ge_converter.generate_config",
    "torchair._ge_concrete_graph.fx2ge_converter.generate_dynamic_dims_option",
    "torchair._ge_concrete_graph.fx2ge_converter.generate_shape_from_tensor",
    "torchair._ge_concrete_graph.fx2ge_converter.generate_sym_exper",
    "torchair._ge_concrete_graph.fx2ge_converter.get_dim_gears",
    "torchair._ge_concrete_graph.fx2ge_converter.get_export_file_name",
    "torchair._ge_concrete_graph.fx2ge_converter.get_frozen_flag",
    "torchair._ge_concrete_graph.fx2ge_converter.get_sym_int_value",
    "torchair._ge_concrete_graph.fx2ge_converter.get_used_sym_value_mapping",
    "torchair._ge_concrete_graph.fx2ge_converter.guard_view_input",
    "torchair._ge_concrete_graph.fx2ge_converter.initialize_graph_engine",
    "torchair._ge_concrete_graph.fx2ge_converter.is_fake",
    "torchair._ge_concrete_graph.fx2ge_converter.is_host_data_tensor",
    "torchair._ge_concrete_graph.fx2ge_converter.is_sym",
    "torchair._ge_concrete_graph.fx2ge_converter.make_export_graph",
    "torchair._ge_concrete_graph.fx2ge_converter.optimize_reference_op_redundant_copy",
    "torchair._ge_concrete_graph.fx2ge_converter.optimize_sym_pack",
    "torchair._ge_concrete_graph.fx2ge_converter.record_pg_to_graph",
    "torchair._ge_concrete_graph.fx2ge_converter.replace_data_to_refdata",
    "torchair._ge_concrete_graph.fx2ge_converter.sym_to_ge_dtype",
    "torchair._ge_concrete_graph.fx2ge_converter.torch_type_to_ge_proto_type",
    "torchair._ge_concrete_graph.fx2ge_converter.torch_type_to_ge_type",
    "torchair._ge_concrete_graph.fx2ge_converter.update_op_input_name_from_mapping",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.Any",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.Callable",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.ContextManager",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.Device",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.Generator",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.Iterator",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.List",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.Literal",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.NamedTuple",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.Number",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.Optional",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.Sequence",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.SymInt",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.Tensor",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.TensorSpec",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.Tuple",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.TypeVar",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.Union",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.conveter_math_floor",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.conveter_operator_add",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.conveter_operator_floordiv",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.conveter_operator_mul",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.conveter_operator_pow",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.conveter_operator_sub",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.conveter_operator_truediv",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.conveter_sym_float",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.dtype_promote",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.is_sym",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.overload",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.register_fx_node_ge_converter",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Any",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Callable",
    "torchair._ge_concrete_graph.ge_converter.prim.device.ContextManager",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Device",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Generator",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Iterator",
    "torchair._ge_concrete_graph.ge_converter.prim.device.List",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Literal",
    "torchair._ge_concrete_graph.ge_converter.prim.device.NamedTuple",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Number",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Optional",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Sequence",
    "torchair._ge_concrete_graph.ge_converter.prim.device.SymInt",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Tensor",
    "torchair._ge_concrete_graph.ge_converter.prim.device.TensorSpec",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Tuple",
    "torchair._ge_concrete_graph.ge_converter.prim.device.TypeVar",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Union",
    "torchair._ge_concrete_graph.ge_converter.prim.device.conveter_prim_device_default",
    "torchair._ge_concrete_graph.ge_converter.prim.device.overload",
    "torchair._ge_concrete_graph.ge_converter.prim.device.register_fx_node_ge_converter",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Any",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Callable",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.ContextManager",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Device",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Generator",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Iterator",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.List",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Literal",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.NamedTuple",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Number",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Optional",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Sequence",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.SymInt",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Tensor",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.TensorSpec",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Tuple",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.TypeVar",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Union",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.conveter_rngprims_philox_rand_default",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.overload",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.register_fx_node_ge_converter",
    "torchair._ge_concrete_graph.ge_ir_by_protoc_3_13_pb2.AttrDef",
    "torchair._ge_concrete_graph.ge_ir_by_protoc_3_13_pb2.GraphDef",
    "torchair._ge_concrete_graph.ge_ir_by_protoc_3_13_pb2.ModelDef",
    "torchair._ge_concrete_graph.ge_ir_by_protoc_3_13_pb2.NamedAttrs",
    "torchair._ge_concrete_graph.ge_ir_by_protoc_3_13_pb2.OpDef",
    "torchair._ge_concrete_graph.ge_ir_by_protoc_3_13_pb2.ShapeDef",
    "torchair._ge_concrete_graph.ge_ir_by_protoc_3_13_pb2.TensorDef",
    "torchair._ge_concrete_graph.ge_ir_by_protoc_3_13_pb2.TensorDescriptor",
    "torchair._ge_concrete_graph.ge_ir_by_protoc_3_19_pb2.AttrDef",
    "torchair._ge_concrete_graph.ge_ir_by_protoc_3_19_pb2.GraphDef",
    "torchair._ge_concrete_graph.ge_ir_by_protoc_3_19_pb2.ModelDef",
    "torchair._ge_concrete_graph.ge_ir_by_protoc_3_19_pb2.NamedAttrs",
    "torchair._ge_concrete_graph.ge_ir_by_protoc_3_19_pb2.OpDef",
    "torchair._ge_concrete_graph.ge_ir_by_protoc_3_19_pb2.ShapeDef",
    "torchair._ge_concrete_graph.ge_ir_by_protoc_3_19_pb2.TensorDef",
    "torchair._ge_concrete_graph.ge_ir_by_protoc_3_19_pb2.TensorDescriptor",
    "torchair._ge_concrete_graph.ge_ir_pb2.AttrDef",
    "torchair._ge_concrete_graph.ge_ir_pb2.GraphDef",
    "torchair._ge_concrete_graph.ge_ir_pb2.ModelDef",
    "torchair._ge_concrete_graph.ge_ir_pb2.OpDef",
    "torchair._ge_concrete_graph.ge_ir_pb2.ShapeDef",
    "torchair._ge_concrete_graph.ge_ir_pb2.TensorDef",
    "torchair._ge_concrete_graph.ge_ir_pb2.TensorDescriptor",
    "torchair._ge_concrete_graph.graph_pass.Any",
    "torchair._ge_concrete_graph.graph_pass.Callable",
    "torchair._ge_concrete_graph.graph_pass.Dict",
    "torchair._ge_concrete_graph.graph_pass.GeTensor",
    "torchair._ge_concrete_graph.graph_pass.GraphDef",
    "torchair._ge_concrete_graph.graph_pass.List",
    "torchair._ge_concrete_graph.graph_pass.OpDef",
    "torchair._ge_concrete_graph.graph_pass.Placement",
    "torchair._ge_concrete_graph.graph_pass.TensorDef",
    "torchair._ge_concrete_graph.graph_pass.TensorDescriptor",
    "torchair._ge_concrete_graph.graph_pass.Tuple",
    "torchair._ge_concrete_graph.graph_pass.Union",
    "torchair._ge_concrete_graph.graph_pass.compat_as_bytes",
    "torchair._ge_concrete_graph.graph_pass.defaultdict",
    "torchair._ge_concrete_graph.graph_pass.generate_shape_from_tensor",
    "torchair._ge_concrete_graph.graph_pass.namedtuple",
    "torchair._ge_concrete_graph.graph_pass.torch_type_to_ge_type",
    "torchair._ge_concrete_graph.graph_pass.update_op_input_name_from_mapping",
    "torchair._ge_concrete_graph.utils.Any",
    "torchair._ge_concrete_graph.utils.Callable",
    "torchair._ge_concrete_graph.utils.DataType",
    "torchair._ge_concrete_graph.utils.Dict",
    "torchair._ge_concrete_graph.utils.GraphDef",
    "torchair._ge_concrete_graph.utils.List",
    "torchair._ge_concrete_graph.utils.PathManager",
    "torchair._ge_concrete_graph.utils.Tensor",
    "torchair._ge_concrete_graph.utils.Tuple",
    "torchair._ge_concrete_graph.utils.Union",
    "torchair._ge_concrete_graph.utils.compat_as_bytes",
    "torchair._ge_concrete_graph.utils.get_default_ge_graph",
    "torchair._ge_concrete_graph.utils.is_sym",
    "torchair._ge_concrete_graph.utils.torch_type_to_ge_type",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.Any",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.Callable",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.ContextManager",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.Device",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.Generator",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.Iterator",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.List",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.Literal",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.NamedTuple",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.Number",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.Optional",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.Sequence",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.SymInt",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.Tensor",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.TensorSpec",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.Tuple",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.TypeVar",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.Union",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.conveter_math_floor",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.conveter_operator_add",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.conveter_operator_floordiv",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.conveter_operator_mul",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.conveter_operator_pow",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.conveter_operator_sub",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.conveter_operator_truediv",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.conveter_sym_float",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.dtype_promote",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.is_sym",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.overload",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.register_fx_node_ge_converter",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Any",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Callable",
    "torchair._ge_concrete_graph.ge_converter.prim.device.ContextManager",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Device",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Generator",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Iterator",
    "torchair._ge_concrete_graph.ge_converter.prim.device.List",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Literal",
    "torchair._ge_concrete_graph.ge_converter.prim.device.NamedTuple",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Number",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Optional",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Sequence",
    "torchair._ge_concrete_graph.ge_converter.prim.device.SymInt",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Tensor",
    "torchair._ge_concrete_graph.ge_converter.prim.device.TensorSpec",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Tuple",
    "torchair._ge_concrete_graph.ge_converter.prim.device.TypeVar",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Union",
    "torchair._ge_concrete_graph.ge_converter.prim.device.conveter_prim_device_default",
    "torchair._ge_concrete_graph.ge_converter.prim.device.overload",
    "torchair._ge_concrete_graph.ge_converter.prim.device.register_fx_node_ge_converter",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Any",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Callable",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.ContextManager",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Device",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Generator",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Iterator",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.List",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Literal",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.NamedTuple",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Number",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Optional",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Sequence",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.SymInt",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Tensor",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.TensorSpec",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Tuple",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.TypeVar",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Union",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.conveter_rngprims_philox_rand_default",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.overload",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.register_fx_node_ge_converter",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Any",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Callable",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.ContextManager",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Device",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Generator",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Iterator",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.List",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Literal",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.NamedTuple",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Number",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Optional",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Sequence",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.SymInt",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Tensor",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.TensorSpec",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Tuple",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.TypeVar",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.Union",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.conveter_rngprims_philox_rand_default",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.overload",
    "torchair._ge_concrete_graph.ge_converter.rngprims.philox_rand.register_fx_node_ge_converter",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Any",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Callable",
    "torchair._ge_concrete_graph.ge_converter.prim.device.ContextManager",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Device",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Generator",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Iterator",
    "torchair._ge_concrete_graph.ge_converter.prim.device.List",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Literal",
    "torchair._ge_concrete_graph.ge_converter.prim.device.NamedTuple",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Number",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Optional",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Sequence",
    "torchair._ge_concrete_graph.ge_converter.prim.device.SymInt",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Tensor",
    "torchair._ge_concrete_graph.ge_converter.prim.device.TensorSpec",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Tuple",
    "torchair._ge_concrete_graph.ge_converter.prim.device.TypeVar",
    "torchair._ge_concrete_graph.ge_converter.prim.device.Union",
    "torchair._ge_concrete_graph.ge_converter.prim.device.conveter_prim_device_default",
    "torchair._ge_concrete_graph.ge_converter.prim.device.overload",
    "torchair._ge_concrete_graph.ge_converter.prim.device.register_fx_node_ge_converter",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allgather.Any",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allgather.Callable",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allgather.Dict",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allgather.Iterator",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allgather.List",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allgather.Optional",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allgather.Tensor",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allgather.Tuple",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allgather.Union",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allgather.conveter_allgather_in_tensor",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allgather.get_group_name_and_record",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allgather.register_decomposition",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allgather.register_fx_node_ge_converter",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allreduce.Any",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allreduce.Callable",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allreduce.Dict",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allreduce.Iterator",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allreduce.Library",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allreduce.List",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allreduce.Optional",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allreduce.Tensor",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allreduce.Tuple",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allreduce.Union",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allreduce.conveter_allreduce",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allreduce.get_group_name_and_record",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allreduce.normalize_reduceop_type",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allreduce.register_fx_node_ge_converter",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allreduce.torch_all_reduce",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_alltoall.Any",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_alltoall.Callable",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_alltoall.DataType",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_alltoall.Dict",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_alltoall.Iterator",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_alltoall.List",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_alltoall.Optional",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_alltoall.Tensor",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_alltoall.Tuple",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_alltoall.Union",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_alltoall.convert_all_to_all_single_npu",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_alltoall.dtype_promote",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_alltoall.get_group_name_and_record",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_alltoall.register_decomposition",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_alltoall.register_fx_node_ge_converter",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_broadcast.Any",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_broadcast.Callable",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_broadcast.Dict",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_broadcast.Iterator",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_broadcast.List",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_broadcast.Optional",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_broadcast.Tuple",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_broadcast.Union",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_broadcast.conveter_broadcast",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_broadcast.get_group_name_and_record",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_broadcast.register_fx_node_ge_converter",
    "torchair._ge_concrete_graph.ge_converter.experimental.patch_for_hcom_allreduce.backup_custom_all_reduce",
    "torchair._ge_concrete_graph.ge_converter.experimental.patch_for_hcom_allreduce.get_npu_all_reduce",
    "torchair._ge_concrete_graph.continguous.gen_contiguous_storagesize",
    "torchair._ge_concrete_graph.continguous.gen_contiguous_stride",
    "torchair._ge_concrete_graph.continguous.get_sym_node_from_graph",
    "torchair._ge_concrete_graph.continguous.is_contiguous",
    "torchair._ge_concrete_graph.continguous.optimize_view",
    "torchair._ge_concrete_graph.continguous_utils.ViewFakeTensor",
    "torchair._ge_concrete_graph.continguous_utils.guard_view_input",
    "torchair._ge_concrete_graph.continguous_utils.is_view_case",
    "torchair._ge_concrete_graph.continguous_utils.set_fake_mapsym",
    "torchair._ge_concrete_graph.continguous_utils.set_ge_outputs",
    "torchair._ge_concrete_graph.continguous_utils.set_meta_tensor_info",
    "torchair._ge_concrete_graph.dynamic_output_ops.AssistHelp",
    "torchair._ge_concrete_graph.dynamic_output_ops.BarrierTakeMany",
    "torchair._ge_concrete_graph.dynamic_output_ops.Batch",
    "torchair._ge_concrete_graph.dynamic_output_ops.BoostedTreesBucketize",
    "torchair._ge_concrete_graph.dynamic_output_ops.CTCBeamSearchDecoder",
    "torchair._ge_concrete_graph.dynamic_output_ops.ConcatOffset",
    "torchair._ge_concrete_graph.dynamic_output_ops.ConcatOffsetD",
    "torchair._ge_concrete_graph.dynamic_output_ops.Copy",
    "torchair._ge_concrete_graph.dynamic_output_ops.DynamicPartition",
    "torchair._ge_concrete_graph.dynamic_output_ops.DynamicRNNGrad",
    "torchair._ge_concrete_graph.dynamic_output_ops.GetNext",
    "torchair._ge_concrete_graph.dynamic_output_ops.GroupedMatmul",
    "torchair._ge_concrete_graph.dynamic_output_ops.HcomBroadcast",
    "torchair._ge_concrete_graph.dynamic_output_ops.IdentityN",
    "torchair._ge_concrete_graph.dynamic_output_ops.IteratorGetNext",
    "torchair._ge_concrete_graph.dynamic_output_ops.MapPeek",
    "torchair._ge_concrete_graph.dynamic_output_ops.MapUnstage",
    "torchair._ge_concrete_graph.dynamic_output_ops.MapUnstageNoKey",
    "torchair._ge_concrete_graph.dynamic_output_ops.OrderedMapPeek",
    "torchair._ge_concrete_graph.dynamic_output_ops.OrderedMapUnstage",
    "torchair._ge_concrete_graph.dynamic_output_ops.OrderedMapUnstageNoKey",
    "torchair._ge_concrete_graph.dynamic_output_ops.QueueDequeue",
    "torchair._ge_concrete_graph.dynamic_output_ops.QueueDequeueMany",
    "torchair._ge_concrete_graph.dynamic_output_ops.QueueDequeueUpTo",
    "torchair._ge_concrete_graph.dynamic_output_ops.ScatterList",
    "torchair._ge_concrete_graph.dynamic_output_ops.ShapeN",
    "torchair._ge_concrete_graph.dynamic_output_ops.SparseSplit",
    "torchair._ge_concrete_graph.dynamic_output_ops.Split",
    "torchair._ge_concrete_graph.dynamic_output_ops.SplitD",
    "torchair._ge_concrete_graph.dynamic_output_ops.SplitV",
    "torchair._ge_concrete_graph.dynamic_output_ops.SplitVD",
    "torchair._ge_concrete_graph.dynamic_output_ops.StagePeek",
    "torchair._ge_concrete_graph.dynamic_output_ops.SwitchN",
    "torchair._ge_concrete_graph.dynamic_output_ops.Unpack",
    "torchair._ge_concrete_graph.dynamic_output_ops.Unstage",
    "torchair._ge_concrete_graph.export_config_generete.generate_config",
    "torchair._ge_concrete_graph.fx2ge_converter.Converter",
    "torchair._ge_concrete_graph.fx2ge_converter.ExecutorType",
    "torchair._ge_concrete_graph.fx2ge_converter.ExportSuccess",
    "torchair._ge_concrete_graph.fx2ge_converter.GeConcreteGraph",
    "torchair._ge_concrete_graph.fx2ge_converter.SymOutput",
    "torchair._ge_concrete_graph.fx2ge_converter.ViewOfInput",
    "torchair._ge_concrete_graph.fx2ge_converter.declare_supported",
    "torchair._ge_concrete_graph.fx2ge_converter.empty_function",
    "torchair._ge_concrete_graph.fx2ge_converter.get_checkpoint_func",
    "torchair._ge_concrete_graph.fx2ge_converter.get_meta_outputs",
    "torchair._ge_concrete_graph.fx2ge_converter.register_checkpoint_func",
    "torchair._ge_concrete_graph.fx2ge_converter.set_ge_outputs",
    "torchair._ge_concrete_graph.graph_pass.frozen_data_by_constplaceholder",
    "torchair._ge_concrete_graph.graph_pass.get_frozen_flag",
    "torchair._ge_concrete_graph.graph_pass.optimize_reference_op_redundant_copy",
    "torchair._ge_concrete_graph.graph_pass.optimize_sym_pack",
    "torchair._ge_concrete_graph.graph_pass.ref_op_info",
    "torchair._ge_concrete_graph.graph_pass.remove_dead_data_and_reorder_data_index",
    "torchair._ge_concrete_graph.graph_pass.replace_data_to_refdata",
    "torchair._ge_concrete_graph.supported_declaration.BF16",
    "torchair._ge_concrete_graph.supported_declaration.BOOL",
    "torchair._ge_concrete_graph.supported_declaration.F16",
    "torchair._ge_concrete_graph.supported_declaration.F32",
    "torchair._ge_concrete_graph.supported_declaration.F64",
    "torchair._ge_concrete_graph.supported_declaration.I16",
    "torchair._ge_concrete_graph.supported_declaration.I32",
    "torchair._ge_concrete_graph.supported_declaration.I64",
    "torchair._ge_concrete_graph.supported_declaration.I8",
    "torchair._ge_concrete_graph.supported_declaration.Support",
    "torchair._ge_concrete_graph.supported_declaration.T",
    "torchair._ge_concrete_graph.supported_declaration.U8",
    "torchair._ge_concrete_graph.utils.Placement",
    "torchair._ge_concrete_graph.utils.compute_value_of_sym",
    "torchair._ge_concrete_graph.utils.convert_to_pbtxt",
    "torchair._ge_concrete_graph.utils.convert_to_tensorboard",
    "torchair._ge_concrete_graph.utils.dtype_promote",
    "torchair._ge_concrete_graph.utils.dump_graph",
    "torchair._ge_concrete_graph.utils.force_op_unknown_shape",
    "torchair._ge_concrete_graph.utils.generate_shape_from_tensor",
    "torchair._ge_concrete_graph.utils.generate_sym_exper",
    "torchair._ge_concrete_graph.utils.get_graph_input_placements",
    "torchair._ge_concrete_graph.utils.get_group_name_and_record",
    "torchair._ge_concrete_graph.utils.get_sym_int_value",
    "torchair._ge_concrete_graph.utils.get_used_sym_value_mapping",
    "torchair._ge_concrete_graph.utils.get_used_syms_in_meta",
    "torchair._ge_concrete_graph.utils.is_host_data_tensor",
    "torchair._ge_concrete_graph.utils.is_integral_type",
    "torchair._ge_concrete_graph.utils.normalize_reduceop_type",
    "torchair._ge_concrete_graph.utils.record_pg_to_graph",
    "torchair._ge_concrete_graph.utils.specific_op_input_layout",
    "torchair._ge_concrete_graph.utils.specific_op_output_layout",
    "torchair._ge_concrete_graph.utils.update_op_input_name_from_mapping",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allgather.allgather_decomposition",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allgather.allgather_in_different_size",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allgather.allgather_in_same_size",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allgather.allgather_in_tensor_meta",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allgather.allgather_in_tensor_npu",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allgather.allgather_meta",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allgather.allgather_npu",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allgather.check_same_size",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allgather.npu_all_gather_patch_dist",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allgather.npu_allgather_in_tensor_patch_dist",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allreduce.adapter_functional_collectives_all_reduce",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allreduce.allreduce_cpu",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allreduce.allreduce_meta",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allreduce.allreduce_npu",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allreduce.backup_custom_all_reduce",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allreduce.functional_collectives_context",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allreduce.get_npu_all_reduce",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_allreduce.npu_all_reduce",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_alltoall.all_to_all_decomposition",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_alltoall.all_to_all_single_decomposition",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_alltoall.npu_all_to_all",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_alltoall.npu_all_to_all_meta",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_alltoall.npu_all_to_all_patch_dist",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_alltoall.npu_all_to_all_single",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_alltoall.npu_all_to_all_single_meta",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_alltoall.npu_all_to_all_single_npu_meta",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_alltoall.npu_all_to_all_single_patch_dist",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_broadcast.broadcast_meta",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_broadcast.broadcast_npu",
    "torchair._ge_concrete_graph.ge_converter.experimental.hcom_broadcast.npu_broadcast_patch_dist",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.is_sym",
    "torchair._ge_concrete_graph.utils.is_sym",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.is_sym",
    "torchair._ge_concrete_graph.fx2ge_converter.torch_type_to_ge_proto_type",
    "torchair._ge_concrete_graph.fx2ge_converter.sym_to_ge_dtype",
    "torchair._ge_concrete_graph.continguous.is_sym",
    "torchair._ge_concrete_graph.continguous_utils.is_sym",
    "torchair._ge_concrete_graph.continguous.is_sym",
    "torchair._ge_concrete_graph.dynamic_output_ops.trans_to_list_list_float",
    "torchair._ge_concrete_graph.fx2ge_converter.assert_args_checkout",
    "torchair._ge_concrete_graph.fx2ge_converter.attr_scope",
    "torchair._ge_concrete_graph.fx2ge_converter.default_ge_graph",
    "torchair._ge_concrete_graph.fx2ge_converter.is_sym",
    "torchair._ge_concrete_graph.fx2ge_converter.sym_to_ge_dtype",
    "torchair._ge_concrete_graph.fx2ge_converter.torch_type_to_ge_proto_type",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.is_sym",
    "torchair._ge_concrete_graph.utils.is_sym",
    "torchair._ge_concrete_graph.ge_converter.builtin_converters.is_sym",
]



class TestPublicBindings(unittest.TestCase):
    @staticmethod
    def _is_mod_public(modname):
        split_strs = modname.split('.')
        for elem in split_strs:
            if elem.startswith("_"):
                return False
        return True

    @staticmethod
    def _is_legacy_public(modname):
        for mod in SKIP_CHECK_MODULES:
            if modname.startswith(mod):
                return True

        if modname in LEGACY_PUBLIC_APIS:
            return True
        return False

    def test_correct_module_names(self):
        '''
        An API is considered public, if  its  `__module__` starts with `torchair.`
        and there is no name in `__module__` or the object itself that starts with “_”.
        Each public package should either:
        - (preferred) Define `__all__` and all callables and classes in there must have their
         `__module__` start with the current submodule's path. Things not in `__all__` should
          NOT have their `__module__` start with the current submodule.
        - (for simple python-only modules) Not define `__all__` and all the elements in `dir(submod)` must have their
          `__module__` that start with the current submodule.
        '''
        failure_list = []
        allow_api = _read_allow_api_json()
        public_api_fun_name = set()
        for api in allow_api:
            public_api_fun_name.add(api.split('.')[-1])

        def test_module(modname):
            try:
                if "__main__" in modname:
                    return
                mod = importlib.import_module(modname)
            except Exception:
                # It is ok to ignore here as we have a test above that ensures
                # this should never happen
                return

            if not self._is_mod_public(modname):
                return

                # verifies that each public API has the correct module name and naming semantics

            def check_one_element(elem, modname, mod, *, is_public, is_all):
                if self._is_legacy_public(f'{modname}.{elem}'):
                    return
                obj = getattr(mod, elem)
                if not (isinstance(obj, Callable) or inspect.isclass(obj)):
                    return
                elem_module = getattr(obj, '__module__', None)
                # Only used for nice error message below
                why_not_looks_public = ""
                if elem_module is None:
                    why_not_looks_public = "because it does not have a `__module__` attribute"
                elem_modname_starts_with_mod = elem_module is not None and \
                                               elem_module.startswith(modname) and \
                                               '._' not in elem_module
                if not why_not_looks_public and not elem_modname_starts_with_mod:
                    why_not_looks_public = f"because its `__module__` attribute (`{elem_module}`) is not within the " \
                                           f"torch library or does not start with the submodule where it is " \
                                           f"defined (`{modname}`)"
                # elem's name must NOT begin with an `_` and it's module name
                # SHOULD start with it's current module since it's a public API
                looks_public = not elem.startswith('_') and elem_modname_starts_with_mod
                if not why_not_looks_public and not looks_public:
                    why_not_looks_public = f"because it starts with `_` (`{elem}`)"

                if is_public != looks_public:
                    if is_public:
                        why_is_public = f"it is inside the module's (`{modname}`) `__all__`" if is_all else \
                            "it is an attribute that does not start with `_` on a module that " \
                            "does not have `__all__` defined"
                        fix_is_public = f"remove it from the modules's (`{modname}`) `__all__`" if is_all else \
                            f"either define a `__all__` for `{modname}` or add a `_` at the beginning of the name"
                    else:
                        assert is_all
                        why_is_public = f"it is not inside the module's (`{modname}`) `__all__`"
                        fix_is_public = f"add it from the modules's (`{modname}`) `__all__`"

                    if looks_public:
                        why_looks_public = "it does look public because it follows the rules from the doc above " \
                                           "(does not start with `_` and has a proper `__module__`)."
                        fix_looks_public = "make its name start with `_`"
                    else:
                        why_looks_public = why_not_looks_public
                        if not elem_modname_starts_with_mod:
                            fix_looks_public = "make sure the `__module__` is properly set and points to a submodule " \
                                               f"of `{modname}`"
                        else:
                            fix_looks_public = "remove the `_` at the beginning of the name"

                    failure_list.append(f"# {modname}.{elem}:")
                    is_public_str = "" if is_public else " NOT"
                    failure_list.append(f"  - Is{is_public_str} public: {why_is_public}")
                    looks_public_str = "" if looks_public else " NOT"
                    failure_list.append(f"  - Does{looks_public_str} look public: {why_looks_public}")
                    # Swap the str below to avoid having to create the NOT again
                    failure_list.append("  - You can do either of these two things to fix this problem:")
                    failure_list.append(f"    - To make it{looks_public_str} public: {fix_is_public}")
                    failure_list.append(f"    - To make it{is_public_str} look public: {fix_looks_public}")

                if is_public and looks_public:
                    public_api = f"{modname}.{elem}"
                    if public_api not in allow_api and not _is_alias(public_api_fun_name, public_api):
                        failure_list.append(f"# {public_api} is public api, "
                                            f"please add it to allowlist_for_publicAPI.json.")

            if hasattr(mod, '__all__'):
                public_api = mod.__all__
                all_api = dir(mod)
                for elem in all_api:
                    check_one_element(elem, modname, mod, is_public=elem in public_api, is_all=True)
            else:
                all_api = dir(mod)
                for elem in all_api:
                    if not elem.startswith('_'):
                        check_one_element(elem, modname, mod, is_public=True, is_all=False)

        for modname in _discover_path_importables(str(torchair.__path__[0]), "torchair"):
            test_module(modname)

        test_module('torchair')

        msg = "All the APIs below do not meet our guidelines for public API from " \
              "pytorch wiki Public-API-definition-and-documentation.\n"
        msg += "Make sure that everything that is public is expected (in particular that the module " \
               "has a properly populated `__all__` attribute) and that everything that is supposed to be public " \
               "does look public (it does not start with `_` and has a `__module__` that is properly populated)."
        msg += "\n\nFull list:\n"
        msg += "\n".join(map(str, failure_list))

        # empty lists are considered false in python
        self.assertTrue(not failure_list, msg)


if __name__ == '__main__':
    unittest.main()
