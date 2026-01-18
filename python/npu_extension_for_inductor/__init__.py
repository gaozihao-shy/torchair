import atexit
import functools
import os
import torch
import re
import sys
import itertools
from typing import Dict, Tuple, List

import torch.utils._pytree as pytree
from torch._inductor.codegen.common import register_backend_for_device
from torch._inductor import graph as torch__inductor_graph
from torch._ops import OpOverload, OpOverloadPacket
from npu_extension_for_inductor.npu import NPUScheduling, NpuWrapperCodeGen

prims = torch.ops.prims
aten = torch.ops.aten

try:
    import torch_npu
    if hasattr(torch_npu, '_inductor'):
        raise ImportError("torch_npu._inductor already registered, cannot register npu_extension_for_inductor")
    sys.modules['torch_npu._inductor'] = None

    register_backend_for_device("npu", NPUScheduling, NpuWrapperCodeGen)
    from torch._inductor.codegen import cpu_device_op_overrides
    from torch._inductor import config
    config.unroll_reductions_threshold = 1  # disable unroll reductions
    from torch._inductor.runtime.hints import DeviceProperties
    DeviceProperties.multi_processor_count = 0  # disable multi processor count
    from torch._inductor.decomposition import decompositions
    decompositions_whitelist = {
        k: v for k, v in decompositions.items() if k in {aten._to_copy.default}
    }
    decompositions.clear()
    decompositions.update(decompositions_whitelist)
except ImportError:
    pass

if os.getenv("ASCIR_NOT_READY", None) == "1":
    register_backend_for_device("cpu", NPUScheduling, NpuWrapperCodeGen)


def get_node_meta(nodes: List[torch.fx.Node]):
    nodes = [nodes] if isinstance(nodes, torch.fx.Node) else nodes
    metas = []
    for n in nodes:
        if 'val' not in n.meta:
            continue
        metas.extend(pytree.tree_leaves(n.meta['val']))
    return metas


class LowerSummary:
    def __init__(self):
        self.enabled = os.getenv("TORCH_COMPILE_DEBUG", "0") == "1"
        self.lowered_ops = dict()
        self.fallback_ops = dict()

    def _node_key(self, node: torch.fx.Node):
        in_nodes = [n for n in pytree.arg_tree_leaves(*node.args, **node.kwargs) if isinstance(n, torch.fx.Node)]
        input_metas = ','.join([f'Tensor({m.dtype}, {m.shape}, {m.device})' if isinstance(
            m, torch.Tensor) else str(m) for m in get_node_meta(in_nodes)])
        out_metas = ','.join([f'Tensor({m.dtype}, {m.shape}, {m.device})' if isinstance(
            m, torch.Tensor) else str(m) for m in get_node_meta([node])])
        key = f"{node.target}({input_metas}) -> ({out_metas})"
        return key

    def lowered(self, node: torch.fx.Node):
        if not self.enabled:
            return
        key = self._node_key(node)
        self.lowered_ops[key] = self.lowered_ops.get(key, 0) + 1

    def fallback(self, node: torch.fx.Node, reason):
        if not self.enabled:
            return
        key = self._node_key(node) + f"  # reason: {reason}"
        self.fallback_ops[key] = self.fallback_ops.get(key, 0) + 1

    def save(self):
        if not self.enabled:
            return

        for key, count in self.lowered_ops.items():
            print(f"Lowered {count}x {key}", flush=True)

        for key, count in self.fallback_ops.items():
            print(f"Fallback {count}x {key}", flush=True)


_summary = LowerSummary()
atexit.register(lambda: _summary.save())


def patch_fn(model, fn):
    orig_fn = getattr(model, fn)

    def decorator(f):
        @functools.wraps(orig_fn)
        def inner(*args, **kwargs):
            return f(*args, **kwargs, orig_fn=orig_fn)

        setattr(model, fn, inner)
        return inner

    return decorator


def exclude(*args):
    return tuple(args), tuple(args)


def alltypes():
    return ((), ())


_lowering_whitelist: Dict[OpOverload, Tuple[Tuple[torch.dtype], Tuple[torch.dtype]]] = {
    aten.sub.Tensor: exclude(torch.int64),
    aten.abs.default: exclude(torch.int64),
    aten.ge.Scalar: exclude(torch.int64),
    aten.le.Scalar: exclude(torch.int64),
    aten.gt.Scalar: exclude(torch.int64),
    aten.lt.Scalar: exclude(torch.int64),
    aten.mul.Tensor: exclude(torch.int64),
    aten.bitwise_and.Tensor: exclude(torch.int64),
    aten.pow.Tensor_Scalar: exclude(torch.int64),
    aten.add.Tensor: exclude(torch.int64),
    aten.eq.Tensor: exclude(torch.int64),
    aten.ne.Tensor: exclude(torch.int64),
    aten.div.Tensor: exclude(torch.int64),
    aten.rsqrt.default: exclude(torch.int64),
    aten.sqrt.default: exclude(torch.int64),
    aten.full.default: exclude(torch.int64),
    aten.sigmoid.default: exclude(torch.int64),
    aten.new_empty.default: exclude(torch.int64),

    aten.sum.dim_IntList: exclude(torch.int64),
    aten.mean.dim: exclude(torch.int64),
    aten.max.dim: exclude(torch.int64),
    aten.min.dim: exclude(torch.int64),

    aten.unsqueeze.default: exclude(torch.int64),
    aten.reshape.default: exclude(torch.int64),
    aten.squeeze.dim: exclude(torch.int64),
    aten.permute.default: exclude(torch.int64),

    aten.select.int: exclude(torch.int64),
    aten.slice.Tensor: exclude(torch.int64),
    aten._unsafe_view.default: exclude(torch.int64),
    aten.detach.default: exclude(torch.int64),
    aten.remainder.Scalar: exclude(torch.int64),
    aten.clone.default: exclude(torch.int64),

    aten.t.default: exclude(torch.int64),
    aten.transpose.int: exclude(torch.int64),
    aten.zeros_like.default: exclude(torch.int64),
    aten._to_copy.default: exclude(torch.int64),
    aten.arange.default: exclude(torch.int64),
    aten.copy.default: exclude(torch.int64),
    aten.expand.default: exclude(torch.int64),
    aten.floor_divide.default: exclude(torch.int64),

    prims.convert_element_type.default: exclude(torch.int64),
}


@patch_fn(torch__inductor_graph, "fallback_node_due_to_unsupported_type")
def _fallback_node_due_to_unsupported_type(node: torch.fx.Node, allow_cpu_inputs=True, *, orig_fn=None):
    if isinstance(node.target, (torch._ops.OpOverload, torch._ops.HigherOrderOperator)):
        if _lowering_whitelist and node.target not in _lowering_whitelist:
            _summary.fallback(node, "not in lowering whitelist")
            return True

        _done_lowering_me = os.getenv("DONT_LOWERING_ME", None)
        if _done_lowering_me and re.compile(_done_lowering_me).match(str(node.target)):
            _summary.fallback(node, f"DONT_LOWERING_ME={_done_lowering_me} active")
            return True

        in_nodes = [n for n in pytree.arg_tree_leaves(*node.args, **node.kwargs) if isinstance(n, torch.fx.Node)]
        in_metas = get_node_meta(in_nodes)
        out_metas = get_node_meta([node])

        for meta in itertools.chain(in_metas, out_metas):
            if not isinstance(meta, torch._subclasses.FakeTensor):
                continue
            for expr in itertools.chain(meta.shape, meta.stride()):
                if any([v in str(expr) for v in ('ModularIndex', 'Max', 'Min')]):
                    _summary.fallback(node, f"unsupported shape/stride expr {expr} with ['ModularIndex', 'Max', 'Min']")
                    return True

        unsupport_input_dtypes, unsupport_output_dtypes = _lowering_whitelist.get(node.target, alltypes())
        if unsupport_input_dtypes:
            for meta in in_metas:
                if isinstance(meta, torch._subclasses.FakeTensor) and meta.dtype in unsupport_input_dtypes:
                    _summary.fallback(node, f"input dtype {meta.dtype} in {unsupport_input_dtypes}")
                    return True

        if unsupport_output_dtypes:
            for meta in out_metas:
                if isinstance(meta, torch._subclasses.FakeTensor) and meta.dtype in unsupport_output_dtypes:
                    _summary.fallback(node, f"output dtype {meta.dtype} in {unsupport_output_dtypes}")
                    return True

        fallback = orig_fn(node, allow_cpu_inputs=allow_cpu_inputs)
        if fallback:
            _summary.fallback(node, "torch._inductor.lowering.fallback_node_due_to_unsupported_type")
        else:
            _summary.lowered(node)
        return fallback

    return orig_fn(node, allow_cpu_inputs=allow_cpu_inputs)
