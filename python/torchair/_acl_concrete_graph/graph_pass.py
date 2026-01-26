from collections import defaultdict
from dataclasses import dataclass
import itertools
from typing import Any, Optional, List, Callable, Dict, Set
import threading
import operator
import warnings

import torch
from torch import fx
from torch.fx import GraphModule
from torch.fx.experimental.symbolic_shapes import GuardOnDataDependentSymNode

from torchair.core.utils import logger
from torchair._utils.graph_utils import debug_compare_fx_graphs
from torchair.configs.compiler_config import CompilerConfig

try:
    from torch._C._dynamo.guards import compute_overlapping_tensors
except ImportError:
    compute_overlapping_tensors = None
    logger.debug("function[compute_overlapping_tensors] is not support on torch < 2.6")

try:
    from torch._dynamo.utils import ReinplaceCounters, ReInplaceTrigger
except ImportError:
    ReinplaceCounters = None
    ReInplaceTrigger = None
    logger.debug("function[ReinplaceCounters] and function[ReInplaceTrigger] is not support on torch < 2.6")

try:
    from torch.utils._ordered_set import OrderedSet
except Exception:
    logger.debug("function[OrderedSet] is not support on torch < 2.6")

# try to import necessary tools from pytorch for reinplace
(
    _FunctionalizationMetadataProp,
    _get_view_inverse_node_usages,
    _get_all_later_node_usages,
    _maybe_get_inplace_op,
    _is_view_op,
    _VIEW_INVERSE_MAP,
    StorageWeakRef,
    FakeTensor,
    pytree,
    tree_map_only,
) = (None,) * 10

# flag which indicates whether torchair reinplace_with_multi_stream_check with multi-stream is available
_HAS_INTERNAL_REINPLACE_TOOL = False

try:
    from torch.multiprocessing.reductions import StorageWeakRef
    from torch._subclasses.fake_tensor import FakeTensor
    from torch.utils import _pytree as pytree
    from torch.utils._pytree import tree_map_only
    from torch.fx.passes.reinplace import (
        _FunctionalizationMetadataProp,
        _get_view_inverse_node_usages,
        _get_all_later_node_usages,
        _maybe_get_inplace_op,
        _is_view_op,
        _VIEW_INVERSE_MAP,
    )
    _HAS_INTERNAL_REINPLACE_TOOL = True
except ImportError as e:
    logger.debug(
        f"Can not import tool functions from torch.fx.passes.reinplace (Torch {torch.__version__}), "
        f"reinplace_with_multi_stream_check is not available, with error: {e}"
    )
        

aten = torch.ops.aten
# Operators that don't depend on the tensor data
META_ONLY_OPS = {
    aten.sym_size.int,
    aten.sym_stride.int,
    aten.sym_numel.default,
    aten.sym_storage_offset.default,
}


# multi-stream checker for reinplace
def check_multi_stream_for_single_reinplace(node: torch.fx.Node) -> bool:
    """
    Check whether there are multiple streams in the current node when reinplacing.


    Note: For single reinplace operators,
          we just need to verify the 0th input support reinplaces under multiple streams
    """
    from torchair._acl_concrete_graph.utils import ReinplaceStreamChecker
    checker = ReinplaceStreamChecker()
    return checker.check_single_reinplace(node)


def check_multi_stream_for_multi_reinplace(node: torch.fx.Node) -> bool:
    """
    Check whether there are multiple streams in the current node when reinplacing.

    Note: For operators with multi_reinplace,
          we need to verify that all inputs support reinplaces under multiple streams
    """
    from torchair._acl_concrete_graph.utils import ReinplaceStreamChecker
    checker = ReinplaceStreamChecker()
    return checker.check_multi_reinplace(node)


def check_multi_stream_for_auto_functionalize(node: torch.fx.Node, mutated_arg: torch.fx.Node) -> bool:
    """
    Check whether there are multiple streams in the current node when reinplacing.

    Note: For operators with auto_functionalize scenarios.
          we need to verify that all inputs support reinplaces under multiple streams
    """
    from torchair._acl_concrete_graph.utils import ReinplaceStreamChecker
    checker = ReinplaceStreamChecker()
    return checker.check_auto_functionalize(node, mutated_arg)


@dataclass(frozen=True)
class InplaceableNpuOp:
    inplace_op: Callable[..., Any]
    mutated_arg: List[int]
    extra_check: Callable[[torch.fx.Node], bool] = lambda node: True


inplaceable_npu_ops: Dict[Callable[..., Any], InplaceableNpuOp] = {}


def register_inplaceable_npu_op(
    functional_op_name: str,
    inplace_op_name: str,
    mutated_arg: List[int],
    extra_check: Callable[[torch.fx.Node], bool] = check_multi_stream_for_multi_reinplace,
):
    """
    Register a multi-inplace NPU operator for reinplace optimization.
    
    Args:
        functional_op_name: Name of the functional operator (e.g., "npu_kv_rmsnorm_rope_cache_v2_functional")
        inplace_op_name: Name of the inplace operator (e.g., "npu_kv_rmsnorm_rope_cache_v2")
        mutated_arg: List of argument indices that will be mutated (0-based index in args)
        extra_check: Optional stream check function (default: check_multi_stream_for_multi_reinplace)
    """
    if hasattr(torch.ops.npu, inplace_op_name):
        functional_op = getattr(torch.ops.npu, functional_op_name, None)
        inplace_op = getattr(torch.ops.npu, inplace_op_name, None)
        if functional_op is not None and inplace_op is not None:
            functional_op_default = getattr(functional_op, "default", functional_op)
            inplace_op_default = getattr(inplace_op, "default", inplace_op)
            inplaceable_npu_ops[functional_op_default] = InplaceableNpuOp(
                inplace_op=inplace_op_default,
                mutated_arg=mutated_arg,
                extra_check=extra_check,
            )


# npu_kv_rmsnorm_rope_cache_v2(Tensor kv, Tensor gamma, Tensor cos, Tensor sin, Tensor index, 
#                              Tensor(a!) k_cache, Tensor(b!) ckv_cache, *,...)
# Inplace args: [5]k_cache, [6]ckv_cache
register_inplaceable_npu_op("npu_kv_rmsnorm_rope_cache_v2_functional", "npu_kv_rmsnorm_rope_cache_v2", mutated_arg=[5, 6])
# npu_mla_prolog_v3(Tensor token_x, Tensor weight_dq, Tensor weight_uq_qr, Tensor weight_uk, Tensor weight_dkv_kr, Tensor rmsnorm_gamma_cq, 
#                   Tensor rmsnorm_gamma_ckv, Tensor rope_sin, Tensor rope_cos, Tensor(a!) kv_cache, Tensor(b!) kr_cache, *, ...)
# Inplace args: [9]kv_cache, [10]kr_cache
register_inplaceable_npu_op("npu_mla_prolog_v3_functional", "npu_mla_prolog_v3", mutated_arg=[9, 10])
# npu_add_rms_norm_v2(Tensor(a!) x1, Tensor(b!) x2, Tensor gamma, float epsilon=1e-06)
# Inplace args: [0]x1, [1]x2
register_inplaceable_npu_op("npu_add_rms_norm_v2_functional", "npu_add_rms_norm_v2", mutated_arg=[0, 1])


def get_storage(t: torch.Tensor) -> int:
    return t.untyped_storage()._cdata


def get_node_storage(node: torch.fx.Node) -> Optional[int]:
    if "val" not in node.meta:
        return None
    if not isinstance(node.meta["val"], torch.Tensor):
        return None
    if not torch._C._has_storage(node.meta["val"]):
        return None
    return get_storage(node.meta["val"])


def _mutated_input_reinplace(gm: GraphModule) -> GraphModule:
    """
    Reinplaces in-placeable operations.
    If there are no uses of a view of the mutated arg after the current node,
    it is possible to inplace the op.
    This above algorithm could be justified by observing side effects. While
    we traverse the graph in forwards direction, only latter nodes could view
    side effects of the current node. If the current node is not used later as
    well as no view of this node is used later in the graph, then it is safe to
    inplace as there would be no way to observe the side effects.
    This condition is slightly different for graph inputs where they can only
    be inplaced if the above condition is true and there's a copy_ in the
    epilogue that signals that the caller wants to observe the mutation.

    Unlike JIT Inductor, AOTInductor currently unlifts weights and buffers from
    input args, so instead of checking mutation on placeholder, AOTInductor
    checks mutation on get_attr. This is subject to change in future.
    """

    graph = gm.graph
    copy_args_to_copy_nodes = {}
    # maps argument to the first copy_ node that mutates it.
    copy_nodes = {}
    to_replace_targets = set()
    storage_to_nodes = defaultdict(list)
    node_order: dict[Any, int] = {}
    for i, node in enumerate(reversed(graph.nodes)):
        node_order[node] = len(graph.nodes) - i - 1
        storage_to_nodes[get_node_storage(node)].append(node)
        if node.target == aten.copy_.default and node.args[0].op in (
            "placeholder",
            "get_attr",
        ):
            dst = node.args[0]
            src = node.args[1]
            if src.target == operator.getitem and (
                src.args[0].target in inplaceable_npu_ops
            ):
                src = src.args[0]
            copy_args_to_copy_nodes[(dst, src)] = node
            copy_nodes[dst] = node
            to_replace_targets.add(node.args[1])
    logger.debug(f"[_reinplace_input_mutated_ops] mutated input replace candidates: {to_replace_targets=}, "
                 f"{copy_args_to_copy_nodes=}")

    def any_use_of_views_after_node(node, shared_view_nodes, *, copy_node, mutated_arg):
        node_loc = node_order[node]
        copy_node_loc = node_order[copy_node] if copy_node is not None else None

        def is_meta_only_user(node):
            if _is_view_op(node.target):
                return all(is_meta_only_user(u) for u in node.users)
            return node.target in META_ONLY_OPS

        for view in shared_view_nodes:
            for user in view.users:
                user_loc = node_order[user]
                # Skip all users before node
                if user_loc <= node_loc:
                    continue
                # Ignore uses after the copy_ epilogue node, where the input
                # has already been mutated anyway
                if copy_node_loc is not None and copy_node_loc <= user_loc:
                    continue
                # Reinplacing does not change shape metadata
                if is_meta_only_user(user):
                    continue
                # If our graph looks like:
                # foo(mutated_arg)
                # mutated_arg.copy_(other)
                # then it's safe for us to reinplace foo because mutated_arg
                # will get overwritten anyways.
                if (
                    user.target is torch.ops.aten.copy_.default
                    and mutated_arg is user.args[0]
                ):
                    continue
                return True
        return False

    def can_inplace(node, mutated_arg):
        # ls should be a list of tensors that all shares the same storage.
        def _overlap(ls) -> bool:
            try:
                if compute_overlapping_tensors is not None:
                    return len(compute_overlapping_tensors(ls)) != 0
                else:
                    return True
            except GuardOnDataDependentSymNode:
                # If we fail with data dependent error we assume they all overlap.
                return True

        if isinstance(mutated_arg, (list, tuple)):
            unique_storages = set(get_node_storage(arg) for arg in mutated_arg)
            if len(unique_storages) != len(mutated_arg):
                # At least two Tensors in mutated_arg alias each other, so we can't reinplace it.
                # We can probably do better (that is, reinplace one of them and clone the other)
                # but that requires more work and mutable List[Tensor] are not that common.
                return False
            return all(can_inplace(node, arg) for arg in mutated_arg)

        if get_node_storage(mutated_arg) is None:
            return False

        shared_view_nodes = storage_to_nodes[get_node_storage(mutated_arg)]

        # Only keep tensor that might overlap with mutated_arg.
        shared_view_nodes = [
            v
            for v in shared_view_nodes
            if _overlap([mutated_arg.meta["val"], v.meta["val"]])
        ]

        if mutated_arg.op in ("placeholder", "get_attr"):
            # Get the first copy_ node that mutates the mutated_arg.
            copy_node = copy_nodes.get(mutated_arg, None)
            if copy_node is None:
                # There is no copy_ back to the candidate mutated_arg (which is a graph input).
                # Therefore the semantics of the program are that it does not mutate
                # mutated_arg, so we cannot re-inplace it.
                return False
            if any_use_of_views_after_node(
                node, shared_view_nodes, copy_node=copy_node, mutated_arg=mutated_arg
            ):
                return False

            return True
        elif any(view.op in ("placeholder", "get_attr") for view in shared_view_nodes):
            # This should never happen in auto_functionalize_v2 non-inference mode,
            # since all mutated_arg are bases.

            # If mutated arg is view of any of the inputs of the graph,
            # do not allow for inplacing.
            # This would require more sophisticated algorithm to handle
            return False
        else:
            return not any_use_of_views_after_node(
                node, shared_view_nodes, copy_node=None, mutated_arg=mutated_arg
            )
    
    def log_inplace_results(
        node_name,
        old_tensors_to_clone,
        tensors_to_clone,
        missed_args,
        missed_nodes,
        trigger,
    ):
        # Total size of possibly_missed_reinplacing_opportunities for tensors with static shapes.
        missed_bytes = 0

        def node_bytes(node):
            t = node.meta.get("val", None)
            if (
                t is not None
                and isinstance(t.element_size(), int)
                and isinstance(t.numel(), int)
            ):
                return t.element_size() * t.numel()
            else:
                return 0

        for node in missed_nodes:
            if isinstance(node, (list, tuple)):
                for n in node:
                    missed_bytes += node_bytes(n)
            else:
                missed_bytes += node_bytes(node)

        logger.info(
            "For node %s, attempted to reinplace %s. We were unable to reinplace %s; "
            "%s (if non-empty) are possible missed reinplacing opportunities that may be bad for "
            "memory usage and performance. Total size of missed opportunities with static shapes is"
            " : %s bytes.",
            node_name,
            old_tensors_to_clone,
            tensors_to_clone,
            missed_args,
            missed_bytes,
        )

        ReinplaceCounters.add_missed_opportunities(trigger, len(missed_args))
        ReinplaceCounters.add_missed_bytes(trigger, missed_bytes)

    replace_dict: dict[torch.fx.Node, torch.fx.Node] = {}

    def reinplace_and_refine_tensors_to_clone(
        old_tensors_to_clone, kwargs, node_name, trigger
    ):
        tensors_to_clone: list[str] = []
        storage_of_reinplaced_args = set()

        # Those used to count possibly_missed_reinplacing_opportunities
        missed_nodes = []
        missed_args = []

        def tensor_with_same_storage_already_reinplaced(arg):
            if isinstance(arg, (list, tuple)):
                return any(
                    get_node_storage(a) in storage_of_reinplaced_args for a in arg
                )
            return get_node_storage(mutated_arg) in storage_of_reinplaced_args

        for arg in old_tensors_to_clone:
            if arg not in kwargs:
                raise KeyError(f"Missing required key {arg} in kwargs")

            mutated_arg = kwargs[arg]

            # Let's say we have:
            # - op(x, y) that mutates both x and y
            # - new_x, new_y = functional_op(x, y) is the functional variant
            # If we are presented with functional_op(x, x), we must not reinplace
            # this into op(x, x), because then it would be writing to the same Tensor.
            # Instead, it's OK to reinplace one of them and to clone the other:
            # >>> y = x.clone()
            # >>> op(x, y)
            # This also applies if we have views: functional_op(x, x[0])
            # should not reinplace into op(x, x[0]).
            should_attempt_reinplace = not tensor_with_same_storage_already_reinplaced(
                mutated_arg
            )
            if should_attempt_reinplace and can_inplace(node, mutated_arg) and \
                check_multi_stream_for_auto_functionalize(node, mutated_arg):
                # In general, we probably do not need those optimizations.
                copy_node = copy_args_to_copy_nodes.get((mutated_arg, node))
                if copy_node is not None:
                    replace_dict[copy_node] = copy_node.args[0]
                if trigger != ReInplaceTrigger.AUTO_FUNC_V2:
                    for user in node.users:
                        # For auto_functionalize_v2, arg is the index of the base, where base at index i corresponds to
                        # output atindex size(out)+i.
                        # This used to compare string with integers before for auto_functionalize_v2. Not sure
                        # if it was needed for inplaceable_triton_ops?
                        if user.target is operator.getitem and user.args[1] == arg:
                            replace_dict[user] = mutated_arg

                if isinstance(mutated_arg, (list, tuple)):
                    for a in mutated_arg:
                        storage_of_reinplaced_args.add(get_node_storage(a))
                else:
                    storage_of_reinplaced_args.add(get_node_storage(mutated_arg))
            else:
                if should_attempt_reinplace:
                    missed_args.append(arg)
                    missed_nodes.append(mutated_arg)

                tensors_to_clone.append(arg)

        log_inplace_results(
            node_name,
            old_tensors_to_clone,
            tensors_to_clone,
            missed_args,
            missed_nodes,
            trigger,
        )
        return tensors_to_clone

    for node in graph.nodes:
        inplaceable_op = inplaceable_npu_ops.get(node.target, None)
        if inplaceable_op is not None:
            # Here we properly remove copy epilogues for
            # ops that mutate multiple inputs.
            mutated_args = [node.args[arg_index] for arg_index in inplaceable_op.mutated_arg]
            if not all((arg, node) in copy_args_to_copy_nodes for arg in mutated_args):
                logger.debug(f"reinplace failed, all mutated args(get_item) must have copy epilogues: {node.target}")
                continue
            if can_inplace(node, mutated_args) and inplaceable_op.extra_check(node):
                for arg in mutated_args:
                    copy_node = copy_args_to_copy_nodes[(arg, node)]
                    replace_dict[copy_node] = copy_node.args[0]
                    if copy_node.args[1].target == operator.getitem:
                        replace_dict[copy_node.args[1]] = copy_node.args[0]
                node.target = inplaceable_op.inplace_op
            else:
                logger.debug(f"can_inplace return False, will skip reinplacing for node: {node.target}")
        elif node in to_replace_targets:
            mutated_arg = node.args[0]
            inplace_op = _maybe_get_inplace_op(node.target)
            if inplace_op is None:
                logger.debug("cannot find an inplace op for node %s", node.target)
                continue
            if can_inplace(node, mutated_arg) and check_multi_stream_for_single_reinplace(node):
                copy_node = copy_args_to_copy_nodes.get((mutated_arg, node))
                if copy_node is not None:
                    replace_dict[copy_node] = copy_node.args[0]
                node.target = inplace_op
            else:
                logger.debug(f"can_inplace return False, will skip reinplacing for node: {node.target}")
        elif hasattr(torch.ops.higher_order, "auto_functionalized_v2"
                     ) and node.target is torch.ops.higher_order.auto_functionalized_v2:
            _mutable_op = node.args[0]
            kwargs = node.kwargs

            all_bases = kwargs["_all_bases"]
            bases_to_clone = range(len(all_bases))
            base_tensors_dct = dict(enumerate(all_bases))
            new_bases_to_clone: list[int] = reinplace_and_refine_tensors_to_clone(
                bases_to_clone,
                base_tensors_dct,
                node.target,
                ReInplaceTrigger.AUTO_FUNC_V2,
            )
            # Stash the metadata. There is a pass later on where we decompose
            # auto_functionalized into clones + a mutable op; this metadata
            # tells the decomp to only clone the following inputs
            node.meta["only_clone_these_tensors"] = new_bases_to_clone
        elif hasattr(torch.ops.higher_order, "auto_functionalized"
                     ) and node.target is torch.ops.higher_order.auto_functionalized:
            _mutable_op = node.args[0]
            from torch._higher_order_ops.auto_functionalize import get_mutable_args

            tensors_to_clone, _ = get_mutable_args(_mutable_op)
            # Don't try to reinplace Tensor | None args that are None.
            tensors_to_clone = [
                t for t in tensors_to_clone if node.kwargs[t] is not None
            ]
            tensors_to_clone = reinplace_and_refine_tensors_to_clone(
                tensors_to_clone,
                node.kwargs,
                _mutable_op._name,
                ReInplaceTrigger.AUTO_FUNC_V1,
            )

            # Stash the metadata. There is a pass later on where we decompose
            # auto_functionalized into clones + a mutable op; this metadata
            # tells the decomp to only clone the following inputs
            node.meta["only_clone_these_tensors"] = tensors_to_clone
    for node, replacement in replace_dict.items():
        while replacement in replace_dict:
            replacement = replace_dict[replacement]
        replace_dict[node] = replacement

        node.replace_all_uses_with(replacement)
        graph.erase_node(node)


@debug_compare_fx_graphs(pass_name="reinplace_inplaceable_ops_pass")
def _reinplace_inplaceable_ops_pass(gm: GraphModule, multi_stream_enabled: bool, *sample_args):
    """
    Given a fx.GraphModule, modifies it to perform "reinplacing". Just call torch.fx.passes.reinplace.
    Note: this pass can not deal with mutated inputs.
    """
    original_gm = gm

    # Set stream labels for all nodes before pattern pass
    from torchair._utils.graph_utils import add_stream_label_to_node_meta
    add_stream_label_to_node_meta(gm)

    try:
        logger.debug("[_reinplace_inplaceable_ops_pass]processing reinplace_inplaceable_ops_pass for graph: %s", id(gm))
        if _HAS_INTERNAL_REINPLACE_TOOL:
            gm = reinplace_with_multi_stream_check(gm, *sample_args)
        else:
            logger.warning_once(f"Skipped fx_pass _reinplace_inplaceable_ops_pass for unsupported fx graph {id(gm)}."
                                f"Reinplace_with_multi_stream_check is not supported.")
            return original_gm
        logger.debug("[_reinplace_inplaceable_ops_pass]End to process reinplace pass for graph: %s", id(gm))
    except NotImplementedError:
        raise
    except Exception as exception:
        if torch.__version__ < '2.5.0':
            raise RuntimeError("There is a bug in torch.fx.passes.reinplace module when torch < 2.5.0. Two possible"
                               " solutions: 1. upgrade torch version(>=2.5.0); 2. disable pass config by setting: "
                               "config.debug.aclgraph.disable_reinplace_inplaceable_ops_pass=True") from exception
        else:
            logger.warning_once(f"Skipped fx_pass _reinplace_inplaceable_ops_pass for unsupported fx graph {id(gm)}.")
            return original_gm
    return gm


@debug_compare_fx_graphs(pass_name="reinplace_input_mutated_ops")
def _reinplace_input_mutated_ops(gm: GraphModule):
    """
    Given a fx.GraphModule, modifies it to perform "reinplacing", mutating the nodes of the graph.
        We try to handle the mutated input reinplace by reusing inductor fx pass for reinplacing input mutated ops,
        which is able to replace different op names(usually, in-place op and out-place op differ only
        slightly in their names. Specifically, the in-place op names are appended with a "_" compared to their
        out-place version) and not-first mutated args.
    """
    logger.debug("[_reinplace_input_mutated_ops]processing reinplace_input_mutated_ops_pass for graph: %s", id(gm))

    # Set stream labels for all nodes before pattern pass
    from torchair._utils.graph_utils import add_stream_label_to_node_meta
    add_stream_label_to_node_meta(gm)

    _mutated_input_reinplace(gm)
    logger.debug("End to process reinplace input mutated ops fx pass for graph: %s", id(gm))
    return gm


_GLOBAL_SCOPE_TAG_TO_EVENT = {}
_GLOBAL_EVENT_LOCK = threading.Lock()


def _create_event_by_name(name: str):
    global _GLOBAL_SCOPE_TAG_TO_EVENT
    with _GLOBAL_EVENT_LOCK:
        if name not in _GLOBAL_SCOPE_TAG_TO_EVENT.keys():
            new_event = torch.npu.Event()
            _GLOBAL_SCOPE_TAG_TO_EVENT[name] = new_event
            logger.debug(f"[Multi-stream] Created new event {new_event} with key '{name}'.")


@debug_compare_fx_graphs(pass_name="apply_event_closure_with_multi_stream")
def apply_event_closure_with_multi_stream(graph_module: fx.GraphModule, graph_name: str, tagged_event_names: List[str],
                                          user_stream_label: Set[str]):
    stream_scope_enter_nodes = []
    stream_scope_exit_nodes = []
    stream_scope_enter_nodes_dict = {}
    stream_scope_exit_nodes_list = []
    scope_enter_nodes_stack: List[fx.Node] = []
    for node in graph_module.graph.nodes:
        if str(node.target) == "air.scope_enter.default":
            node.kwargs = {**node.kwargs, 'need_execute': True}
            if len(node.args) > 0 and '_user_stream_label' in node.args[0]:
                stream_scope_enter_nodes.append(node)
                # When 'args[0]' of air.scope_enter.default includes the string '_user_stream_label',
                # there must be an 'args[1]' to store value associated with that key.
                # We store that value for later stream switch.
                # Use a set for storage to eliminate duplicate values.
                user_stream_label.add(node.args[1][0])
                stream_scope_enter_nodes_dict[node.name] = node.args[1][0]
            scope_enter_nodes_stack.append(node)
        elif str(node.target) == "air.scope_exit.default":
            node.kwargs = {**node.kwargs, 'need_execute': True}
            if (len(scope_enter_nodes_stack) > 0 and len(scope_enter_nodes_stack[-1].args) > 0 and
                    '_user_stream_label' in scope_enter_nodes_stack[-1].args[0]):
                stream_scope_exit_nodes.append(node)
                stream_scope_exit_nodes_list.append(node.name)
            scope_enter_nodes_stack.pop()
    if len(stream_scope_enter_nodes) == 0:
        logger.debug("No scope_enter node found in graph[%s], no need to insert event.", id(graph_module))
        return False, stream_scope_enter_nodes_dict, stream_scope_exit_nodes_list

    # These imports are needed for torch.ops.air.tagged_event_record/wait.default to work.
    import torchair
    from torchair.ops._tagged_event import _npu_create_tagged_event
    first_node = next(iter(graph_module.graph.nodes))
    enter_tag = graph_name + '_' + first_node.name
    _create_event_by_name(enter_tag)
    tagged_event_names.append(enter_tag)
    # Insert event record before graph input, insert event wait after scope_enter node
    with graph_module.graph.inserting_before(first_node):
        graph_module.graph.call_function(torch.ops.air.tagged_event_record.default, args=(enter_tag, True))
    for node in stream_scope_enter_nodes:
        with graph_module.graph.inserting_after(node):
            graph_module.graph.call_function(torch.ops.air.tagged_event_wait.default, args=(enter_tag, True))

    output_node = list(graph_module.graph.nodes)[-1]
    if output_node is None or output_node.op != "output":
        raise RuntimeError(f"Graph must have output node as last node, but got {output_node}")
    for node in stream_scope_exit_nodes:
        # insert event record after scope_exit node, insert event wait before graph output
        exit_tag = graph_name + '_' + node.name
        _create_event_by_name(exit_tag)
        tagged_event_names.append(exit_tag)
        with graph_module.graph.inserting_before(node):
            graph_module.graph.call_function(torch.ops.air.tagged_event_record.default, args=(exit_tag, True))
        with graph_module.graph.inserting_before(output_node):
            graph_module.graph.call_function(torch.ops.air.tagged_event_wait.default, args=(exit_tag, True))

    graph_module.graph.lint()
    logger.debug("End to insert event in graph[%s].", id(graph_module))
    logger.debug("Tagged event names are: [%s]", tagged_event_names)
    logger.debug("user_stream_label names are: [%s]", user_stream_label)
    return len(stream_scope_enter_nodes) > 0, stream_scope_enter_nodes_dict, stream_scope_exit_nodes_list


@debug_compare_fx_graphs(pass_name="apply_event_record")
def apply_event_record(graph_module: fx.GraphModule):
    wait_record_dic = {}
    for node in graph_module.graph.nodes:
        if str(node.target) == "air.wait.default":
            new_args = _insert_record_nodes(graph_module, node, wait_record_dic)
            node.args = (new_args,)
    graph_module.graph.lint()
    logger.debug("End insert record node in graph:[%s]", id(graph_module))


def _insert_record_nodes(graph_module, node, wait_record_dic):
    new_args = []
    for wait_node in node.args[0]:
        if str(wait_node.target) == "air.record.default":
            new_args.append(wait_node)
        elif wait_node in wait_record_dic:
            new_args.append(wait_record_dic[wait_node])
        else:
            with graph_module.graph.inserting_after(wait_node):
                node = graph_module.graph.call_function(torch.ops.air.record.default, args=())
                new_args.append(node)
                wait_record_dic[wait_node] = node
    return new_args


@debug_compare_fx_graphs(pass_name="replace_core_limit_nodes")
def replace_core_limit_nodes(gm: torch.fx.GraphModule, config: CompilerConfig):
    # use stack to handle nested scope declarations
    scope_enter_stack = []
    # record original state of current stream, revert when exit core limit scope
    core_limit_stack = []
    enable_core_limit = False

    for node in gm.graph.nodes:
        if str(node.target) == "air.scope_enter.default":
            _core_limit_handle_scope_enter(node, gm, core_limit_stack, scope_enter_stack)
        elif str(node.target) == "air.scope_exit.default":
            _core_limit_handle_scope_exit(node, gm, core_limit_stack, scope_enter_stack)
        if not enable_core_limit and core_limit_stack:
            enable_core_limit = True
    enable_static_shape_kernel = config.experimental_config.aclgraph._aclnn_static_shape_kernel
    if enable_core_limit and enable_static_shape_kernel:
        config.experimental_config.aclgraph._aclnn_static_shape_kernel = False
        warnings.warn('When both static shape kernel and core limit are enabled, '
                      'only core limit will take effect, static shape kernel will be disabled.')


def _core_limit_handle_scope_enter(node: torch.fx.Node, gm: torch.fx.GraphModule, core_limit_stack: List, scope_enter_stack: List):
    core_limit_label = ["_op_aicore_num", "_op_vectorcore_num"]
    stream_switch_label = ["_user_stream_label", "_user_stream_priority"]
    if node.args[0] == core_limit_label:
        # get current user configuration for core limit
        aicore_num, vectorcore_num = node.args[1]
        with gm.graph.inserting_before(node):
            stream_node = gm.graph.call_function(torch.npu.current_stream)
            core_get_node = gm.graph.call_function(torch.npu.get_stream_limit, args=(stream_node,))
            aicore_num_node = gm.graph.call_function(operator.getitem, args=(core_get_node, 'cube_core_num'))
            vectorcore_num_node = gm.graph.call_function(operator.getitem, args=(core_get_node, 'vector_core_num'))
            core_set_node = gm.graph.call_function(torch.npu.set_stream_limit, args=((stream_node, int(aicore_num), 
                                                                                    int(vectorcore_num))))
        # core limit scope enter node can be replaced by set stream limit node
        node.replace_all_uses_with(core_set_node)
        gm.graph.erase_node(node)
        # record current stream, original core states for rolling back
        core_limit_stack.append([stream_node, aicore_num_node, vectorcore_num_node, aicore_num, vectorcore_num])
        scope_enter_stack.append("core_limit")
    elif node.args[0] == stream_switch_label:
        # do nothing if current stream switch is not within a core limit scope
        if not core_limit_stack:
            scope_enter_stack.append("other")
            return
        # use core configuration from last core limit scope
        _, _, _, last_aicore_num, last_vectorcore_num = core_limit_stack[-1]
        # stream switch scope enter node need to be retained
        with gm.graph.inserting_after(node):
            stream_node = gm.graph.call_function(torch.npu.current_stream)
        with gm.graph.inserting_after(stream_node):
            core_get_node = gm.graph.call_function(torch.npu.get_stream_limit, args=(stream_node,))
        with gm.graph.inserting_after(core_get_node):
            gm.graph.call_function(torch.npu.set_stream_limit, args=((stream_node, int(last_aicore_num), int(last_vectorcore_num))))
            vectorcore_num_node = gm.graph.call_function(operator.getitem, args=(core_get_node, 'vector_core_num'))
            aicore_num_node = gm.graph.call_function(operator.getitem, args=(core_get_node, 'cube_core_num'))
        core_limit_stack.append([stream_node, aicore_num_node, vectorcore_num_node, last_aicore_num, last_vectorcore_num])
        scope_enter_stack.append("stream_switch")
    else:
        # still push current scope enter into stack to match forward scope exits
        scope_enter_stack.append("other")


def _core_limit_handle_scope_exit(node: torch.fx.Node, gm: torch.fx.GraphModule, core_limit_stack: List, scope_enter_stack: List):
    last_scope_enter_op = scope_enter_stack.pop()
    if last_scope_enter_op == "other":
        return
    # retrieve current stream, original core states when exit scope
    cur_stream, original_aicore_num, original_vectorcore_num, _, _ = core_limit_stack.pop()
    with gm.graph.inserting_after(node):
        core_set_node = gm.graph.call_function(torch.npu.set_stream_limit, args=(cur_stream, original_aicore_num, original_vectorcore_num))
    if last_scope_enter_op == "core_limit":
        node.replace_all_uses_with(core_set_node)
        gm.graph.erase_node(node)


def reinplace_with_multi_stream_check(gm, *sample_args):
    """
    Stream-aware reinplace pass.

    This is identical to the original reinplace implementation, except that
    inplace transformations are conservatively disallowed when aliasing uses
    occur across different streams.
    
    Given an fx.GraphModule, modifies it to perform "reinplacing",
    mutating the nodes of the graph.
    We look for out-of-place op call sites like `b = a.add(...)`,
    and convert them to be inplace (`b = a.add_(...)`),
    as long as the input to the current operator ("a") isn't re-used
    anywhere later in the graph.

    This pass currently expects to operate on a **functional, ATen** graph.
    This can be obtained by running `make_fx(functionalize(f))`.

    Sample inputs are needed to determine aliasing relationships of the inputs.
    In general, we can't reinplace node `b = a.add(...)` if "a" aliases any of the
    inputs to the program.

    Given a node "b = foo(a, args...) the algorithm for re-inplacing is as follows:

    (1) Perform some initial checks on the metadata of "a" and "args..."
        that can disqualify them from being reinplaced.

      (1a) Check that the self argument we're attempting to reinplace
           has acceptable dtype/size metadata to reinplace with.

           For example, if we have:
             a = torch.ones(1)
             b = torch.ones(10)
             out = torch.add(a, b)
           We can't turn that into
             a.add_(b)
           Because that would require resizing "a".

           Similarly, we can't convert torch.ge(a, b) into a.ge_(b),
           because that would require changing a's dtype (from e.g. float32 to bool).
           Note that in this specific example, we could technically do better..

           If we see the pattern:
             a_1 = a.ge(b)
             a_2 = aten._to_copy(a_1, a.dtype)
           Then we this should be valid to completely re-inplace
           (this is exactly what functionalization will emit when it sees a.ge_(b)).

           This optimization is only really important for user programs
           that directly use inplace comparison ops though.

           We also cannot re-inplace on tensors that have overlapping memory,
           e.g. torch.ones(1).expand(4, 4).add_(1)

      (1b) Check if "a" is an alias of any of the program inputs.

          If it is, skip and move to the next node.
          Inplace'ing an op that would cause it to mutate a program is not sound,
          because that would be a side effect visible to the user.

          NOTE: there's a future optimization that we should make:
          if "a" is a (alias of a)  program input, but later in the program
          there is a node that looks like "a.copy_(...)",
          Then re-inplacing is ok to do - we are temporarily re-using a's buffer,
          which will later be overwritten by the copy_() call.

          This will be an important optimization to have for programs that mutate
          their inputs. It currently isn't implemented though.

      (1c) Check if "a" and "args..." alias

          For example, re-inplacing to create code like the below
          isn't guaranteed to be sound:

            aten.mul_(a, a)

    (2) Check that "a" and all of its outstanding aliases are not used anywhere
        later in the graph. If this is the case, then it's safe to re-inplace
        to "b = foo_(a)".

        There are a few caveats to this, explained in more detail below:
        (a) If "a" is used later as an argument to a view op, that is okay.
            It's only a problem if "a" (or that view) is later passed
            into a normal operator, or if it is returned as the program output.
        (b) If "a" is a repeat argument in `foo()`, then don't reinplace.
            Most ATen kernels don't make any guarantees that this is sound,
            e.g. if you do aten.mul_(a, a).
            So we'll just ban re-inplacing in this case.
            It's only a problem if "a" (or that view) is later passed
        (c) If "a" is used as an input into a view "inverse" / "scatter"
            operator, it is potentially fine to re-inplace
            (and remove that scatter operator from the graph).
            See below for a more detailed example.

        NOTE: there is an optimization in this step that is crucial
        to fully recovering performance from functionalization.

        Given this program:
        def f(x):
            a = torch.ops.aten.add(x, x)
            b = torch.ops.aten.diagonal(a)
            torch.ops.aten.fill_(b, 0)
            return d

        Functionalization will emit the following:
        def f(x):
            a = torch.ops.aten.add(x, x)
            b = torch.ops.aten.diagonal(a, 0, 1)
            b_updated = torch.ops.aten.fill(b, 0)
            a_updated = torch.ops.aten.diagonal_scatter(a, b_updated, 0, 1)
            return a_updated

        Ordinarily, we would not be able to reinplace the fill,
        because "b" aliases with "a" which is used by the diagonal_scatter call.

        "re-inplacing" is on the hook for figuring out that it is ok to
        completely, the expensive diagonal_scatter call, if we re-inplace the add().

        So, for every `alias in alias_set(a)`, instead of checking
        that "alias" is not used anywhere later in the graph,
        we check that
            EITHER:
          (a) alias is not used anywhere later in the graph
            OR:
          (b) alias is used exactly once later on in the graph,
              in the following op:

                out = foo_scatter(alias, x, args...)

              where the following must hold:
                (i) "foo_scatter" is the "inverse" operator for foo.
                    This only applies to "foo" ops that are view operators,
                    which view into a subset of the original tensor's memory.
                    In practice, there are ~4 operators where this applies:
                      diagonal -> diagonal_scatter
                      slice -> slice_scatter
                      select -> select_scatter
                      as_strided -> as_strided_scatter
                (ii) "args..." are the same between the foo() and foo_scatter() calls.

    (3) Perform the actual re-inplacing on foo!

      (3b) is the common case, but special care is needed for {view}_scatter (3a)

      (3a) {view}_scatter ops.

        Consider this program:
          a = torch.zeros(2, 2)
          b = torch.ones(2)
          a[0] = b

        Post functionalization, that will look like:
          a = torch.zeros(2)
          b = torch.ones(1)
          a_updated = torch.select_scatter(a, b, 0, 0)

        In this case though, there is no "functional" op to re-inplace!
        Instead, we'd like to directly remove toe select_scatter call.
        We already know from (3) that this is valid,
        because "a" has no later usages in the graph.

        We perform the re-inplacing on the {view}_scatter op like so
        Before:
          a_updated = torch.select_scatter(a, b, args...)
        After:
          a_slice = a.select(a, args...)
          a_slice.copy_(b)

      (3b) Otherwise, replace the functional op with its inplace variant.
        Before:
          b = foo(a, args...)
        After:
          a.foo_(args...)

    (4) Finally, after converting either:
          Before:
            b = foo(a)
          After:
            foo_(a)
        or
          Before:
            b = {slice}_scatter(a, mutated_slice, args...)
          After:
            slice = {slice}(a, args...)
            slice.copy_(mutated_slice)

        We now need to find all later nodes that use "b" as an argument
        and update them to take in "a" instead.

        Note that for the majority of inplace ops, this isn't actually necessary
        (because most inplace ops return "self" as their output).
        This isn't generally true for all mutable ops though, which is why
        we need to actually replace all of the arguments.

        We also need to update our metadata of Dict[StorageWeakRef, Set[Node]],
        That maps a given tensor storage to the set of all nodes that take in that storage
        as an input.
        Specifically, re-inplacing `b = foo(a)` causes "a" and "b"'s sets to get fused
        together.

    (5) Any "view_inverse/scatter" nodes that were identified as "it's ok to ignore them"
        during step (3) get manually deleted from the graph.
        Their outputs are no longer used, so technically standard DCE would be able
        to do this, but we can no longer run FX's DCE pass now that we have mutable
        ops in the graph.
    """
    _FunctionalizationMetadataProp(gm).propagate(*sample_args)

    """
    Useful debug printing
    def _print(x):
    if isinstance(x, FakeTensor):
    print(f'fake_result: {StorageWeakRef(x._typed_storage()).cdata}')

    for n in gm.graph.nodes:
    print(n.format_node())
    if hasattr(n, 'meta'):
    print(f'node_idx: {n.meta["node_idx"]}')
    if 'fake_result' in n.meta:
    tree_map(_print, n.meta['fake_result'])
    if 'view_of' in n.meta:
    print(f'view_of: {str(n.meta["view_of"])}')
    print()
    """

    # We need to know which nodes correspond to inputs (or their aliases)
    # so we know not to re-inplace them.
    # NOTE: later, we'll need to add an optimization for fully recovering performance
    # on programs that mutate inputs.
    input_storages = {
        StorageWeakRef(node.meta["fake_result"]._typed_storage())
        for node in gm.graph.nodes
        if (
            node.op == "placeholder"
            and isinstance(node.meta["fake_result"], torch.Tensor)
        )
    }
 
    # We also need to know for a given node, what are all of its aliasing nodes.
    storage_to_nodes: dict[StorageWeakRef, set[torch.fx.Node]] = defaultdict(set)
    for n in gm.graph.nodes:
        if "fake_result" in n.meta:
            # Tree-mapping because some ops can return lists of tensors.
            def _add_to_map(x):
                if isinstance(x, FakeTensor):
                    storage_to_nodes[StorageWeakRef(x._typed_storage())].add(n)

            pytree.tree_map_(_add_to_map, n.meta["fake_result"])
    
    # inplace-ify functional ops, subject to the constraints written below.
    all_later_view_inverse_nodes_to_delete = set()
    
    for node in gm.graph.nodes:
        if node.op != "call_function":
            continue
        
        # Identify operator type and build mutated arguments list.
        # This unified identification step supports:
        # - Single inplace ops (original logic)
        # - Custom multi-inplace ops (configured in inplaceable_npu_ops)
        # Note: Auto-functionalized ops are handled by decompose_auto_functionalized in fx2acl_converter.py
        mutated_args = []
        input_output_map = {}
        check_stream = False
        is_multi_inplace = False
        npu_op_config = None
        
        # (1) Custom multi-inplace operator
        # For custom multi-inplace ops, output structure of it's functinal ops is (*out, *mutated_args_new)
        # where outputs for mutated args are in the last n_inplace positions.
        if node.target in inplaceable_npu_ops:
            is_multi_inplace = True
            npu_op_config = inplaceable_npu_ops[node.target]
            mutated_arg_indices = npu_op_config.mutated_arg
            
            # Validate argument indices
            if not all(0 <= idx < len(node.args) for idx in mutated_arg_indices):
                continue
            mutated_args = [(idx, node.args[idx]) for idx in mutated_arg_indices]

            node_flattened = pytree.tree_leaves(node.meta["fake_result"])
            total_outputs = len(node_flattened)
            n_inplace = len(mutated_arg_indices)
            output_indices = list(range(total_outputs - n_inplace, total_outputs))
            input_output_map = dict(zip(mutated_arg_indices, output_indices))
            
            check_stream = npu_op_config.extra_check(node)
        
        # (2) Single inplace operator (original logic)
        elif isinstance(node.target, torch._ops.OpOverload):
            if len(node.target._schema.arguments) < 1:
                continue
            if type(node.target._schema.arguments[0].type) != torch.TensorType:
                continue
            
            self_arg = node.args[0]
            mutated_args = [(0, self_arg)]
            input_output_map = {0: 0}  # For single inplace, input and output are at same position
            check_stream = check_multi_stream_for_single_reinplace(node)
        
        logger.debug("Node[%s] check multi-stream is %s", node.name, check_stream)
        # Skip if no valid mutated arguments or no stream check function
        if not mutated_args or not check_stream:
            continue
        
        skip_node = False
        later_view_inverse_usages_list = []
        
        for arg_index, self_arg in mutated_args:
            if not is_multi_inplace:
                # ---- Step 1a: metadata checks ----	 
                # Step 1a: Check that the self argument we're attempting to reinplace 
                # has the same size/stride as the output. 
                # For example, we shouldn't try to reinplace torch.add(scalar_tensor, larger_tensor) 
                # As it would require resizing scalar_tensor. 
                # (We could potentially swizzle this into larger_tensor.add_(scalar_tensor), 
                # this is probably an optimization to revisit later).
                self_flattened = pytree.tree_leaves(self_arg.meta["fake_result"])
                node_flattened = pytree.tree_leaves(node.meta["fake_result"])
                self_has_wrong_metadata = False
                
                if len(self_flattened) == len(node_flattened):
                    for self_meta, node_meta in zip(self_flattened, node_flattened):
                        if self_meta.numel() != node_meta.numel():
                            self_has_wrong_metadata = True
                        if self_meta.dtype != node_meta.dtype:
                            self_has_wrong_metadata = True
                        # We also cannot re-inplace on tensors that have internal memory overlap. 
                        # e.g. torch.ones(1).expand(4, 4).add_(1)
                        if torch._debug_has_internal_overlap(self_meta) == 1:
                            self_has_wrong_metadata = True
                # Here, we (optimistically) assume that a.resize(b) is valid to re-inplace,	 
                # Since users should never really be calling the functional "torch.ops.aten.resize" 
                # op directly in their programs.
                if self_has_wrong_metadata and node.target != torch.ops.aten.resize.default:
                    skip_node = True
                    logger.debug("Node[%s] has self_has_wrong_metadata, skip reinplace", node.name)
                    break

                # ---- Step 1c: repeated self argument ----
                if len([x for x in node.args if x is self_arg]) > 1:
                    # Step 1c:	 
                    # Calling stuff like aten.mul_(a, a) isn't guaranteed to be sound,	 
                    # so we prevent re-inplacing in this case.
                    skip_node = True
                    logger.debug("Node[%s] has repeated self argument, skip reinplace", node.name)
                    break
            
            # ---- Step 1b: do not mutate program inputs ----	 
            # Step 1b: ensure that the op we're trying to re-inplace isn't a program input
            self_arg_storage = StorageWeakRef(
                self_arg.meta["fake_result"]._typed_storage()
            )
            if self_arg_storage in input_storages:
                skip_node = True
                logger.debug("Node[%s] arg_index[%s] mutate program inputs, skip reinplace", node.name, arg_index)
                break
            self_aliases = storage_to_nodes[self_arg_storage]
            
            # For multi-inplace ops, skip Step 2 usage checking.
            # Multi-inplace ops use functional versions where inputs are inherently used
            # (modified in-place and returned as outputs), so we don't need to check
            # if inputs are referenced elsewhere. This differs from single-input inplace ops
            # where the script uses non-inplace versions and we need to verify the input
            # isn't used later before converting to inplace.
            if not is_multi_inplace:
                # ---- Step 2: find later aliasing usages (stream-aware) ----
                # First, we find all later usages of any of the aliases of self_arg.
                later_node_usages = _get_all_later_node_usages(
                    self_aliases, node.meta["node_idx"]
                )
                
                # Get view inverse node usages (scatter ops that can be safely removed)
                later_view_inverse_node_usages = _get_view_inverse_node_usages(
                    later_node_usages, self_aliases
                )

                can_reinplace = (
                    len(later_node_usages - later_view_inverse_node_usages) == 0
                )

                logger.debug("Node[%s] arg_index[%s] check reinplace is %s", node.name, arg_index, can_reinplace)
                if not can_reinplace:
                    skip_node = True
                    break
                later_view_inverse_usages_list.append(later_view_inverse_node_usages)
            else:
                # For multi-inplace ops, we can always reinplace (usage check skipped)
                later_view_inverse_usages_list.append(set())
        
        # Skip node if Step 1 validation failed or any argument doesn't satisfy conditions
        if skip_node:
            continue
        
        # ---- Step 3a: handle view_scatter ----
        # Step 3a: Special handling for when we see *_scatter operators.
        # When we see an operator like `b = torch.slice_scatter(a, ...)`,
        # instead of trying to "inplace" it into a.slice_scatter_(..._),
        # we would prefer to remove it from the graph entirely,
        # and instead copy_() the slice directly into the larger tensor.
        # See the description of the algorithm for a full example.
        if (
            node.target in _VIEW_INVERSE_MAP
            and node not in all_later_view_inverse_nodes_to_delete
        ):
            view_op = _VIEW_INVERSE_MAP[node.target]
            # Before:
            #   base_updated = torch.ops.aten.slice_scatter.default(base, mutated_slice, args...)
            # After:
            #   slice = torch.ops.aten.slice.default(base, args...)
            #   slice.copy_(mutated_slice)
            with gm.graph.inserting_before(node):
                mutated_slice_node = node.args[1]
                remaining_slice_args = node.args[2:]
                slice_node = gm.graph.create_node(
                    "call_function",
                    view_op,
                    (mutated_args[0][1],) + tuple(remaining_slice_args),
                    node.kwargs,
                )
                gm.graph.create_node(
                    "call_function",
                    torch.ops.aten.copy_.default,
                    (
                        slice_node, 
                        mutated_slice_node,
                    ),
                    {},
                )
            # Add the slice_scatter node to our "nodes to delete" list.
            all_later_view_inverse_nodes_to_delete.add(node)

        else:
            if is_multi_inplace and npu_op_config:
                node.target = npu_op_config.inplace_op
            else:
                # Step 3b: Check to see if this operator has an inplace variant.
                maybe_inplace_op = _maybe_get_inplace_op(node.target)
                if maybe_inplace_op is None:
                    continue
                # And if so, replace it with its inplace variant.
                node.target = maybe_inplace_op
        # ---- Step 4: update alias maps ----
        # At this point, 'storage_to_nodes' will be stale.
        # Now that we're inplacing `b = foo(a)`, we need to effectively
        # union together the dict values for b and a's storage.
        # Hmm... morally I think we also want to keep the `fake_result` metadata
        # up to date here, but I'm not sure how easy it is to do.
        # Maybe it's fine to wait until the end of the pass to update it.
        node_flattened = pytree.tree_leaves(node.meta["fake_result"])
        logger.debug("Node[%s] can reinplace, start to update alias maps", node.name)
        for idx, (arg_index, self_arg) in enumerate(mutated_args):
            # Step 4.1: Update storage maps
            # After reinplacing, the storage of self_arg and the output should be merged.
            self_arg_storage = StorageWeakRef(
                self_arg.meta["fake_result"]._typed_storage()
            )
            
            # Get corresponding output storage using input_output_map
            if arg_index in input_output_map and input_output_map[arg_index] < len(node_flattened):
                out_idx = input_output_map[arg_index]
                curr_node_storage = StorageWeakRef(
                    node_flattened[out_idx]._typed_storage()
                )
            else:
                curr_node_storage = StorageWeakRef(
                    node_flattened[0]._typed_storage()
                )

            storage_to_nodes[self_arg_storage].update(
                storage_to_nodes[curr_node_storage]
            )
            storage_to_nodes[curr_node_storage].update(
                storage_to_nodes[self_arg_storage]
            )

            if idx >= len(later_view_inverse_usages_list):
                continue
            later_view_inverse_node_usages = later_view_inverse_usages_list[idx]
            # Need to remember the view_scatter view nodes we found so we can remove them alter.
            all_later_view_inverse_nodes_to_delete.update(
                later_view_inverse_node_usages
            )

            # Step 4:
            # Now that we've replaced b = a.foo() with a.foo_(),
            # We need to replace any later usages of "b" with "a"
            for old in itertools.chain([node], later_view_inverse_node_usages):
                new = self_arg
                nodes_to_update = [
                    n for n in old.users if n.meta["node_idx"] > node.meta["node_idx"]
                ]
                for node_to_update in nodes_to_update:

                    def replace_arg(a):
                        if a == old:
                            return new
                        return a
                    
                    # First, replace usages of "b" with "a"
                    node_to_update.args = tree_map_only(
                        torch.fx.Node, replace_arg, node_to_update.args
                    )
                    node_to_update.kwargs = tree_map_only(
                        torch.fx.Node, replace_arg, node_to_update.kwargs
                    )
                    
                    # Second, update our storage_to_nodes data structure.
                    old_flattened_res = pytree.tree_leaves(old.meta["fake_result"])
                    node_flattened_res = pytree.tree_leaves(
                        node_to_update.meta["fake_result"]
                    )
    
                    old_res_storage = {
                        StorageWeakRef(x._typed_storage())
                        for x in old_flattened_res
                        if isinstance(x, FakeTensor)
                    }
                    node_res_storage = {
                        StorageWeakRef(x._typed_storage())
                        for x in node_flattened_res
                        if isinstance(x, FakeTensor)
                    }
                    
                    # This will happen if we're updating a view op, e.g.
                    # e.g. replacing
                    #     x = view(old)
                    #     x = view(new)
                    # When that happens, we need to make sure to keep our
                    # storage mapping up to date.
                    #
                    # We're checking for len(...) == 1 here because all view ops are guaranteed to return either a single tensor,
                    # or multiple tensors that all share the same storage.
                    # We can't just check equality because we might encounter FX nodes that return zero tensor outputs.
                    if (
                        len(old_res_storage) == 1
                        and len(node_res_storage) == 1
                        and old_res_storage == node_res_storage
                    ):
                        new_flattened_res = pytree.tree_leaves(new.meta["fake_result"])
                        new_res_storage = {
                            StorageWeakRef(x._typed_storage())
                            for x in new_flattened_res
                            if isinstance(x, FakeTensor)
                        }
                        (new_ref,) = new_res_storage
                        (node_ref,) = node_res_storage
                        # Technically, "old_ref" and all its aliases will remain
                        # in our mapping.
                        # That should be fine though, since we deleted "old"
                        # from the graph at this point.
                        storage_to_nodes[node_ref].update(
                            storage_to_nodes[new_ref]
                        )
                        storage_to_nodes[new_ref].update(
                            storage_to_nodes[node_ref]
                        )

    # ---- Step 5: delete eliminated view_scatter nodes ----
    # Need to take care not to delete any of these nodes until after *all* modifications
    # to the graph are finished.
    for to_delete in all_later_view_inverse_nodes_to_delete:
        gm.graph.erase_node(to_delete)

    gm.recompile()
    return gm


def _check_operator_has_out_variant(op_target) -> bool:
    """
    检查算子是否有.out变体API
    
    Args:
        op_target: 算子目标（torch._ops.OpOverload）
    
    Returns:
        bool: 如果算子有.out变体则返回True，否则返回False
    """
    if not isinstance(op_target, torch._ops.OpOverload):
        return False
    
    try:
        op_overloadpacket = op_target.overloadpacket
        
        # 检查是否有.out变体
        # 在PyTorch中，.out变体通常通过overloadpacket.out访问
        if hasattr(op_overloadpacket, 'out'):
            out_op = getattr(op_overloadpacket, 'out')
            # 检查out_op是否有default overload
            if hasattr(out_op, 'default'):
                return True
            # 或者out_op本身就是一个OpOverload
            if isinstance(out_op, torch._ops.OpOverload):
                return True
            
    except Exception as e:
        logger.debug(f"Failed to check out variant for {op_target}: {e}")
        return False
    
    return False


def _get_out_variant_op(op_target):
    """
    获取算子的.out变体
    
    Args:
        op_target: 算子目标（torch._ops.OpOverload）
    
    Returns:
        torch._ops.OpOverload: .out变体算子，如果不存在则返回None
    """
    if not isinstance(op_target, torch._ops.OpOverload):
        return None
    
    try:
        op_overloadpacket = op_target.overloadpacket
        if hasattr(op_overloadpacket, 'out'):
            out_op = getattr(op_overloadpacket, 'out')
            # 尝试获取default overload
            if hasattr(out_op, 'default'):
                return out_op.default
            # 如果out_op本身就是一个OpOverload，直接返回
            if isinstance(out_op, torch._ops.OpOverload):
                return out_op
    except Exception as e:
        logger.debug(f"Failed to get out variant for {op_target}: {e}")
        return None
    
    return None


def _is_first_dim_concat(cat_node: fx.Node) -> bool:
    """
    检查cat节点是否在首轴（dim=0）进行拼接
    
    Args:
        cat_node: cat节点
    
    Returns:
        bool: 如果是首轴拼接则返回True
    """
    if cat_node.target not in (aten.cat.default, aten.cat.names):
        return False
    
    # 获取dim参数，默认为0
    dim = 0
    if len(cat_node.args) > 1:
        dim = cat_node.args[1]
    elif 'dim' in cat_node.kwargs:
        dim = cat_node.kwargs['dim']
    
    # 检查是否为0（首轴）
    if isinstance(dim, fx.Node):
        # 如果是节点，尝试从meta中获取值
        if 'val' in dim.meta:
            dim = dim.meta['val']
        else:
            logger.debug(f"Cannot determine dim value for cat node {cat_node.name}, assuming not first dim")
            return False
    
    return dim == 0


def _check_sequential_execution(input_nodes: List[fx.Node]) -> bool:
    """
    检查输入节点是否按序执行（通过node_idx判断）
    
    Args:
        input_nodes: 输入节点列表
    
    Returns:
        bool: 如果按序执行则返回True
    """
    if len(input_nodes) < 2:
        return True
    
    # 获取所有节点的执行顺序（node_idx）
    node_indices = []
    for node in input_nodes:
        if 'node_idx' not in node.meta:
            logger.debug(f"Node {node.name} does not have node_idx in meta, cannot verify sequential execution")
            return False
        node_indices.append(node.meta['node_idx'])
    
    # 检查是否按序执行（node_idx递增）
    for i in range(len(node_indices) - 1):
        if node_indices[i] >= node_indices[i + 1]:
            logger.debug(f"Nodes are not in sequential order: {node_indices}")
            return False
    
    return True


def _check_same_stream(input_nodes: List[fx.Node]) -> bool:
    """
    检查输入节点是否在同一流上
    
    Args:
        input_nodes: 输入节点列表
    
    Returns:
        bool: 如果在同一流上则返回True
    """
    from torchair._utils.graph_utils import verify_nodes_on_same_stream
    return verify_nodes_on_same_stream(input_nodes)


def _check_event_guaranteed_order(node1: fx.Node, node2: fx.Node, graph: fx.Graph) -> bool:
    """
    检查两个节点之间是否有event保证执行顺序
    
    如果node1和node2在不同流上，需要检查它们之间是否有event控制来保证顺序。
    检查方法：
    1. 查找node1和node2之间的所有节点
    2. 检查是否有event相关的节点（air.record, air.wait, tagged_event_record, tagged_event_wait）
    3. 如果有event节点，且event的record在node1之后，wait在node2之前，则认为有event保证
    
    Args:
        node1: 第一个节点（应该先执行）
        node2: 第二个节点（应该后执行）
        graph: FX图
    
    Returns:
        bool: 如果有event保证顺序则返回True
    """
    if node1.meta.get('stream_label') == node2.meta.get('stream_label'):
        # 同一流上，不需要event
        return True
    
    # 不同流，需要检查event
    node1_idx = node1.meta.get('node_idx', -1)
    node2_idx = node2.meta.get('node_idx', -1)
    
    if node1_idx < 0 or node2_idx < 0:
        logger.debug(f"Cannot determine node_idx for event check: node1={node1.name}, node2={node2.name}")
        return False
    
    if node1_idx >= node2_idx:
        # node1应该在node2之前
        return False
    
    # 查找node1和node2之间的节点
    event_ops = {
        "air.record.default",
        "air.wait.default", 
        "air.tagged_event_record.default",
        "air.tagged_event_wait.default"
    }
    
    found_record = False
    found_wait = False
    
    for node in graph.nodes:
        node_idx = node.meta.get('node_idx', -1)
        if node_idx <= node1_idx:
            continue
        if node_idx >= node2_idx:
            break
        
        # 检查是否是event相关节点
        if hasattr(node, 'target'):
            target_str = str(node.target)
            if target_str in event_ops:
                if "record" in target_str:
                    found_record = True
                    logger.debug(f"Found event record node {node.name} between {node1.name} and {node2.name}")
                elif "wait" in target_str:
                    found_wait = True
                    logger.debug(f"Found event wait node {node.name} between {node1.name} and {node2.name}")
    
    # 如果有record和wait，则认为有event保证
    if found_record and found_wait:
        logger.debug(f"Event guaranteed order between {node1.name} and {node2.name}")
        return True
    
    # 如果没有event，但节点在不同流上，返回False
    logger.debug(f"No event guarantee between {node1.name} (stream={node1.meta.get('stream_label')}) "
                 f"and {node2.name} (stream={node2.meta.get('stream_label')})")
    return False


def _check_cross_stream_with_event(input_nodes: List[fx.Node], graph: fx.Graph) -> bool:
    """
    检查输入节点是否跨流，如果跨流则必须有event保证顺序
    
    Args:
        input_nodes: 输入节点列表
        graph: FX图
    
    Returns:
        bool: 如果同一流，或跨流但有event保证，则返回True
    """
    # 检查是否在同一流上
    all_streams = []
    for node in input_nodes:
        if not hasattr(node, 'meta') or 'stream_label' not in node.meta:
            logger.debug(f"Node {node.name} has no stream_label, cannot verify cross-stream")
            return False
        all_streams.append(node.meta.get("stream_label"))
    
    unique_streams = set(all_streams)
    
    # 如果所有节点在同一流上，直接返回True
    if len(unique_streams) == 1:
        return True
    
    # 跨流场景，需要检查event
    logger.debug(f"Input nodes are on different streams: {dict(zip(input_nodes, all_streams))}")
    
    # 检查相邻节点之间是否有event保证
    for i in range(len(input_nodes) - 1):
        node1 = input_nodes[i]
        node2 = input_nodes[i + 1]
        
        if not _check_event_guaranteed_order(node1, node2, graph):
            logger.debug(f"No event guarantee between {node1.name} and {node2.name}, cannot optimize")
            return False
    
    logger.debug(f"Cross-stream with event guarantee confirmed for input nodes")
    return True


def optimize_cat_with_out_tensor(gm: GraphModule, example_inputs=None, config=None) -> GraphModule:
    """
    优化cat操作，通过指定算子输出的out tensor来减少内存拷贝。
    
    该优化pass会：
    1. 遍历FX图，寻找cat节点
    2. 判断cat节点是否可优化（首轴拼接、按序执行等）
    3. 如果可优化：
       - 生成cat输出tensor（预申请内存）
       - 找到cat的所有输入tensor的前序算子
       - 使用.out API替换原算子，将输出直接写入预申请内存的对应切块
       - 删除cat节点
    4. 重新编译FX图
    
    Args:
        gm: FX GraphModule
    
    Returns:
        GraphModule: 优化后的FX GraphModule
    """
    logger.debug("[optimize_cat_with_out_tensor] Start processing cat optimization for graph: %s", id(gm))
    
    # 确保节点有流标签
    from torchair._utils.graph_utils import add_stream_label_to_node_meta
    add_stream_label_to_node_meta(gm)
    
    # 确保节点有node_idx（用于判断执行顺序）
    for idx, node in enumerate(gm.graph.nodes):
        if 'node_idx' not in node.meta:
            node.meta['node_idx'] = idx
    
    graph = gm.graph
    nodes_to_erase = []
    nodes_to_modify = []  # [(cat_node, input_nodes, output_shape, output_dtype)]
    
    # 第一步：遍历图，找到所有可优化的cat节点
    for node in graph.nodes:
        if node.op != "call_function":
            continue
        
        # 检查是否为cat节点
        if node.target not in (aten.cat.default, aten.cat.names):
            continue
        
        logger.debug(f"Found cat node: {node.name}")
        
        # 检查是否为首轴拼接
        if not _is_first_dim_concat(node):
            logger.debug(f"Cat node {node.name} is not concatenating on first dim, skip")
            continue
        
        # 获取cat的输入tensor列表
        if len(node.args) == 0:
            logger.debug(f"Cat node {node.name} has no args, skip")
            continue
        
        input_tensors = node.args[0]
        if not isinstance(input_tensors, (list, tuple)):
            logger.debug(f"Cat node {node.name} input is not a list/tuple, skip")
            continue
        
        if len(input_tensors) < 2:
            logger.debug(f"Cat node {node.name} has less than 2 inputs, skip")
            continue
        
        # 获取生成这些输入的前序算子节点
        input_nodes = []
        for input_tensor in input_tensors:
            if not isinstance(input_tensor, fx.Node):
                logger.debug(f"Cat node {node.name} has non-node input, skip")
                break
            input_nodes.append(input_tensor)
        
        if len(input_nodes) != len(input_tensors):
            continue
        
        # 检查执行顺序（按序执行）
        if not _check_sequential_execution(input_nodes):
            logger.debug(f"Cat node {node.name} inputs are not in sequential execution order, skip")
            continue
        
        # 检查流一致性：同一流或跨流但有event保证
        if not _check_cross_stream_with_event(input_nodes, graph):
            logger.debug(f"Cat node {node.name} inputs are on different streams without event guarantee, skip")
            continue
        
        # 检查所有前序算子是否有.out变体
        can_optimize = True
        for input_node in input_nodes:
            if input_node.op != "call_function":
                can_optimize = False
                logger.debug(f"Input node {input_node.name} is not a call_function, cannot optimize")
                break
            
            if not _check_operator_has_out_variant(input_node.target):
                can_optimize = False
                logger.debug(f"Input node {input_node.name} (target: {input_node.target}) does not have .out variant, cannot optimize")
                break
        
        if not can_optimize:
            continue
        
        # 获取输出shape和dtype
        if 'val' not in node.meta:
            logger.debug(f"Cat node {node.name} has no 'val' in meta, skip")
            continue
        
        output_val = node.meta['val']
        if not isinstance(output_val, torch.Tensor):
            logger.debug(f"Cat node {node.name} output is not a tensor, skip")
            continue
        
        output_shape = list(output_val.shape)
        output_dtype = output_val.dtype
        output_device = output_val.device
        
        # 记录需要优化的cat节点
        nodes_to_modify.append((node, input_nodes, output_shape, output_dtype, output_device))
        logger.debug(f"Cat node {node.name} is optimizable, will be processed")
    
    # 第二步：执行优化
    for cat_node, input_nodes, output_shape, output_dtype, output_device in nodes_to_modify:
        logger.debug(f"Optimizing cat node: {cat_node.name}")
        
        # 生成cat输出tensor（预申请内存）
        # 注意：实际申请的内存会有padding，但这里我们使用torch.empty来申请
        with graph.inserting_before(cat_node):
            # 创建empty节点来预申请输出内存
            output_tensor_node = graph.call_function(
                torch.empty,
                args=(output_shape,),
                kwargs={'dtype': output_dtype, 'device': output_device}
            )
            # 复制meta信息
            if 'val' in cat_node.meta:
                output_tensor_node.meta['val'] = cat_node.meta['val']
        
        # 对每个输入，找到对应的前序算子并使用.out API替换
        # 需要计算每个输入在输出tensor中的切块位置
        input_shapes = []
        for input_node in input_nodes:
            if 'val' not in input_node.meta:
                logger.debug(f"Input node {input_node.name} has no 'val' in meta, cannot optimize")
                break
            input_val = input_node.meta['val']
            if not isinstance(input_val, torch.Tensor):
                logger.debug(f"Input node {input_node.name} output is not a tensor, cannot optimize")
                break
            input_shapes.append(list(input_val.shape))
        
        if len(input_shapes) != len(input_nodes):
            logger.debug(f"Cannot get all input shapes for cat node {cat_node.name}, skip optimization")
            continue
        
        # 计算每个输入在输出tensor中的切块位置（首轴拼接，所以是result[i]）
        # 例如：result[0], result[1], ...
        # 对于首轴拼接，使用 aten.select 来创建view，确保不引入内存拷贝
        replaced_nodes = []
        for idx, input_node in enumerate(input_nodes):
            # 计算切块的shape
            input_shape = input_shapes[idx]
            # 对于首轴拼接，使用 select(dim=0, index=idx) 来创建view
            with graph.inserting_before(input_node):
                # 使用 aten.select 来创建view，确保不引入内存拷贝
                slice_node = graph.call_function(
                    aten.select.default,
                    args=(output_tensor_node, 0, idx)
                )
                # 复制meta信息
                if 'val' in input_node.meta:
                    slice_node.meta['val'] = input_node.meta['val']
            
            # 获取.out变体算子
            out_op = _get_out_variant_op(input_node.target)
            if out_op is None:
                logger.debug(f"Cannot get .out variant for {input_node.target}, skip")
                break
            
            # 替换原算子为.out版本
            # 构建新的args和kwargs
            new_args = list(input_node.args)
            new_kwargs = dict(input_node.kwargs)
            new_kwargs['out'] = slice_node
            
            # 创建新的.out算子节点
            with graph.inserting_before(input_node):
                new_node = graph.call_function(
                    out_op,
                    args=tuple(new_args),
                    kwargs=new_kwargs
                )
                # 复制meta信息
                if 'val' in input_node.meta:
                    new_node.meta['val'] = input_node.meta['val']
                if 'node_idx' in input_node.meta:
                    new_node.meta['node_idx'] = input_node.meta['node_idx']
                if 'stream_label' in input_node.meta:
                    new_node.meta['stream_label'] = input_node.meta['stream_label']
            
            # 替换原节点的所有使用
            input_node.replace_all_uses_with(new_node)
            replaced_nodes.append((input_node, new_node))
        
        if len(replaced_nodes) != len(input_nodes):
            logger.debug(f"Failed to replace all input nodes for cat node {cat_node.name}, skip")
            # 需要清理已创建的节点
            continue
        
        # 替换cat节点的所有使用为output_tensor_node
        cat_node.replace_all_uses_with(output_tensor_node)
        nodes_to_erase.append(cat_node)
        
        logger.debug(f"Successfully optimized cat node: {cat_node.name}")
    
    # 第三步：删除被替换的cat节点
    for node in nodes_to_erase:
        graph.erase_node(node)
    
    # 重新编译图
    gm.recompile()
    logger.debug("[optimize_cat_with_out_tensor] End processing cat optimization for graph: %s", id(gm))
    
    return gm
