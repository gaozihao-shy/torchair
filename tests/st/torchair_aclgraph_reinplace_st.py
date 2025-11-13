import contextlib
import dataclasses
import logging
import sys
import types
import unittest
from functorch import make_fx

import torch
import torch._inductor.config as inductor_config
from torch._higher_order_ops.auto_functionalize import auto_functionalized
if torch.__version__ >= "2.5":
    from torch._dynamo.utils import ReinplaceCounters
    from torch._higher_order_ops.auto_functionalize import auto_functionalized_v2

import torchair
from torchair.configs.compiler_config import CompilerConfig
from torchair.core.utils import logger
from torchair._acl_concrete_graph.graph_pass import _mutated_input_reinplace

logger.setLevel(logging.DEBUG)

# define stub FA API
def stub_npu_fa_func(*args, **kwargs):
    logger.debug('[Stub] using stub implementation of NPU FA with args: %s and kwargs: %s', args, kwargs)
    return torch.randn([3, 2])
    return torch.empty_like(args[0])  


class StubNpuFA:
    def __init__(self):
        pass


stub_fa = StubNpuFA()
stub_fa.default = stub_npu_fa_func
stub_fa.out = stub_npu_fa_func


class StubConf:
    def __init__(self):
        self.allow_hf32 = 0
        pass


stub_conf = StubConf()

_GLOBAL_POOL_ID = 0


# define stub aclgraph API
def stub_graph_pool_handle():
    global _GLOBAL_POOL_ID
    _GLOBAL_POOL_ID += 1
    pool_id = (_GLOBAL_POOL_ID, 0)
    logger.debug('[Stub] run stub API graph_pool_handle, and return pool id is %s.', pool_id)
    return pool_id


def stub_synchronize():
    logger.debug('[Stub] run stub API stream synchronize with args[].')
    pass


def stub_empty_cache():
    logger.debug('[Stub] run stub API empty_cache')
    pass


@contextlib.contextmanager
def stub_stream(stream=None):
    """Stub function for stream context manager."""
    if stream is not None:
        logger.debug(f"Stub: Pretending to switch to stream [%s]", stream)
    yield


class PatchAttr:
    def __init__(self, obj, attr_name, new_value):
        self.obj = obj
        self.attr_name = attr_name
        self.new_value = new_value
        self.original_value = None

    def __enter__(self):
        if hasattr(self.obj, self.attr_name):
            self.original_value = getattr(self.obj, self.attr_name)
            setattr(self.obj, self.attr_name, self.new_value)
        else:
            raise AttributeError(f"{self.obj} does not have attribute {self.attr_name}")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        setattr(self.obj, self.attr_name, self.original_value)


def raise_exception(*args, **kwargs):
    raise Exception("Should not be called")


@contextlib.contextmanager
def forbidden_attr(obj, attr_name):
    with PatchAttr(obj, attr_name, raise_exception):
        yield


@dataclasses.dataclass
class InputMeta:
    data: torch.Tensor
    is_prompt: bool


class StubNPUGraph:
    def __init__(self):
        logger.debug('[Stub] new stub class NPUGraph.')
        pass

    def capture_begin(self, pool=None, capture_error_mode="global"):
        logger.debug('[Stub] run stub API capture_begin with args[].')
        pass

    def capture_end(self):
        logger.debug('[Stub] run stub API capture_end with args[].')
        pass

    def replay(self):
        logger.debug('[Stub] run stub API replay with args[].')
        pass

    def reset(self):
        logger.debug('[Stub] run stub API reset with args[].')
        pass

    def pool(self):
        logger.debug('[Stub] run stub API pool with args[].')
        return (0, 1)


class graph:
    def __init__(
            self,
            npu_graph,
            pool=None,
            stream=None,
            capture_error_mode: str = "global"):
        logger.debug('[Stub] new stub class graph with args[%s, %s, %s, %s].',
                     type(npu_graph), pool, stream, capture_error_mode)
        self.stream_ctx = stub_stream(stream)
        self.npu_graph = npu_graph
        self.pool = () if pool is None else (pool,)
        self.stream = stream
        self.capture_error_mode = capture_error_mode
        pass

    def __enter__(self):
        torch.npu.synchronize()
        import gc
        gc.collect()
        torch.npu.empty_cache()
        self.stream_ctx.__enter__()

        pass

    def __exit__(self, exc_type, exc_value, traceback):
        pass


class StubStream:
    _counter = 0

    def __new__(cls, device=None, priority=0, **kwargs):
        stream_id = f"stream{cls._counter}"
        cls._counter += 1
        logger.debug('[Stub] new stub class Stream %s.', stream_id)
        return stream_id

    def wait_event(self, event):
        pass

    def wait_stream(self, stream):
        pass

    def record_event(self, event=None):
        pass


class StubStreams:

    def Stream(self, event):
        return StubStream()


def current_stream(device=None):
    logger.debug('[Stub] run stub API current_stream.')
    return "current_stream"


def set_stream(stream):
    logger.debug('[Stub] run stub API set_stream.')
    return "set_stream"


def record_stream():
    logger.debug('[Stub] run stub API record_stream.')
    return "record_stream"


def current_device():
    logger.debug('[Stub] run stub API current_device.')
    return "current_device"


def memory_snapshot():
    segments = [
        {'device': 0, 'address': 140366409891840, 'total_size': 1342177280, 'allocated_size': 0, 'requested_size': 0,
         'stream': 146751312, 'segment_type': 'large', 'segment_pool_id': (0, 1), 'is_expandable': False, 'frames': [],
         'blocks': [
             {'address': 140366409891840, 'size': 1342177280, 'requested_size': 1342177280, 'state': 'inactive',
              'frames': []}]
         },
        {'device': 0, 'address': 140370157502464, 'total_size': 2097152, 'allocated_size': 512,
         'requested_size': 8, 'stream': 0, 'segment_type': 'small', 'segment_pool_id': (0, 0), 'is_expandable': False,
         'frames': [], 'blocks': [
            {'address': 140370157502464, 'size': 512, 'requested_size': 8, 'state': 'active_allocated', 'frames': []},
            {'address': 140370157503488, 'size': 2096128, 'requested_size': 0, 'state': 'inactive', 'frames': []}]
         }
    ]
    return segments


class StubEvent:
    def __new__(cls):
        return super().__new__(cls)

    def record(self, stream=None):
        logger.debug('[Stub]Event record.')
        return

    def wait(self, stream=None):
        logger.debug('[Stub]Event wait.')
        return

    def reset(self, stream=None):
        logger.debug('[Stub]Event reset.')
        return


class _AutocastModule(types.ModuleType):
    autocast = lambda *_, **__: lambda f: f


class StubAmp:
    def __init__(self):
        logger.debug('[Stub] stub amp module.')

    def __new__(cls):
        return super().__new__(cls)

    def autocast(self):
        logger.debug('[Stub]Amp autocast')
        return

StubAmp.autocast_mode = _AutocastModule


class Stub_C:
    def __init__(self):
        logger.debug('[Stub] new stub _C Module.')
        pass

    @staticmethod
    def _npu_getCheckpointState(device, pool):
        logger.debug('[Stub] run stub API _npu_getCheckpointState with args[%s, %s].', device, pool)
        return "stub_mem_state"

    @staticmethod
    def _npu_setCheckpointPoolState(device, mem_state, stale_storages_ptr, storages_to_add_deleters_to_ptr):
        logger.debug('[Stub] run stub API _npu_setCheckpointPoolState to mem state %s.', mem_state)
        return

    @staticmethod
    def _construct_storage_from_data_pointer(data_ptr, device, nbytes):
        logger.debug('[Stub] run stub API _construct_storage_from_data_pointer with storage nbytes %s.', nbytes)
        return torch.Storage(nbytes)

    @staticmethod
    def _construct_NPU_Tensor_From_Storage_And_Metadata(metadata, storage):
        logger.debug('[Stub] run stub API _construct_NPU_Tensor_From_Storage_And_Metadata with metadata.')
        return torch.empty_strided(metadata['size'], metadata['stride'],
                                   dtype=metadata['dtype'],
                                   device=metadata['device'])


# define stub submodule
class StubNpu:
    def __init__(self):
        logger.debug('[Stub] new stub module npu.')
        self.npu_fused_infer_attention_score = stub_fa
        self._npu_fused_infer_attention_score_get_max_workspace = stub_fa
        self.npu_fused_infer_attention_score_v2 = stub_fa
        self._npu_fused_infer_attention_score_v2_get_max_workspace = stub_fa
        self.NPUGraph = StubNPUGraph
        self.graph = graph
        self.Stream = StubStream
        self.streams = StubStreams
        self.Event = StubEvent
        self.current_stream = current_stream
        self.set_stream = set_stream
        self.current_device = current_device
        self.stream = stub_stream
        self.graph_pool_handle = stub_graph_pool_handle
        self.synchronize = stub_synchronize
        self.empty_cache = stub_empty_cache
        self.memory_snapshot = memory_snapshot
        self.matmul = stub_conf
        self.conv = stub_conf
        self._C = Stub_C
        self.amp = StubAmp


def patch_ops_npu_module(stub_module):
    original_module = None
    original_exists = hasattr(torch.ops, 'npu')
    if original_exists:
        original_module = torch.ops.npu

    torch.ops.npu = stub_module
    logger.debug('[Stub] Original torch.ops.npu module is replaced by stub implementation: %s', torch.ops.npu)
    return original_module


def patch_torch_point_npu_module(stub_module):
    original_module = None
    original_exists = hasattr(torch, 'npu')
    if original_exists:
        original_module = torch.npu

    torch.npu = stub_module
    logger.debug('[Stub] Original torch.npu module is replaced by stub implementation: %s', torch.npu)
    return original_module


def patch_torch_npu_module(stub_module):
    original_module = None
    if 'torch_npu' in sys.modules:
        original_module = sys.modules['torch_npu']

    module = types.ModuleType('torch_npu_stub')
    module.npu = stub_module
    module._C = stub_module._C
    module.__all__ = ['npu']

    sys.modules['torch_npu'] = module
    logger.debug('[Stub] Original torch_npu.npu module is replaced by stub implementation: %s',
                 sys.modules['torch_npu'])
    return original_module


def num_reinplacing_failures():
    return ReinplaceCounters.get_total_missed()


def miss_inplaced_bytes():
    return ReinplaceCounters.get_total_missed_bytes()


lib = torch.library.Library("npu", "FRAGMENT")
lib.define("sin(Tensor x, Tensor(a!) result) -> None")
@torch.library.impl(lib, "sin", "PrivateUse1")
def sin(x, result):
    result.copy_(x.sin())

@torch.library.impl(lib, "sin", "Meta")
def sin(x, result):
    pass


lib.define("sin_cos(Tensor x, Tensor(a!) out_sin, Tensor(b!) out_cos) -> None")
@torch.library.impl(lib, "sin_cos", "PrivateUse1")
def sin_cos(x, out_sin, out_cos):
    out_sin.copy_(x.sin())
    out_cos.copy_(x.cos())

@torch.library.impl(lib, "sin_cos", "Meta")
def sin_cos(x, out_sin, out_cos):
    pass

lib.define("boo(Tensor(a!) x) -> None")
@torch.library.impl(lib, "boo", "PrivateUse1")
def boo(x):
    x.sin_()

@torch.library.impl(lib, "boo", "Meta")
def boo(x):
    pass


class AclGraphSt(unittest.TestCase):
    def __init__(self, methodName='runTest'):
        super().__init__(methodName)
        self.original_npu_module = None
        self.original_torch_point_npu_module = None
        self.original_torch_npu_module = None
        self.stub_module = StubNpu()

    def setUp(self) -> None:
        self.original_npu_module = patch_ops_npu_module(self.stub_module)
        self.original_torch_point_npu_module = patch_torch_point_npu_module(self.stub_module)
        self.original_torch_npu_module = patch_torch_npu_module(self.stub_module)
        from torchair._acl_concrete_graph.fx2acl_converter import AclConcreteGraph
        self.call_bak = AclConcreteGraph.__call__
        return super().setUp()

    def tearDown(self) -> None:
        torch.ops.npu = self.original_npu_module
        torch.npu = self.original_torch_point_npu_module
        sys.modules['torch_npu'] = self.original_torch_npu_module
        from torchair._acl_concrete_graph.fx2acl_converter import AclConcreteGraph
        AclConcreteGraph.__call__ = self.call_bak
        return super().tearDown()
    
    @unittest.skipIf(torch.__version__ < "2.5", "torch._dynamo.utils.ReinplaceCounters and torch._dynamo.utils.ReInplaceTrigger is unsupported when torch < 2.5")
    def test_counters_functionalize_old(self):
        ReinplaceCounters.clear()

        def f(x):
            out = torch.empty_like(x)
            _, new_out = auto_functionalized(torch.ops.npu.sin, x=x, result=out)
            y = out * new_out
            return new_out, y

        x = torch.randn(3)
        gm = make_fx(f, tracing_mode="fake")(x)
        _mutated_input_reinplace(gm)

        # We shouldn't have been able to reinplace `out` because it was used after
        # auto_functionalized. Note that this usually doesn't happen in practice;
        # we're artificially creating this example to test the counter.
        # IF THIS NUMBER GOES TO ZERO, PLEASE FIND ANOTHER EXAMPLE
        self.assertEqual(num_reinplacing_failures(), 1)
        self.assertEqual(miss_inplaced_bytes(), 12)
    
    @unittest.skipIf(torch.__version__ < "2.5", "torch.ops.higher_order.auto_functionalized_v2 is unsupported when torch < 2.5")
    def test_counters_functionalize_v2(self):
        ReinplaceCounters.clear()

        def f(x):
            out = torch.empty_like(x)
            _, new_out = auto_functionalized_v2(
                torch.ops.npu.sin,
                x=x,
                _result_base_index=0,
                _result_size=(3,),
                _result_stride=(1,),
                _result_storage_offset=0,
                _all_bases=[out],
            )
            y = out * new_out
            return new_out, y

        x = torch.randn(3)
        gm = make_fx(f, tracing_mode="fake")(x)
        _mutated_input_reinplace(gm)

        # We shouldn't have been able to reinplace `out` because it was used after
        # auto_functionalized. Note that this usually doesn't happen in practice;
        # we're artificially creating this example to test the counter.
        # IF THIS NUMBER GOES TO ZERO, PLEASE FIND ANOTHER EXAMPLE
        self.assertEqual(num_reinplacing_failures(), 1)
    
    def get_not_inplaced_count(self, graph):
        counter = 0
        auto_functionalized_found = False
        has_v2 = hasattr(torch.ops.higher_order, 'auto_functionalized_v2')
        for node in graph.nodes:
            if (node.target == torch.ops.higher_order.auto_functionalized) or (
                has_v2 and node.target == torch.ops.higher_order.auto_functionalized_v2
            ):
                auto_functionalized_found = True
                counter += len(node.meta["only_clone_these_tensors"])
        assert auto_functionalized_found
        return counter

    @unittest.skipIf(torch.__version__ < "2.5", "torch.ops.higher_order.auto_functionalized_v2 is unsupported when torch < 2.5")
    def test_view_inplaced_functionalize_v2(self):
        def f(arg0_1):
            torch.ops.aten.select.int(arg0_1, 0, 0)
            auto_functionalized = auto_functionalized_v2(
                torch.ops.npu.boo,
                _x_base_index=0,
                _x_size=(3,),
                _x_stride=(1,),
                _x_storage_offset=0,
                _all_bases=[arg0_1],
            )
            getitem_1 = auto_functionalized[1]
            torch.ops.aten.copy_.default(arg0_1, getitem_1)
            return ()

        x1 = torch.randn(3)
        gm = make_fx(f, tracing_mode="fake")(x1)
        _mutated_input_reinplace(gm)

        self.assertEqual(self.get_not_inplaced_count(gm.graph), 0)
    
    @unittest.skipIf(torch.__version__ < "2.5", "torch.ops.higher_order.auto_functionalized_v2 is unsupported when torch < 2.5")
    def test_view_inplaced2_functionalize_v2(self):
        def f(arg0_1):
            _select = torch.ops.aten.select.int(arg0_1, 0, 0)
            another_view = arg0_1[2]
            auto_functionalized = auto_functionalized_v2(
                torch.ops.npu.boo,
                _x_base_index=0,
                _x_size=(3,),
                _x_stride=(1,),
                _x_storage_offset=0,
                _all_bases=[arg0_1],
            )
            getitem_1 = auto_functionalized[1]
            _copy = torch.ops.aten.copy_.default(arg0_1, getitem_1)
            return another_view

        x1 = torch.randn(3)
        gm = make_fx(f, tracing_mode="fake")(x1)
        _mutated_input_reinplace(gm)

        self.assertEqual(self.get_not_inplaced_count(gm.graph), 0)
    
    @unittest.skipIf(torch.__version__ < "2.5", "torch.ops.higher_order.auto_functionalized_v2 is unsupported when torch < 2.5")
    def test_views_not_inplaced_functionalize_v2(self):
        def f(arg0_1):
            _select = torch.ops.aten.select.int(arg0_1, 0, 0)
            another_view = arg0_1[2]
            auto_functionalized = auto_functionalized_v2(
                torch.ops.npu.boo,
                _x_base_index=0,
                _x_size=(3,),
                _x_stride=(1,),
                _x_storage_offset=0,
                _all_bases=[arg0_1],
            )
            getitem_1 = auto_functionalized[1]
            use_another_view = another_view * 10
            _copy = torch.ops.aten.copy_.default(arg0_1, getitem_1)
            return use_another_view

        x1 = torch.randn(3)
        gm = make_fx(f, tracing_mode="fake")(x1)
        _mutated_input_reinplace(gm)

        self.assertEqual(self.get_not_inplaced_count(gm.graph), 1)

    @unittest.skipIf(torch.__version__ < "2.5", "torch.ops.higher_order.auto_functionalized_v2 is unsupported when torch < 2.5")
    def test_views_not_inplaced2_functionalize_v2(self):
        def f(arg0_1):
            _select = torch.ops.aten.select.int(arg0_1, 0, 0)
            _another_view = arg0_1[2]
            auto_functionalized = auto_functionalized_v2(
                torch.ops.npu.boo,
                _x_base_index=0,
                _x_size=(3,),
                _x_stride=(1,),
                _x_storage_offset=0,
                _all_bases=[arg0_1],
            )
            _getitem_1 = auto_functionalized[1]
            return

        x1 = torch.randn(3)
        gm = make_fx(f, tracing_mode="fake")(x1)
        _mutated_input_reinplace(gm)

        self.assertEqual(self.get_not_inplaced_count(gm.graph), 1)
    
    @unittest.skipIf(torch.__version__ < "2.5", "torch.ops.higher_order.auto_functionalized_v2 is unsupported when torch < 2.5")
    def test_views_not_inplaced3_functionalize_v2(self):
        def f(arg0_1):
            a = torch.ones(10)
            another_view = a[2]
            auto_functionalized = auto_functionalized_v2(
                torch.ops.npu.boo,
                _x_base_index=0,
                _x_size=(),
                _x_stride=(),
                _x_storage_offset=0,
                _all_bases=[a],
            )
            _getitem_1 = auto_functionalized[1]
            return another_view
         
        x1 = torch.randn(3)
        gm = make_fx(f, tracing_mode="fake")(x1)
        _mutated_input_reinplace(gm)
      
        self.assertEqual(self.get_not_inplaced_count(gm.graph), 1)

    @unittest.skipIf(torch.__version__ < "2.5", "torch.ops.higher_order.auto_functionalized_v2 is unsupported when torch < 2.5")
    def test_multiple_mutations(self):
        ReinplaceCounters.clear()

        def f(x, out):
            torch.ops.npu.sin(x, out)
            torch.ops.npu.sin(out, out)
            torch.ops.npu.sin(out, out)
            return out

        x = torch.randn(3)
        out = torch.randn(3)

        config = CompilerConfig()
        config.mode = "reduce-overhead"
        aclgraph_backend = torchair.get_npu_backend(compiler_config=config)
        model = torch.compile(f, backend=aclgraph_backend)

        result = model(x, out)
        self.assertEqual(result, x.sin().sin().sin())
        self.assertEqual(result, out)
        self.assertEqual(num_reinplacing_failures(), 0)
    
    @unittest.skipIf(torch.__version__ < "2.5", "torch.ops.higher_order.auto_functionalized_v2 is unsupported when torch < 2.5")
    def test_multiple_intermediate(self):
        ReinplaceCounters.clear()

        def f(x):
            out = torch.empty_like(x)
            sin(x, out)
            sin(out, out)
            sin(out, out)
            return out
        
        x = torch.randn(3)

        config = CompilerConfig()
        config.mode = "reduce-overhead"
        aclgraph_backend = torchair.get_npu_backend(compiler_config=config)
        model = torch.compile(f, backend=aclgraph_backend)
        
        result = model(x)
        self.assertEqual(result, x.sin().sin().sin())
        self.assertEqual(num_reinplacing_failures(), 0)
    
    @unittest.skipIf(torch.__version__ < "2.5", "torch.ops.higher_order.auto_functionalized_v2 is unsupported when torch < 2.5")
    def test_lists_functionalize_v2(self):
        ReinplaceCounters.clear()
        with inductor_config.patch({"enable_auto_functionalized_v2": True}):
            
            lib = torch.library.Library("npu", "FRAGMENT")
            lib.define("mutate_op(Tensor(a!)[] y) -> None")
            @torch.library.impl(lib, "mutate_op", "PrivateUse1")
            def mutate_op(y):
                y[0].add_(2)
                y[1].add_(3)

            @torch.library.impl(lib, "mutate_op", "Meta")
            def mutate_op(y):
                pass

            def f(b):
                torch.ops.npu.mutate_op([b[0], b[1]])

            x1 = torch.tensor([0.3, 0.4])

            config = CompilerConfig()
            config.mode = "reduce-overhead"
            aclgraph_backend = torchair.get_npu_backend(compiler_config=config)
            model = torch.compile(f, backend=aclgraph_backend)
            
            result = model(x1)
            # We can inplace the base y. no clones emitted.
            self.assertEqual(num_reinplacing_failures(), 0)
            self.assertEqual(miss_inplaced_bytes(), 0)

    @unittest.skipIf(torch.__version__ < "2.5", "torch._dynamo.utils.ReinplaceCounters and torch._dynamo.utils.ReInplaceTrigger is unsupported when torch < 2.5")
    def test_lists_old_functionalize(self):
        ReinplaceCounters.clear()
        with inductor_config.patch({"enable_auto_functionalized_v2": False}):

            lib = torch.library.Library("npu", "FRAGMENT")
            lib.define("mutate_op(Tensor(a!)[] y) -> None")
            @torch.library.impl(lib, "mutate_op", "PrivateUse1")
            def mutate_op(y):
                y[0].add_(2)
                y[1].add_(3)

            @torch.library.impl(lib, "mutate_op", "Meta")
            def mutate_op(y):
                pass

            def f(b):
                torch.ops.npu.mutate_op([b[0], b[1]])

            x1 = torch.tensor([0.3, 0.4])

            config = CompilerConfig()
            config.mode = "reduce-overhead"
            aclgraph_backend = torchair.get_npu_backend(compiler_config=config)
            model = torch.compile(f, backend=aclgraph_backend)
            
            result = model(x1)
            # Can't reinplace on views yet (1 for the "entire list" failing to reinplace)
            self.assertEqual(num_reinplacing_failures(), 1)
            self.assertEqual(miss_inplaced_bytes(), 8)
    
    @unittest.skipIf(torch.__version__ < "2.5", "torch.ops.higher_order.auto_functionalized_v2 is unsupported when torch < 2.5")
    def test_input_mutation_mutiple_times(self):
        @torch.compiler.nested_compile_region
        def gn(x, y):
            x.add_(1)
            return torch.mul(x, y)

        def fn(x, y):
            z = gn(x, y)
            for _ in range(16):
                z += gn(x, y)
            return z

        x = torch.randn(8, requires_grad=False)
        x_clone = x.clone()
        y = torch.randn(8, requires_grad=False)

        config = CompilerConfig()
        config.mode = "reduce-overhead"
        aclgraph_backend = torchair.get_npu_backend(compiler_config=config)
        opt_fn = torch.compile(fn, backend=aclgraph_backend, fullgraph=True)

        with (
            torch.no_grad(),
        ):
            out = opt_fn(x, y)
        exp_out = fn(x_clone, y)
        self.assertEqual(exp_out, out)
        self.assertEqual(x_clone, x)
             
    def test_generalized_scatter(self):
        # This is an integration test for the reinplacing pass.
        def fn(x_1):
            a = torch.ones([2, 3])
            c = torch.ones(2)
            a[:, 0].copy_(c)

            d = a.clone()
            e = torch.ops.aten.as_strided.default(d, [2], [3], 0)
            f = e.clone()

            g = torch.zeros(2)
            e.copy_(g)

            h = torch.zeros(2, 3)
            h[:, 0].copy_(f)

            add_1 = d + h
            return add_1

        x = torch.randn(2, 3)
        expected = fn(x)

        config = CompilerConfig()
        config.mode = "reduce-overhead"
        aclgraph_backend = torchair.get_npu_backend(compiler_config=config)
        opt_fn = torch.compile(fn, backend=aclgraph_backend, fullgraph=True)

        result = opt_fn(x)
        self.assertEqual(result, expected)

if __name__ == '__main__':
    unittest.main()
