import sys
import unittest
import logging

import torch
from npugraph_ex.core.utils import logger

logger.setLevel(logging.DEBUG)

from torchair_st_stub_aclgraph_utils import (
    StubNpu,
    patch_ops_npu_module,
    patch_torch_point_npu_module,
    patch_torch_npu_module,
    register_custom_ops,
)
from torchair_st_utils import capture_logger, generate_faked_module, register_is_npu

torch.utils.rename_privateuse1_backend("npu")
torch._register_device_module('npu', generate_faked_module())

def get_npugraph_ex_backend():
    def _exec(*args, **kwargs):
        import npugraph_ex       
        config = npugraph_ex.CompilerConfig()
        config.mode = "npugraph_ex"
        return npugraph_ex.get_npu_backend(compiler_config=config)(*args, **kwargs)
    return _exec

def register_npugraph_ex_backend():
    from torch._dynamo.backends.registry import _BACKENDS
    if "npugraph_ex" not in _BACKENDS.keys():
        from torch._dynamo import register_backend as _register_npu_backend
        npugraph_ex_backend = get_npugraph_ex_backend()
        _register_npu_backend(npugraph_ex_backend, "npugraph_ex")

class NpugraphExStreamSt(unittest.TestCase):
    def __init__(self, methodName='runTest'):
        super().__init__(methodName)
        self.original_npu_module = None
        self.original_torch_point_npu_module = None
        self.original_torch_npu_module = None
        self.stub_module = StubNpu()
        register_custom_ops()
        register_is_npu()

    def setUp(self) -> None:
        self.original_npu_module = patch_ops_npu_module(self.stub_module)
        self.original_torch_point_npu_module = patch_torch_point_npu_module(self.stub_module)
        self.original_torch_npu_module = patch_torch_npu_module(self.stub_module)

        from npugraph_ex._acl_concrete_graph.fx2acl_converter import AclConcreteGraph
        self.call_bak = AclConcreteGraph.__call__
        from npugraph_ex.inference._cache_compiler import CacheBackend
        self.cachebackend_fw_compiler = CacheBackend.fw_compiler
        from npugraph_ex._acl_concrete_graph import cat_optimization
        self.optimize_cat_with_out_tensor = cat_optimization.optimize_cat_with_out_tensor
        register_npugraph_ex_backend()
        return super().setUp()

    def tearDown(self) -> None:
        torch.ops.npu = self.original_npu_module
        torch.npu = self.original_torch_point_npu_module
        sys.modules['torch_npu'] = self.original_torch_npu_module
        from npugraph_ex._acl_concrete_graph.fx2acl_converter import AclConcreteGraph
        AclConcreteGraph.__call__ = self.call_bak
        from npugraph_ex.inference._cache_compiler import CacheBackend
        CacheBackend.fw_compiler = self.cachebackend_fw_compiler
        from npugraph_ex._acl_concrete_graph import cat_optimization
        cat_optimization.optimize_cat_with_out_tensor = self.optimize_cat_with_out_tensor
        return super().tearDown()
    
    def test_npu_stream_switch_with_stream_closure(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, in1, in2, in3, in4):
                default_stream = torch.npu.current_stream()
                s1 = torch.npu.Stream()
                s2 = torch.npu.Stream()
                add_result = torch.add(in1, in2)
                torch.npu.set_stream(s1)
                mm_result1 = torch.mm(in3, in4)
                torch.npu.set_stream(s2)
                mm_result2 = torch.mm(in3, in4)
                torch.npu.set_stream(default_stream)
                return add_result, mm_result1, mm_result2
                # with npugraph_ex.scope.npu_stream_switch('1', 3):
                #     mm_result1 = torch.mm(in3, in4)
                #     with npugraph_ex.scope.npu_stream_switch('2', 3):
                #         mm_result2 = torch.mm(in3, in4)
                # return add_result, mm_result1, mm_result2

        options = {"clone_input": False, "input_inplace_pass": True}
        model = Model()
        opt_model = torch.compile(model, backend="npugraph_ex", options=options, fullgraph=True, dynamic=False)
        x = torch.randn([3, 3])
        with self.assertLogs(logger, level="DEBUG") as cm, torch.no_grad():
            opt_model(x, x, x, x)

        self.assertTrue(
            any("tagged_event_record_default = torch.ops.air.tagged_event_record.default"
                in log for log in cm.output),
            f"Expected no DEBUG log 'Try to capture node names[tagged_event_record_default] "
            f"type[air.tagged_event_record.default]' in logs: {cm.output}")
        self.assertTrue(
            any("tagged_event_wait_default = torch.ops.air.tagged_event_wait.default"
                in log for log in cm.output),
            f"Expected no DEBUG log 'Try to capture node names[tagged_event_wait_default] "
            f"type[air.tagged_event_wait.default]' in logs: {cm.output}")

        self.assertTrue(
            any("tagged_event_record_default_1 = torch.ops.air.tagged_event_record.default"
                in log for log in cm.output),
            f"Expected no DEBUG log 'Try to capture node names[tagged_event_wait_default_1] "
            f"type[air.tagged_event_wait.default]' in logs: {cm.output}")

        # 两条从流stream分别向主capture流发送record-wait对，以完成event闭环
        # stream tag 2
        self.assertTrue(
            any("tagged_event_wait_default_2 = torch.ops.air.tagged_event_wait.default"
                in log for log in cm.output),
            f"Expected no DEBUG log 'Try to capture node names[tagged_event_wait_default_2] "
            "type[air.tagged_event_wait.default]' in logs: {cm.output}")

        # stream tag 1
        self.assertTrue(
            any("tagged_event_wait_default_3 = torch.ops.air.tagged_event_wait.default"
                in log for log in cm.output),
            f"Expected no DEBUG log 'Try to capture node names[tagged_event_wait_default_3] "
            f"type[air.tagged_event_wait.default]' in logs: {cm.output}")

    # def test_npu_stream_switch_with_tagged_event(self):
    #     from npugraph_ex._acl_concrete_graph.fx2acl_converter import AclConcreteGraph
    #     options = {"clone_input": False, "input_inplace_pass": True}
    #     ext_event1 = npugraph_ex.ops.npu_create_tagged_event(tag="66")
    #     ext_event2 = npugraph_ex.ops.npu_create_tagged_event(tag="77")

    #     class Model(torch.nn.Module):
    #         def __init__(self):
    #             super().__init__()

    #         def forward(self, in1, in2, in3, in4):
    #             add_result = torch.add(in1, in2)
    #             npugraph_ex.ops.npu_tagged_event_record(ext_event1)
    #             npugraph_ex.ops.npu_tagged_event_record(ext_event2)
    #             with npugraph_ex.scope.npu_stream_switch('1', 3):
    #                 npugraph_ex.ops.npu_tagged_event_wait(ext_event1)
    #                 mm_result1 = torch.mm(in3, in4)
    #                 with npugraph_ex.scope.npu_stream_switch('2', 3):
    #                     npugraph_ex.ops.npu_tagged_event_wait(ext_event2)
    #                     mm_result2 = torch.mm(in3, in4)
    #             return add_result, mm_result1, mm_result2

    #     def check_graph(concrete_graph):
    #         event_record = 0
    #         for node in concrete_graph.fx_graph.graph.nodes:
    #             if str(node.target) == "aten.mm.default":
    #                 assert str(node.prev.target) == "air.tagged_event_wait.default"
    #             if str(node.target) == "air.tagged_event_record.default":
    #                 event_record += 1
    #         assert event_record == 5, f"expect event record count is 5, but got {event_record}"

    #     def decorator(call):
    #         def wrapper(*args, **kwargs):
    #             assert len(args) >= 3
    #             check_graph(args[0])
    #             return tuple([args[0], args[1], args[2]])

    #         return wrapper

    #     AclConcreteGraph.__call__ = decorator(AclConcreteGraph.__call__)

    #     model = Model()
    #     opt_model = torch.compile(model, backend="npugraph_ex", options=options, fullgraph=True, dynamic=False)
    #     x = torch.randn([3, 3])
    #     y = torch.randn([3, 3])
    #     z = torch.randn([3, 3])
    #     w = torch.randn([3, 3])
    #     opt_model(x, y, z, w)

    # def test_npu_stream_switch_with_super_kernel_scope(self):
    #     from npugraph_ex._acl_concrete_graph.fx2acl_converter import AclConcreteGraph
    #     options = {"input_inplace_pass": True, "clone_input": False}

    #     class Model(torch.nn.Module):
    #         def __init__(self):
    #             super().__init__()

    #         def forward(self, in1, in2, in3, in4):
    #             add_result = torch.add(in1, in2)
    #             # superkernel scope no need to insert event wait
    #             with npugraph_ex.scope.super_kernel('1', "2"):
    #                 mm_result1 = torch.add(in3, in4)
    #                 # stream switch scope need to insert event wait
    #                 with npugraph_ex.scope.npu_stream_switch('2', 3):
    #                     mm_result2 = torch.mm(in3, in4)
    #             # limit core num scope no need to insert event wait
    #             with npugraph_ex.scope.limit_core_num(1, 2):
    #                 mm_result3 = torch.add(in3, in4)
    #             return add_result, mm_result1, mm_result2, mm_result3

    #     def check_graph(concrete_graph):
    #         event_record = 0
    #         for node in concrete_graph.fx_graph.graph.nodes:
    #             if str(node.target) == "aten.mm.default":
    #                 assert str(node.prev.target) == "air.tagged_event_wait.default"
    #             if str(node.target) == "air.tagged_event_record.default":
    #                 event_record += 1
    #         assert event_record == 2, f"expect event record count is 2, but got {event_record}"

    #     def decorator(call):
    #         def wrapper(*args, **kwargs):
    #             assert len(args) >= 3
    #             check_graph(args[0])
    #             return tuple([args[0], args[1], args[2], args[3]])

    #         return wrapper

    #     AclConcreteGraph.__call__ = decorator(AclConcreteGraph.__call__)

    #     model = Model()
    #     opt_model = torch.compile(model, backend="npugraph_ex", options=options, fullgraph=True, dynamic=False)
    #     x = torch.randn([3, 3])
    #     y = torch.randn([3, 3])
    #     z = torch.randn([3, 3])
    #     w = torch.randn([3, 3])
    #     with capture_logger() as stdout:
    #         try:
    #             opt_model(x, y, z, w)
    #         except Exception:
    #             pass
    #     self.assertTrue("current_stream = torchair_st_stub_aclgraph_utils_current_stream()" in stdout.getvalue())

    # def test_npu_stream_switch_with_super_kernel_scope_with_nest_scope(self):
    #     from npugraph_ex._acl_concrete_graph.fx2acl_converter import AclConcreteGraph
    #     options = {"clone_input": False, "input_inplace_pass": True}

    #     class Model(torch.nn.Module):
    #         def __init__(self):
    #             super().__init__()

    #         def forward(self, in1, in2, in3, in4):
    #             add_result = torch.add(in1, in2)
    #             # superkernel scope no need to insert event wait
    #             with npugraph_ex.scope.super_kernel('1', "2"):
    #                 mm_result1 = torch.add(in3, in4)
    #                 # stream switch scope need to insert event wait
    #                 with npugraph_ex.scope.npu_stream_switch('2', 3):
    #                     mm_result2 = torch.mm(in3, in4)
    #                     # limit core num scope no need to insert event wait
    #                     with npugraph_ex.scope.limit_core_num(1, 2):
    #                         mm_result3 = torch.add(in3, in4)
    #                         with npugraph_ex.scope.super_kernel('1', "2"):
    #                             mm_result4 = torch.add(in3, in4)
    #             return add_result, mm_result1, mm_result2, mm_result3, mm_result4

    #     def check_graph(concrete_graph):
    #         event_record = 0
    #         for node in concrete_graph.fx_graph.graph.nodes:
    #             if str(node.target) == "aten.mm.default":
    #                 assert str(node.prev.target) == "air.tagged_event_wait.default"
    #             if str(node.target) == "air.tagged_event_record.default":
    #                 event_record += 1
    #         assert event_record == 2, f"expect event record count is 2, but got {event_record}"

    #     def decorator(call):
    #         def wrapper(*args, **kwargs):
    #             assert len(args) >= 3
    #             check_graph(args[0])
    #             return tuple([args[0], args[1], args[2], args[3], args[4]])

    #         return wrapper

    #     AclConcreteGraph.__call__ = decorator(AclConcreteGraph.__call__)

    #     model = Model()
    #     opt_model = torch.compile(model, backend="npugraph_ex", options=options, fullgraph=True, dynamic=False)
    #     x = torch.randn([3, 3])
    #     y = torch.randn([3, 3])
    #     z = torch.randn([3, 3])
    #     w = torch.randn([3, 3])
    #     with capture_logger() as stdout:
    #         try:
    #             opt_model(x, y, z, w)
    #         except Exception:
    #             pass
    #     self.assertTrue("current_stream = torchair_st_stub_aclgraph_utils_current_stream()" in stdout.getvalue())

    # def test_npu_stream_switch_no_support_npu_wait_tensor_with_reduce_over_head(self):
    #     class Model(torch.nn.Module):
    #         def __init__(self):
    #             super().__init__()

    #         def forward(self, in1, in2, in3, in4):
    #             add_result = torch.add(in1, in2)
    #             with npugraph_ex.scope.npu_stream_switch('1', 3):
    #                 npugraph_ex.scope.npu_wait_tensor(in4, add_result)
    #                 mm_result1 = torch.mm(in3, in4)
    #                 with npugraph_ex.scope.npu_stream_switch('2', 3):
    #                     npugraph_ex.scope.npu_wait_tensor(in3, add_result)
    #                     mm_result2 = torch.mm(in3, in4)
    #             return add_result, mm_result1, mm_result2

    #     model = Model()
    #     options = {"clone_input": False, "inplace_pass": True}
    #     model = torch.compile(model, backend="npugraph_ex", options=options, dynamic=False)
    #     in1 = torch.randn(2, 2)
    #     in2 = torch.randn(2, 2)
    #     in3 = torch.randn(2, 2)
    #     in4 = torch.randn(2, 2)
    #     try:
    #         model(in1, in2, in3, in4)
    #     except Exception as e:
    #         assert str(e).__contains__("torch.ops.air.wait_tensor kernel_impl is not implemented! "
    #                                    "if you are using torch.compile")

    # def test_record_stream_with_reduce_over_head(self):

    #     class StubTensor:
    #         def record_stream(self, stream):
    #             return

    #     origin = torch.Tensor.record_stream
    #     torch.Tensor.record_stream = StubTensor.record_stream

    #     def func():
    #         A = torch.ones([100, 100])
    #         mm_input = torch.randn(3200, 32000)
    #         with npugraph_ex.scope.npu_stream_switch('second_stream', 3):
    #             for _ in range(10):  # 延长secend stream执行时间，使得A.add(1)晚于主流C.add_(2)计算
    #                 out = mm_input * mm_input
    #             B = A.add(1)
    #             # A在secend_stream参与计算，同时主流对A所在内存进行释放，此时，需要插入record_stream延长A所在内存的生命周期，
    #             # 避免被提前释放, 导致出现A在secend stream计算时数据错误改写的问题
    #             npugraph_ex.ops.npu_record_tagged_stream(A, 'second_stream')
    #         del A # 在主流上释放A内存，如果在second_stream流上没有插入record_stream，则可能导致A内存被提前释放，
    #               # 而正好C又恰好申请到了A相同的内存地址，如果C.add_(2)在B = A.Add(1)之前执行完，则B的结果将是错误的
    #         C = torch.ones([100, 100])
    #         C.add_(2)
    #         return B, C

    #     options = {"inplace_pass": True}
    #     model = torch.compile(model, backend="npugraph_ex", options=options, dynamic=False)

    #     with self.assertLogs(logger, level="DEBUG") as cm, torch.no_grad():
    #         model()

    #     self.assertTrue(
    #         any("call_function[target=torch.ops.air.record_tagged_stream.default]" in log for log in cm.output),
    #         f"Expected DEBUG log 'call_function[target=torch.ops.air.record_tagged_stream.default]' in logs: {cm.output}"
    #     )
    #     torch.Tensor.record_stream = origin

    # @unittest.skipIf(torch.__version__ < "2.5", "reinplace is unsupported when torch < 2.5")
    # def test_reinplace_pass_disblabled_with_multi_stream(self):
    #     class Model(torch.nn.Module):
    #         def __init__(self):
    #             super().__init__()

    #         def forward(self, x, y):
    #             a = x.clone()
    #             b = a.add(1)
    #             with npugraph_ex.scope.npu_stream_switch('1', 3):
    #                 y.mul_(2)
    #             return b, y

    #     model = Model()
    #     options = {"clone_input": False}
    #     model = torch.compile(model, backend="npugraph_ex", options=options, dynamic=False)
    #     x = torch.randn([8, 8])
    #     y = torch.randn([8, 8])
    #     with self.assertLogs(logger, level="DEBUG") as cm, torch.no_grad():
    #         model(x, y)

    #     self.assertFalse(
    #         any("call_function[target=torch.ops.aten.add_.Tensor]" in log for log in cm.output),
    #         f"Expected DEBUG log 'call_function[target=torch.ops.aten.add_.Tensor]' in logs: {cm.output}"
    #     )

    #     self.assertTrue(
    #         any("call_function[target=torch.ops.aten.mul_.Tensor]" in log for log in cm.output),
    #         f"Expected DEBUG log 'call_function[target=torch.ops.aten.mul_.Tensor]' in logs: {cm.output}"
    #     )

    # def test_npu_multi_stream_with_multi_graph(self):
    #     from npugraph_ex._acl_concrete_graph.fx2acl_converter import AclConcreteGraph
    #     options = {"clone_input": False, "input_inplace_pass": True}
    #     ext_event1 = npugraph_ex.ops.npu_create_tagged_event(tag="666666")
    #     ext_event2 = npugraph_ex.ops.npu_create_tagged_event(tag="777777")

    #     class Model(torch.nn.Module):
    #         def __init__(self):
    #             super().__init__()

    #         def forward(self, in1, in2, in3, in4, is_pr):
    #             add_result = torch.add(in1, in2)
    #             npugraph_ex.ops.npu_tagged_event_record(ext_event1)
    #             npugraph_ex.ops.npu_tagged_event_record(ext_event2)
    #             mm_result2 = add_result
    #             with npugraph_ex.scope.npu_stream_switch('1', 3):
    #                 npugraph_ex.ops.npu_tagged_event_wait(ext_event1)
    #                 mm_result1 = torch.mm(in3, in4)
    #                 if is_pr:
    #                     with npugraph_ex.scope.npu_stream_switch('2', 3):
    #                         npugraph_ex.ops.npu_tagged_event_wait(ext_event2)
    #                         mm_result2 = torch.mm(in3, in4)
    #             return add_result, mm_result1, mm_result2

    #     model = Model()
    #     opt_model = torch.compile(model, backend="npugraph_ex", options=options, fullgraph=True, dynamic=False)
    #     x = torch.randn([3, 3])
    #     y = torch.randn([3, 3])
    #     z = torch.randn([3, 3])
    #     w = torch.randn([3, 3])
    #     from npugraph_ex._acl_concrete_graph.graph_pass import _GLOBAL_SCOPE_TAG_TO_EVENT
    #     from npugraph_ex.scope._scope_attr import _GLOBAL_TAG_TO_STREAM
    #     opt_model(x, y, z, w, True)
    #     len_of_tagged_event_1 = len(_GLOBAL_SCOPE_TAG_TO_EVENT)
    #     len_of_stream_1 = len(_GLOBAL_TAG_TO_STREAM)
    #     opt_model(x, y, z, w, False)
    #     len_of_tagged_event_2 = len(_GLOBAL_SCOPE_TAG_TO_EVENT)
    #     len_of_stream_2 = len(_GLOBAL_TAG_TO_STREAM)
    #     opt_model(x, y, z, w, True)
    #     len_of_tagged_event_3 = len(_GLOBAL_SCOPE_TAG_TO_EVENT)
    #     len_of_stream_3 = len(_GLOBAL_TAG_TO_STREAM)
    #     assert len_of_tagged_event_2 == len_of_tagged_event_3
    #     assert len_of_stream_2 == len_of_stream_3
    # def test_npu_stream_record_wait_with_wait(self):
    #     class Model(torch.nn.Module):
    #         def __init__(self):
    #             super().__init__()

    #         def forward(self, x):
    #             mm = torch.mm(x, x)
    #             with npugraph_ex.scope.npu_stream_switch('1', 3):
    #                 npugraph_ex.ops.wait([mm])
    #                 abs1 = torch.abs(mm)
    #                 add1 = torch.add(abs1, 1)
    #             with npugraph_ex.scope.npu_stream_switch('2', 3):
    #                 npugraph_ex.ops.wait([mm, abs1])
    #                 sub = torch.sub(add1, mm)
    #             return sub

    #     options = {"input_inplace_pass": True, "clone_input": False}
    #     model = Model()
    #     opt_model = torch.compile(model, backend="npugraph_ex", options=options, dynamic=False)
    #     x = torch.randn([3, 3])
    #     with self.assertLogs(logger, level="DEBUG") as cm:
    #         opt_model(x)

    #     self.assertTrue(
    #         any("record_default = torch.ops.air.record.default()"
    #                 in log for log in cm.output),
    #     f"Expected DEBUG log 'record_default = torch.ops.air.record.default()' in logs: {cm.output}")
    #     self.assertTrue(
    #         any("wait = torch.ops.air.wait.default([record_default])"
    #                 in log for log in cm.output),
    #     f"Expected DEBUG log 'wait = torch.ops.air.wait.default([record_default])' in logs: {cm.output}")
    #     self.assertTrue(
    #         any("End insert record node in graph"
    #                 in log for log in cm.output),
    #     f"Expected DEBUG log 'End insert record node in graph' in logs: {cm.output}")
    #     self.assertTrue(
    #         any("torch.ops.air.tagged_event_record.default("
    #             in log for log in cm.output),
    #         f"Expected DEBUG log 'Record successfully,stream:' in logs: {cm.output}")
    #     self.assertTrue(
    #         any("torch.ops.air.tagged_event_wait.default("
    #             in log for log in cm.output),
    #         f"Expected DEBUG log 'Wait successfully,stream:' in logs: {cm.output}")
    
    # def test_npu_stream_record_wait_with_record(self):
    #     class Model(torch.nn.Module):
    #         def __init__(self):
    #             super().__init__()

    #         def forward(self, x):
    #             mm = torch.mm(x, x)
    #             result1 = npugraph_ex.ops.record()
    #             with npugraph_ex.scope.npu_stream_switch('1', 3):
    #                 npugraph_ex.ops.wait([result1])
    #                 abs1 = torch.abs(mm)
    #                 result2 = npugraph_ex.ops.record()
    #             with npugraph_ex.scope.npu_stream_switch('2', 3):
    #                 npugraph_ex.ops.wait([result2])
    #                 add1 = torch.add(abs1, 1)
    #                 result3 = npugraph_ex.ops.record()
    #             with npugraph_ex.scope.npu_stream_switch('3', 3):
    #                 npugraph_ex.ops.wait([result2, result3])
    #                 sub = torch.sub(abs1, add1)
    #             return sub

    #     options = {"clone_input": False,"input_inplace_pass": True}
    #     model = Model()
    #     opt_model = torch.compile(model, backend="npugraph_ex", options=options, dynamic=False)
    #     x = torch.randn([3, 3])
    #     with self.assertLogs(logger, level="DEBUG") as cm:
    #         opt_model(x)

    #     self.assertTrue(
    #         any("record = torch.ops.air.record.default()"
    #                 in log for log in cm.output),
    #     f"Expected DEBUG log 'record = torch.ops.air.record.default()' in logs: {cm.output}")
    #     self.assertTrue(
    #         any("wait = torch.ops.air.wait.default([record])"
    #                 in log for log in cm.output),
    #     f"Expected DEBUG log 'wait = torch.ops.air.wait.default([record])' in logs: {cm.output}")
    #     self.assertTrue(
    #         any("End insert record node in graph"
    #                 in log for log in cm.output),
    #     f"Expected DEBUG log 'End insert record node in graph' in logs: {cm.output}")
    #     self.assertTrue(
    #         any("torch.ops.air.tagged_event_record.default("
    #                 in log for log in cm.output),
    #     f"Expected DEBUG log 'Record successfully,stream:' in logs: {cm.output}")
    #     self.assertTrue(
    #         any("torch.ops.air.tagged_event_wait.default("
    #                 in log for log in cm.output),
    #     f"Expected DEBUG log 'Wait successfully,stream:' in logs: {cm.output}")

    # def test_npu_stream_record_wait_with_record_wait(self):
    #     class Model(torch.nn.Module):
    #         def __init__(self):
    #             super().__init__()

    #         def forward(self, x):
    #             mm = torch.mm(x, x)
    #             result1 = npugraph_ex.ops.record()
    #             with npugraph_ex.scope.npu_stream_switch('1', 3):
    #                 npugraph_ex.ops.wait([result1])
    #                 abs1 = torch.abs(mm)
    #             with npugraph_ex.scope.npu_stream_switch('2', 3):
    #                 npugraph_ex.ops.wait([abs1])
    #                 add1 = torch.add(abs1, 1)
    #                 result3 = npugraph_ex.ops.record()
    #             with npugraph_ex.scope.npu_stream_switch('3', 3):
    #                 npugraph_ex.ops.wait([abs1, result3])
    #                 sub = torch.sub(abs1, add1)
    #             return sub

    #     options = {"clone_input": False, "input_inplace_pass": True}
    #     model = Model()
    #     opt_model = torch.compile(model, backend="npugraph_ex", options=options, dynamic=False)
    #     x = torch.randn([3, 3])
    #     with self.assertLogs(logger, level="DEBUG") as cm:
    #         opt_model(x)

    #     self.assertTrue(
    #         any("record_default = torch.ops.air.record.default()"
    #                 in log for log in cm.output),
    #     f"Expected DEBUG log 'record_default = torch.ops.air.record.default()' in logs: {cm.output}")
    #     self.assertTrue(
    #         any("wait_1 = torch.ops.air.wait.default([record_default])"
    #                 in log for log in cm.output),
    #     f"Expected DEBUG log 'wait_1 = torch.ops.air.wait.default([record_default])' in logs: {cm.output}")
    #     self.assertTrue(
    #         any("End insert record node in graph"
    #                 in log for log in cm.output),
    #     f"Expected DEBUG log 'End insert record node in graph' in logs: {cm.output}")
    #     self.assertTrue(
    #         any("torch.ops.air.tagged_event_record.default("
    #                 in log for log in cm.output),
    #     f"Expected DEBUG log 'Record successfully,stream:' in logs: {cm.output}")
    #     self.assertTrue(
    #         any("torch.ops.air.tagged_event_wait.default("
    #                 in log for log in cm.output),
    #     f"Expected DEBUG log 'Wait successfully,stream:' in logs: {cm.output}")

    # def test_limit_core_num_in_aclgraph(self):
    #     from npugraph_ex._acl_concrete_graph.fx2acl_converter import AclConcreteGraph
    #     options = {
    #         "clone_input": False,
    #         "input_inplace_pass": True
    #     }

    #     class Model1(torch.nn.Module):
    #         def __init__(self):
    #             super().__init__()

    #         def forward(self, in1, in2, in3, in4):
    #             add_result = torch.add(in1, in2)
    #             with npugraph_ex.scope.limit_core_num(2, 4):
    #                 mm_result1 = torch.mm(in3, in4)
    #                 with npugraph_ex.scope.limit_core_num(12, 24):
    #                     mm_result2 = torch.mm(in3, in4)
    #             return add_result, mm_result1, mm_result2

    #     class Model2(torch.nn.Module):
    #         def __init__(self):
    #             super().__init__()

    #         def forward(self, in1, in2, in3, in4):
    #             add_result = torch.add(in1, in2)
    #             with npugraph_ex.scope.limit_core_num(2, 4):
    #                 mm_result1 = torch.mm(in3, in4)
    #                 with npugraph_ex.scope.npu_stream_switch('1', 3):
    #                     mm_result2 = torch.mm(in3, in4)
    #             return add_result, mm_result1, mm_result2

    #     class Model3(torch.nn.Module):
    #         def __init__(self):
    #             super().__init__()

    #         def forward(self, in1, in2, in3, in4):
    #             add_result = torch.add(in1, in2)
    #             with npugraph_ex.scope.limit_core_num(2, 4):
    #                 mm_result1 = torch.mm(in3, in4)
    #                 with npugraph_ex.scope.super_kernel('1', '2'):
    #                     mm_result2 = torch.mm(in3, in4)
    #             return add_result, mm_result1, mm_result2

    #     def check_graph(concrete_graph):
    #         scope_enter_count = 0
    #         set_stream_count = 0
    #         get_stream_count = 0
    #         for node in concrete_graph.fx_graph.graph.nodes:
    #             if str(node.target) == "air.scope_enter.default":
    #                 scope_enter_count += 1

    #             if str(node.target) == "air.scope_exit.default":
    #                 scope_enter_count -= 1
    #             if "function get_stream_limit" in str(node.target):
    #                 assert "function current_stream" in str(node.prev.target)
    #                 assert str(node.next.target) == str(node.next.next.target)
    #                 assert "function set_stream_limit" in str(node.next.next.next.target)
    #                 get_stream_count += 1
    #             if "function set_stream_limit" in str(node.target):
    #                 set_stream_count += 1

    #         assert scope_enter_count == 0, f"expect scope enter should match with scope exit, but got unmatched"
    #         assert set_stream_count == 2 * get_stream_count

    #     def wrapper_call(call):
    #         def wrapper(*args, **kwargs):
    #             assert len(args) >= 3
    #             ret = call(*args, **kwargs)
    #             check_graph(args[0])
    #             return ret

    #         return wrapper

    #     AclConcreteGraph.__call__ = wrapper_call(AclConcreteGraph.__call__)

    #     x = torch.randn([3, 3])
    #     y = torch.randn([3, 3])
    #     z = torch.randn([3, 3])
    #     w = torch.randn([3, 3])

    #     model1 = Model1()
    #     model1 = torch.compile(model1, backend="npugraph_ex", options=options, fullgraph=True, dynamic=False)
    #     with capture_logger() as stdout:
    #         try:
    #             model1(x, y, z, w)
    #         except Exception:
    #             pass
    #     self.assertTrue("current_stream = torchair_st_stub_aclgraph_utils_current_stream()" in stdout.getvalue())
    #     self.assertTrue("Codegen for graph" in stdout.getvalue())
        
    #     model2 = Model2()
    #     model2 = torch.compile(model2, backend="npugraph_ex", options=options, fullgraph=True, dynamic=False)
    #     with capture_logger() as stdout:
    #         try:
    #             model2(x, y, z, w)
    #         except Exception:
    #             pass
    #     self.assertTrue("current_stream = torchair_st_stub_aclgraph_utils_current_stream()" in stdout.getvalue())
    #     self.assertTrue("Codegen for graph" in stdout.getvalue())
        
    #     model3 = Model3()
    #     model3 = torch.compile(model3, backend="npugraph_ex", options=options, fullgraph=True, dynamic=False)
    #     with capture_logger() as stdout:
    #         try:
    #             model3(x, y, z, w)
    #         except Exception:
    #             pass
    #     self.assertTrue("current_stream = torchair_st_stub_aclgraph_utils_current_stream()" in stdout.getvalue())
    #     self.assertTrue("Codegen for graph" in stdout.getvalue())

    # def test_force_eager_with_multi_stream_and_static_kernel(self):
    #     tagged_event1 = npugraph_ex.ops.npu_create_tagged_event(tag="event1")
    #     tagged_event2 = npugraph_ex.ops.npu_create_tagged_event(tag="event2")

    #     class StubTensor:
    #         def record_stream(self, stream):
    #             return 

    #     origin = torch.Tensor.record_stream
    #     torch.Tensor.record_stream = StubTensor.record_stream

    #     class Model(torch.nn.Module):
    #         def __init__(self):
    #             super().__init__()
            
    #         def forward(self, in1, in2, in3, in4):
    #             add_result = torch.add(in1, in2)
    #             npugraph_ex.ops.npu_tagged_event_record(tagged_event1)
    #             with npugraph_ex.scope.npu_stream_switch('1'):
    #                 npugraph_ex.ops.npu_tagged_event_wait(tagged_event1)
    #                 mm_result = torch.mm(in3, in4)
    #                 npugraph_ex.ops.npu_tagged_event_record(tagged_event2)
    #                 B = in3 + in4
    #                 npugraph_ex.ops.npu_record_tagged_stream(B, '1')
    #             mm1 = torch.mm(in3, in4)
    #             del B
    #             C = torch.ones(1000, 1000, dtype = torch.float16)
    #             C.add_(2)
    #             with npugraph_ex.scope.npu_stream_switch('2'):
    #                 npugraph_ex.ops.npu_tagged_event_wait(tagged_event2)
    #                 add2 = torch.add(in3, in4)
    #             return add_result, mm_result, mm1, add2, C
        
    #     model = Model()
    #     options = {
    #         "static_kernel_compile": True,
    #         "force_eager": True
    #     }

    #     model = torch.compile(model, backend="npugraph_ex", dynamic=False, fullgraph=True, options=options)
    #     in1 = torch.randn(1000, 1000, dtype = torch.float16)
    #     in2 = torch.randn(1000, 1000, dtype = torch.float16)
    #     in3 = torch.randn(1000, 1000, dtype = torch.float16)
    #     in4 = torch.randn(1000, 1000, dtype = torch.float16)
    #     with capture_logger() as stdout:
    #         try:
    #             result = model(in1, in2, in3, in4)
    #         except Exception:
    #             pass
        
    #     expected_pattern = re.compile(
    #         r'def forward\(\*args,\s*node_info=\[\],\s*is_capturing:\s*bool\s*=\s*False\):'
    #         r'.*?'
    #         r'arg0_1,\s*arg1_1,\s*arg2_1,\s*arg3_1\s*=\s*args'
    #         r'.*?'
    #         r'global\s+_GLOBAL_USER_TAG_TO_STREAM'
    #         r'.*?'
    #         r'with torch\.npu\.stream\(_GLOBAL_USER_TAG_TO_STREAM\[\'1\'\]\):'
    #         r'.*?'
    #         r'ones = torch\.ops\.aten\.ones.*?\(.*?device\(type=\'cpu\'\).*?\)'
    #         r'.*?'
    #         r'with torch\.npu\.stream\(_GLOBAL_USER_TAG_TO_STREAM\[\'2\'\]\):'
    #         r'.*?'
    #         r'return\s+\(add,\s+mm,\s+mm_1,\s+add_3,\s+add_2\)',
    #         re.DOTALL
    #     )
    #     self.assertIsNotNone(expected_pattern.search(stdout.getvalue()))
    
    # def test_force_eager_with_multi_stream(self):

    #     class Model(torch.nn.Module):
    #         def __init__(self):
    #             super().__init__()
            
    #         def forward(self, in1, in2, in3, in4):
    #             add_result = torch.add(in1, in2)
    #             with npugraph_ex.scope.npu_stream_switch('2', 3):
    #                 npugraph_ex.scope.npu_wait_tensor(in4, add_result)
    #                 mm_result1 = torch.mm(in3, in4)
    #                 with npugraph_ex.scope.npu_stream_switch('3', 3):
    #                     npugraph_ex.scope.npu_wait_tensor(in3, add_result)
    #                     mm_result2 = torch.mm(in3, in4)
    #             return add_result, mm_result1, mm_result2
        
    #     model = Model()
    #     model = torch.compile(model, backend="npugraph_ex", dynamic=False, fullgraph=True, options={"force_eager": True})
    #     in1 = torch.randn(1000, 1000, dtype = torch.float16)
    #     in2 = torch.randn(1000, 1000, dtype = torch.float16)
    #     in3 = torch.randn(1000, 1000, dtype = torch.float16)
    #     in4 = torch.randn(1000, 1000, dtype = torch.float16)
    #     with capture_logger() as stdout:
    #         try:
    #             result = model(in1, in2, in3, in4)
    #         except Exception:
    #             pass
        
    #     expected_pattern = re.compile(
    #         r'def forward\(\*args,\s*node_info=\[\],\s*is_capturing:\s*bool\s*=\s*False\):'
    #         r'.*?'
    #         r'arg0_1,\s*arg1_1,\s*arg2_1,\s*arg3_1\s*=\s*args'
    #         r'.*?'
    #         r'global\s+_GLOBAL_USER_TAG_TO_STREAM'
    #         r'.*?'
    #         r'with torch\.npu\.stream\(_GLOBAL_USER_TAG_TO_STREAM\[\'2\'\]\):'
    #         r'.*?'
    #         r'with torch\.npu\.stream\(_GLOBAL_USER_TAG_TO_STREAM\[\'3\'\]\):'
    #         r'.*?'
    #         r'return\s+\(add,\s+mm,\s+mm_1\)',
    #         re.DOTALL
    #     )
    #     self.assertIsNotNone(expected_pattern.search(stdout.getvalue()))

    # def test_eager_with_multi_stream_event(self):
    #     class Model(torch.nn.Module):
    #         def __init__(self):
    #             super().__init__()
    #             self.stream1 = torch.npu.Stream()
    #             self.stream2 = torch.npu.Stream()
    #             self.ext_event = npugraph_ex.ops.npu_create_tagged_event(tag="33")

    #         def forward(self, x):
    #             def branch1(xx):
    #                 y = xx + 1
    #                 y = y * y
    #                 y = y @ y
    #                 npugraph_ex.ops.npu_tagged_event_record(self.ext_event)
    #                 return y

    #             def branch2(xx):
    #                 npugraph_ex.ops.npu_tagged_event_wait(self.ext_event)
    #                 y = xx - 1
    #                 y = y @ y
    #                 return y

    #             with torch.npu.stream(self.stream1):
    #                 out1 = branch1(x)
    #             with torch.npu.stream(self.stream2):
    #                 out2 = branch2(x)
    #             return out1, out2

    #     model = Model()
    #     x = torch.randn([3, 3])
    #     for _ in range(2):
    #         model(x)

    # todo ge图用例，需要删除
    # def test_ge_with_multi_stream_event(self):
    #     from npugraph_ex._ge_concrete_graph.fx2ge_converter import GeConcreteGraph

    #     class Model(torch.nn.Module):
    #         def __init__(self):
    #             super().__init__()
    #             self.ext_event = npugraph_ex.ops.npu_create_tagged_event(tag="44")

    #         def forward(self, xx):
    #             y = xx + xx
    #             y = y @ y
    #             y = y * y
    #             y = y + y
    #             npugraph_ex.ops.npu_tagged_event_record(self.ext_event)
    #             npugraph_ex.ops.npu_tagged_event_wait(self.ext_event)
    #             return y

    #     def check_graph(concrete_graph):
    #         # fx graph has npu_tagged_event_record\npu_tagged_event_wait\npu_tagged_event_reset while ge graph does not
    #         # ge graph has netoutput, but fx_graph does not have
    #         # so len(concrete_graph.graph.op) == 7, len(concrete_graph.fx_graph.graph.nodes) == 9
    #         assert len(concrete_graph.graph.op) == 7, f"expect op count is 9, but got {len(concrete_graph.graph.op)}"
    #         assert len(concrete_graph.fx_graph.graph.nodes) == 9, \
    #             f"expect node count is 9, but got {len(concrete_graph.fx_graph.graph.nodes)}"
    #         return

    #     def decorator(call):
    #         def wrapper(*args, **kwargs):
    #             assert len(args) > 1
    #             check_graph(args[0])
    #             return tuple([args[1]])

    #         return wrapper

    #     GeConcreteGraph.__call__ = decorator(GeConcreteGraph.__call__)

    #     model = Model()
    #     opt_model = torch.compile(model, backend="npugraph_ex", fullgraph=True, dynamic=False)
    #     x = torch.randn([3, 3])
    #     for _ in range(2):
    #         try:
    #             opt_model(x)
    #         except Exception as e:
    #             assert str(e).__contains__("torch.ops.air.tagged_event_record.default ge_converter is not implemented")

if __name__ == '__main__':
    unittest.main()