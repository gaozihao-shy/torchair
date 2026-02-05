import torch
import torchair
from torchair.ops import *


def patch_dynamo_stream_event():

    """
    给TensorVariable patch record_stream函数，使得dynamo trace阶段将其记录为torchair.ops.record_stream这个空函数，
    后续再通过pass替换成tagged_record_stream
    """
    def method_record_stream(self, s):
        tx = torch._dynamo.symbolic_convert.InstructionTranslator.current_tx()
        return torch._dynamo.variables.TorchInGraphFunctionVariable(
            torchair.ops.record_stream
        ).call_function(tx, [self, s], {})

    torch._dynamo.variables.tensor.TensorVariable.method_record_stream = method_record_stream

    """
    patch UserDefinedClassVariable，使torch.npu.Stream、torch.npu.Event能被dynamo trace到图上
    """
    def wrap_in_graph_classes(func):
        def wrapper(*args, **kwargs):
            out = func()
            out.update(
                {
                    torch.npu.Stream,
                    torch.npu.Event,
                }
            )
            return out

        return wrapper

    torch._dynamo.variables.user_defined.UserDefinedClassVariable._in_graph_classes = wrap_in_graph_classes(
        torch._dynamo.variables.user_defined.UserDefinedClassVariable._in_graph_classes)

    """
    patch VariableBuilder，使图外创建的torch.npu.event和torch.event达成相同的逻辑，
    被trace成torch._dynamo.utils.get_user_object_from_id这个函数
    """
    def warp_variable_builder(func):
        def wrapper(self, value):
            if isinstance(value, torch.npu.Event):
                self.install_guards(torch._dynamo.guards.GuardBuilder.ID_MATCH)
                torch._dynamo.utils.store_user_object_weakref(value)
                event_proxy = self.tx.output.create_proxy(
                    "call_function",
                    torch._dynamo.utils.get_user_object_from_id,
                    (id(value),),
                    {},
                )
                torch._dynamo.utils.set_example_value(event_proxy.node, value)
                out = torch._dynamo.variables.ctx_manager.EventVariable(
                    event_proxy,
                    value,
                    source=self.source,
                )
                return out
            return func(self, value)

        return wrapper

    torch._dynamo.variables.builder.VariableBuilder._wrap = warp_variable_builder(
        torch._dynamo.variables.builder.VariableBuilder._wrap)

    """
    由于patch后torch.npu.Event被dynamo处理为EventVariable，而tagged_event逻辑里通过全局字典存放event对象时用到id(event)，
    所以这里给EventVariable patch一下id()的实现
    """
    def wrap_call_id(func):
        def wrapper(self, tx, *args):
            if torch._dynamo.variables.builtin.istype(args[0], torch._dynamo.variables.ctx_manager.EventVariable):
                return torch._dynamo.variables.ConstantVariable.create(id(args[0].value))
            return func(self, tx, *args)

        return wrapper

    torch._dynamo.variables.builtin.BuiltinVariable.call_id = wrap_call_id(
        torch._dynamo.variables.builtin.BuiltinVariable.call_id)