import functools
import itertools
from collections import defaultdict
from typing import List, Iterable, Dict
from sympy import symbols, simplify

import sympy

import torch  # noqa

from torch._inductor.codegen.wrapper import WrapperCodeGen
from torch._inductor.ir import LoopBody
from torch._inductor.scheduler import BaseSchedulerNode, BaseScheduling, SchedulerNode
from torch._inductor.virtualized import V
from torch._inductor.codegen.common import (
    IndentedBuffer,
    SizeArg, Kernel, OpOverrides,
)


class NPUOverrides(OpOverrides):
    """Map element-wise ops to NPU Triton backend"""

    def __getattr__(self, item):
        return getattr(V.kernel.graph, item)

    @staticmethod
    def abs(x):
        return V.kernel.graph.Abs(x)


class AscSymbol:
    def __init__(self, s):
        self.s = [s] if isinstance(s, str) else s

    def __mul__(self, other):
        if isinstance(other, AscSymbol):
            return AscSymbol(self.s + other.s)
        return AscSymbol(self.s + [other])

    def __pow__(self, power, modulo=None):
        return AscSymbol(self.s * power)

    def __str__(self):
        multipliers = [f"{s}" for s in self.s]
        return f"ascir.SizeExpr([{','.join(multipliers)}])"


class AscExpr:
    def __init__(self, expr: sympy.Expr):
        self.expr = expr
        vals = dict([(str(symbol), AscSymbol(str(symbol))) for symbol in self.expr.free_symbols])
        self.asc_expr = eval(str(self.expr), vals)
        if not isinstance(self.asc_expr, AscSymbol):
            self.asc_expr = AscSymbol(str(self.asc_expr))

    def __str__(self):
        return str(self.asc_expr)


class Loop:
    def __init__(self):
        self.axis: List[sympy.Symbol] = []
        self.stride: List[sympy.Expr] = []
        self.size: List[sympy.Expr] = []
        self.offset: sympy.Expr = sympy.Symbol("0")

    @property
    def asc_offset(self):
        return f"[{AscExpr(self.offset)}]"

    @property
    def asc_axis(self):
        axis = ', '.join([f"{s.name}" for s in self.axis])
        return f"[{axis}]"

    @property
    def asc_stride(self):
        return f"[{', '.join([str(AscExpr(exp)) for exp in self.stride])}]"

    @property
    def asc_size(self):
        return f"[{', '.join([str(AscExpr(exp)) for exp in self.size])}]"


class ASCGraph:
    IR = 'ascir'

    def __init__(self, buffer: IndentedBuffer, name="graph"):
        super().__init__()
        self.buffer = buffer
        self._name = name
        self._op_num: Dict[str:int] = defaultdict(lambda: 0)
        self.size_vars = set()

    def uname(self, type="op"):
        num = self._op_num[type]
        name = f"{type}{'' if num == 0 else num}"
        self._op_num[type] += 1
        return name

    def input(self, name, *, sizes):
        self.buffer.writeline(f"{name} = ascir.ops.Data('{name}')")
        self.buffer.writeline(f"{name}.size = [{', '.join(sizes)}]")
        self.buffer.writeline(f"graph_inputs.add({name})")
        return name

    def output(self, name, *, sizes):
        self.buffer.writeline(f"{name} = ascir.ops.Data('{name}')")
        self.buffer.writeline(f"{name}.size = [{', '.join(sizes)}]")
        self.buffer.writeline(f"graph_outputs.add({name})")
        return name

    def load(self, data, loop: Loop):
        name = self.uname("load")
        self.buffer.writeline(f"{name} = ascir.ops.Load('{name}')")
        self.buffer.writeline(f"{name}.x = {data}")
        self.assemble_buf_desc(f"{name}.y", loop)
        return name

    def store(self, output, value, loop: Loop):
        name = self.uname("store")
        self.buffer.writeline(f"{name} = ascir.ops.Store('{name}')")
        self.buffer.writeline(f"{name}.x = {value}")
        self.assemble_buf_desc(f"{name}.y", loop)
        self.buffer.writeline(f"{output}.x = {name}")
        return name

    def size(self, name):
        self.size_vars.add(name)
        self.buffer.writeline(f'{name} = ascir.create_size("{name}")')
        self.buffer.writeline(f'graph_sizes.add({name})')

    def axis(self, name, range_expr):
        self.buffer.writeline(f'{name} = ascir.create_axis("{name}", {AscExpr(range_expr)})')
        self.buffer.writeline(f'graph_axis.add({name})')

    def assemble_buf_desc(self, buf: str, desc: Loop):
        self.buffer.writeline(f"{buf}.axis = {desc.asc_axis}")
        self.buffer.writeline(f"{buf}.stride = {desc.asc_stride}")
        self.buffer.writeline(f"{buf}.size = {desc.asc_size}")
        self.buffer.writeline(f"{buf}.offset = {desc.asc_offset}")

    def build(self):
        graph = IndentedBuffer()
        graph.writeline("return None")  # TODO: remove this once ascir ready
        graph.splice(f"""
        import ascir
        graph = ascir.HintGraph('{self._name}')
        graph_sizes = set()
        graph_axis = set()
        graph_inputs = set()
        graph_outputs = set()
        """)
        graph.splice(self.buffer.getvalue())
        graph.splice("""
        graph.set_sizes(graph_sizes)
        graph.set_axis(graph_axis)
        graph.set_inputs(graph_inputs)
        graph.set_outputs(graph_outputs)
        return graph
        """)
        return graph

    def __getattr__(self, item):
        def default_op(*args, graph: ASCGraph, op, **kwargs):
            name = graph.uname(f"{op}")
            graph.buffer.writeline(f"{name} = ascir.ops.{op}('{name}')")
            for i, arg in enumerate(args):
                graph.buffer.writeline(f"{name}.x{'' if i == 0 else i} = {arg}")
            return name

        return functools.partial(default_op, graph=self, op=item)


class NPUKernel(Kernel):
    overrides = NPUOverrides
    _index = 0

    @classmethod
    def next_kernel_name(cls):
        name = f"npu_kernel_{cls._index}"
        cls._index += 1
        return name

    def __init__(self, *, body: LoopBody, buf_sizes):
        super().__init__()
        self.graph = ASCGraph(self.compute)
        self._buf_sizes = buf_sizes
        self._kernel = NPUKernel.next_kernel_name()
        self._size_vars = set()
        self._axis_exprs = dict()
        for axis, expr in body.var_ranges.items():
            self._size_vars.update(V.graph.sizevars.simplify(expr).free_symbols)
            self._axis_exprs[sympy.Symbol(axis.name)] = expr
        for index, expr in body.indexing_exprs.items():
            self._size_vars.update(
                [s for s in V.graph.sizevars.simplify(expr).free_symbols if not s.name.startswith('z')])
        self._size_vars = sorted(self._size_vars, key=lambda x: x.name)
        for size in self._size_vars:
            self.graph.size(size.name)
        self._axis_exprs = dict(sorted(self._axis_exprs.items(), key=lambda item: item[0].name))
        for axis, range_expr in self._axis_exprs.items():
            self.graph.axis(axis.name, range_expr)

    def _buf_size(self, buf):
        return [str(AscExpr(s)) for s in self._buf_sizes[buf]]

    def _index_to_loop(self, index: sympy.Expr):
        loop = Loop()
        loop.offset = index
        for axis, range in self._axis_exprs.items():
            loop.stride.append(index.coeff(axis))
            loop.offset = simplify(loop.offset.subs(axis, 0))
            loop.axis.append(axis)
            loop.size.append(range)
        return loop

    @property
    def kernel_name(self):
        return self._kernel

    @property
    def code(self):
        code = IndentedBuffer()
        args, _, _ = self.args.python_argdefs()
        arg_def = ', '.join(args)

        kw_args = ['sym_vals']
        kw_args_def = ', '.join(kw_args)
        kw_args_val = ', '.join([f"{v}={v}" for v in kw_args])

        code.writeline(f"def {self._kernel}_graph():")
        with code.indent():
            code.splice(self.graph.build())
        code.writeline(
            f"{self._kernel}_compiled = npu_compiler.aclnn(npu_fuser.auto_fuse({self._kernel}_graph()))")
        code.writeline(f"def {self._kernel}({arg_def}, *, {kw_args_def}):")
        with code.indent():
            code.writeline(f"{self._kernel}_compiled({arg_def}, {kw_args_val})")

        return code.getvalue()

    def load(self, name: str, index: sympy.Expr):
        self.args.input(name)
        data = self.graph.input(name, sizes=self._buf_size(name))
        loop = self._index_to_loop(index)
        load = self.graph.load(data, loop)
        return load

    def store_reduction(self, name, index, value):
        raise NotImplementedError()

    def store(self, name, index, value, mode=None):
        self.args.output(name)
        output = self.graph.output(name, sizes=self._buf_size(name))
        loop = self._index_to_loop(index)
        store = self.graph.store(output, value, loop)
        return store

    def reduction(self, dtype, src_dtype, reduction_type, value):
        raise NotImplementedError()


class NPUScheduling(BaseScheduling):
    def __init__(self, scheduler):
        super().__init__()
        self.scheduler = scheduler

    def can_fuse_vertical(self, node1: BaseSchedulerNode, node2: BaseSchedulerNode):
        return False

    def can_fuse_horizontal(self, node1: BaseSchedulerNode, node2: BaseSchedulerNode):
        return False

    def group_fn(self, sizes):
        # 这个函数是用来处理迭代大小的，例如将[s0, s1, s2]的sizes变换为[s0, s1*s2]
        return sizes

    def codegen_template(
            self, template_node: SchedulerNode, epilogue_nodes: List[SchedulerNode]
    ):
        raise NotImplementedError()

    def codegen_nodes(self, nodes: List[BaseSchedulerNode]):
        """
        Generate a kernel given a list of pre-fused nodes.
        """
        print(f"{'-' * 5} codegen_nodes {'-' * 5}")
        for i, node in enumerate(nodes):
            print(f"Node {i}: {type(node).__name__}\n{node._body.debug_str()}")

            buf_sizes = dict()
            buf_sizes[node.node.name] = node.node.layout.size
            for buf in node.read_writes.reads:
                buf_sizes[buf.name] = buf.size

            kernel = NPUKernel(body=node._body, buf_sizes=buf_sizes)

            ranges = []
            for k, _ in dict(node._body.var_ranges).items():
                ranges.append([sympy.Symbol(f"{k}")])

            with V.set_kernel_handler(kernel), kernel:
                node.codegen(ranges)

            wrapper: WrapperCodeGen = V.graph.wrapper_code
            wrapper.header.splice("\n\n")
            wrapper.header.splice(kernel.code)

            _, call_args, _ = kernel.args.python_argdefs()

            # Manual combine size vars with tensor sizes
            used_sizes = list(sorted(kernel.graph.size_vars))
            call_args.append(f"sym_vals=[{', '.join([s for s in used_sizes])}]")

            node.mark_run()
            wrapper.writeline(wrapper.wrap_kernel_call(kernel.kernel_name, call_args))

    def codegen_sync(self):
        raise NotImplementedError()

    def flush(self):
        pass

    def benchmark_fused_nodes(self, nodes):
        raise NotImplementedError()


class NpuWrapperCodeGen(WrapperCodeGen):
    def __init__(self):
        super().__init__()
        self.header.splice(
            f"""
                from npu_extension_for_inductor import compiler as npu_compiler
                from npu_extension_for_inductor import fuser as npu_fuser
            """
        )
