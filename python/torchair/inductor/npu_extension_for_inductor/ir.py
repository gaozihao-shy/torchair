from torch._inductor.virtualized import V


def Abs(x):
    graph = V.kernel.graph
    name = graph.uname("Abs")
    graph.buffer.writeline(f"{name} = ascir.ops.Abs('{name}')")
    graph.buffer.writeline(f"{name}.x = {x}")
    return f"{name}.y"


def Data(name, input=None, sizes=()):
    graph = V.kernel.graph
    graph.buffer.writeline(f"{name} = ascir.ops.Data('{name}')")
    graph.buffer.writeline(f"{name}.y.size = [{', '.join(sizes)}]")
    if input:
        graph.buffer.writeline(f"{name}.x = {input}")
    return f"{name}.y"


def Load(data):
    graph = V.kernel.graph
    name = graph.uname("Load")
    graph.buffer.writeline(f"{name} = ascir.ops.Load('{name}')")
    graph.buffer.writeline(f"{name}.x = {data}")
    return f"{name}.y"


def Store(value):
    graph = V.kernel.graph
    name = graph.uname("Store")
    graph.buffer.writeline(f"{name} = ascir.ops.Store('{name}')")
    graph.buffer.writeline(f"{name}.x = {value}")
    return f"{name}.y"
