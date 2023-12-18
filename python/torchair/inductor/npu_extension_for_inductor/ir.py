from torch._inductor.virtualized import V


# TODO: autogen for all ascir ops
def Abs(x):
    graph = V.kernel.graph
    op = graph.add_op("Abs")
    graph.buffer.writeline(f"{op}.x = {x}")
    return f"{op}.y"


def Add(x, y):
    graph = V.kernel.graph
    op = graph.add_op("Add")
    graph.buffer.writeline(f"{op}.x1 = {x}")
    graph.buffer.writeline(f"{op}.x2 = {y}")
    return f"{op}.y"


def Data(name, input=None, sizes=()):
    graph = V.kernel.graph
    op = graph.add_op("Data", name)
    graph.buffer.writeline(f"{op}.y.size = [{', '.join(sizes)}]")
    if input:
        graph.buffer.writeline(f"{op}.x = {input}")
    return f"{op}.y"


def Load(data):
    graph = V.kernel.graph
    op = graph.add_op("Load")
    graph.buffer.writeline(f"{op}.x = {data}")
    return f"{op}.y"


def Store(value):
    graph = V.kernel.graph
    op = graph.add_op("Store")
    graph.buffer.writeline(f"{op}.x = {value}")
    return f"{op}.y"
