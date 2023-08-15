import torch

import logging
from torchair.core.backend import TorchNpuGraph
from torchair.ge_concrete_graph.ge_graph import GeGraph
from torchair.ge_concrete_graph import ge_apis as ge
from torchair.ge_concrete_graph.fx2ge_converter import ExecutorType, Placement, _normalize_ge_graph
from torchair.ge_concrete_graph.ge_graph import DataType
from torchair.core.backend import initialize_graph_engine

from torchair.core.utils import logger
logger.setLevel(logging.DEBUG)

initialize_graph_engine()

with GeGraph() as graph:
    x = ge.Data(index=0, shape=[2, 2], dtype=DataType.DT_INT32, placement='CPU')
    y = ge.Data(index=0, shape=[], dtype=DataType.DT_INT32, placement='CPU')
    z = ge.Add(x, y)
    output = ge.NetOutput([z])

    _normalize_ge_graph(graph)
    graph.attr["_input_placements"].list.i.extend([Placement.HOST, Placement.HOST])
    graph.attr["_output_dtypes"].list.i.extend([DataType.DT_INT32])
    graph.attr["_executor_type"].i = ExecutorType.CPU

    executor = TorchNpuGraph()
    executor.load(graph.SerializeToString())
    executor.compile()
    executor.run((torch.ones([2, 2], dtype=torch.int32), torch.ones([], dtype=torch.int32)))