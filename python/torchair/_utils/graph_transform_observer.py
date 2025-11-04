from torch.fx.graph_module import GraphModule
from torchair._utils.debug_utils import compiler_status
from typing import Union
import os
from torchair.ge._ge_graph import GeGraph

class GraphTransformObserver:
    '''
    Custom FX Pass observer to print debug information before and after FX Pass execution.
    '''
    __pass_count = 0

    def __init__(self, graph: Union[GraphModule, GeGraph], pass_name: str, phase: str):
        self._graph = graph
        self._pass_name = pass_name
        self._phase = phase
        self.graph_type = type(graph)

        from torchair import logger
        self._logger = logger
        GraphTransformObserver.__pass_count += 1
    
    def __enter__(self):
        graph_content = self._graph.graph if self.graph_type == GraphModule else str(self._graph)
        self._logger.debug('PASS_%s [%s] before [%s] execution, graph is %s', GraphTransformObserver.__pass_count, self._phase, self._pass_name, graph_content)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if os.getenv("TORCH_COMPILE_DEBUG") == "1":
            if self.graph_type == GeGraph:
                compiler_status.ctx.dump_ge_graph(self._graph, f"after_{self._pass_name}")
            else:
                compiler_status.ctx.dump_fx_graph(self._graph, f"after_{self._pass_name}")
    
        if exc_type is None:
            graph_content = self._graph.graph if self.graph_type == GraphModule else str(self._graph)
            self._logger.debug('PASS_%s [%s] after [%s] execution, graph is %s', GraphTransformObserver.__pass_count, self._phase, self._pass_name, graph_content)
            return True
        else:
            raise exc_val.with_traceback(exc_tb)
    
    @classmethod
    def get_current_pass_count(cls):
        return cls.__pass_count
    
    def apply_gm_pass(self, pass_fn, *args, **kwargs):
        """
        The Custom FX Pass input parameter is :
            apply_gm_pass(self, pass_fn, example_inputs, config):
        """
        pass_fn(self._graph, *args, **kwargs)

    def apply_gegraph_pass(self, pass_fn, *args, **kwargs):
        """
        The Custom FX Pass input parameter is :
            apply_gegraph_pass(self, pass_fn, example_inputs, config):
        """
        result = pass_fn(*args, **kwargs)
        return result