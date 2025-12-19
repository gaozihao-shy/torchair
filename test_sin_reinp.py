import torch
import torch_npu
import os
import torchair
from torchair.configs.compiler_config import CompilerConfig
from torchair import logger
import logging
logger.setLevel(logging.DEBUG)
# torch._logging.set_logs(dynamo=logging.DEBUG,aot=logging.DEBUG,graph_code=True,recompiles=True)

torch.manual_seed(7)
torch.npu.manual_seed_all(7)
# torch._inductor.config.freezing = True
# import os
# os.environ['TNG_LOG_LEVEL'] = '0'
tng_config = torchair.CompilerConfig()
tng_config.mode = 'reduce-overhead'
# tng_config.debug.aclgraph.disable_reinplace_inplaceable_ops_pass=True
tng_config.experimental_config.keep_inference_input_mutations = True
# tng_config.debug.aclgraph.clone_input = False
# tng_config.debug.aclgraph.disable_mempool_reuse_in_same_fx = True
npu_backend = torchair.get_npu_backend(compiler_config=tng_config)
# cc = torch.tensor([[1.,2.],[3.,4.]], dtype=torch.float32).npu()
class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        # self.linear = torch.nn.Linear(2, 2)
        # self.register_buffer('xx', torch.ones((2,2)).npu())
        # self.linear.weight.data = cc

    def forward(self, x, y):
        # x=x.unsqueeze(1)
        # x2 = x + 1
        x.mul_(2)
        # x2 = y @ self.linear(self.xx)
        return x, y.view(-1)

model = Model().npu()

model = torch.compile(model, backend=npu_backend, fullgraph=True, dynamic=True)
x = torch.ones([3, 2]).npu()
y = torch.ones([4, 2]).npu()
z = torch.ones([2, 2]).npu()
a = torch.ones(2, 2).npu()
b = torch.zeros(2, 2).npu()
c = torch.ones([2, 2]).npu()
x_ = x.clone()

# model.linear.weight.data = a
with torch.no_grad():
    res1 = model(x, c)
    print(f"res1:{res1}")
    # # del res1
    # res2 = model(y, c)
    # print(f"res2:{res2}")
    # # del res2
    # res3 = model(z, c)
    # print(f"res3:{res3}")
    # # del res3
    # res4 = model(x_, c)
    # print(f"res4:{res4}")
# model.linear.weight.data = b
# with torch.no_grad():
#     res5 = model(x_, c)
#     print(f"res5:{res5}")
# del res5
# with torch.no_grad():
#     res1 = model(x, c)
#     print(f"res1:{res1}")
# print(f"res2:{res2}")
# print(f"res3:{res3}")
# print(f"res4:{res4}")
# print(f"res5:{res5}")
