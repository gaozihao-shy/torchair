import torch

lib = torch.library.Library("air", "FRAGMENT")  # noqa: TOR901
npu_define_lib = torch.library.Library("npu_define", "DEF")
