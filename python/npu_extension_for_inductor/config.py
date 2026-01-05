import os
import torch
from npu_extension_for_inductor.fxpass.make_clone_contiguous import make_clone_contiguous


# FX PASS begin
contiguous_pass = os.getenv("ASCEND_MAKE_CLONE_CONTIGUOUS", None) == "1"
if contiguous_pass:
    torch._inductor.config.post_grad_custom_post_pass = make_clone_contiguous

# FX PASS end