import torch
import sympy
from typing import List, Tuple
from torch._inductor.ir import Pointwise
from torch._inductor.lowering import register_lowering
from torch._inductor.virtualized import ops


@register_lowering(torch.ops.aten.cat)
def pointwise_cat(inputs, dim=0):
    for inp in inputs:
        inp.realize()

    inputs_loaders = [inp.make_loader() for inp in inputs]

    inputs_ranges: List[Tuple[sympy.Expr, sympy.Expr]] = []
    prev_end = 0
    for inp in inputs:
        inputs_ranges.append((prev_end, prev_end + inp.get_size()[dim]))  # type: ignore[arg-type]
        prev_end = inputs_ranges[-1][-1]  # type: ignore[assignment]

    def inner_fn(idx):
        return ops.concat(inputs_loaders[0](idx), inputs_loaders[1](idx))

    new_size = list(inputs[0].get_size())
    new_size[dim] = inputs_ranges[-1][-1]

    box = Pointwise.create(
        device=inputs[0].get_device(),
        dtype=inputs[0].get_dtype(),
        inner_fn=inner_fn,
        ranges=new_size,
    )
    box.realize()
    return box
