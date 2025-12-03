from typing import List, Tuple
import functools
import operator
import os
import torch
import sympy
from torch._inductor.virtualized import V
from torch._inductor.lowering import register_lowering
from torch._inductor.lowering import fallback_handler
from torch._inductor.virtualized import ops
