import hashlib
import inspect
import types
from typing import Optional

from torchair.inference._cache_compiler import CompiledModel


def get_cache_bin_with_md5(func, *, config: Optional[CompilerConfig] = None, dynamic: bool = True,
                           cache_dir: Optional[str] = None, global_rank: Optional[int] = None,
                           tp_rank: Optional[int] = None, pp_rank: Optional[int] = None, ge_cache: bool = False,
                           **kwargs) -> str:
    cache_bin = CompiledModel.get_cache_bin(func, config=config, dynamic=dynamic,
                                            cache_dir=cache_dir, global_rank=global_rank,
                                            tp_rank=tp_rank, pp_rank=pp_rank, ge_cache=ge_cache, **kwargs)
    return cache_bin