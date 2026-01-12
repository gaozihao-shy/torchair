__all__ = []

from functools import lru_cache
import json
from pathlib import Path
from typing import Dict, Any, Optional, Set, List
import logging
import sys
import os
import threading
from datetime import datetime


g_cached_dump_root: Optional[Dict[str, Any]] = None

DUMP_MAPPINGS = [
    ("ge.exec.dumpPath", "dump_path"),
    ("ge.exec.dumpMode", "dump_mode"),
    ("ge.exec.dumpData", "dump_data"),
    ("ge.exec.dumpLayer", "layer"),
    ("ge.exec.dumpStep", "dump_step"),
    ("ge.quant_dumpable", "quant_dumpable"),
]


def _create_debug_log_paths():
    if os.getenv("TORCH_COMPILE_DEBUG") != "1":
        return None

    from torch._dynamo.utils import get_debug_dir
    base_dir = os.path.join(get_debug_dir(), "torchair")
    os.makedirs(base_dir, exist_ok=True)
    debug_log_path = os.path.join(base_dir, "debug.log")

    from torchair.core import _torchair
    _torchair.SetDebugLogPath(debug_log_path)

    return debug_log_path

_torchair_debug_log_path = _create_debug_log_paths()

EVENT_LEVEL = 35
logging.addLevelName(EVENT_LEVEL, 'EVENT')


class _EventLogger(logging.Logger):
    def event(self, msg, *args, **kwargs):
        if self.isEnabledFor(EVENT_LEVEL):
            self._log(EVENT_LEVEL, msg, args, **kwargs)


logging.setLoggerClass(_EventLogger)


class _MillisecAndMicrosecFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):
        ct = datetime.fromtimestamp(record.created)
        s = ct.strftime("%Y-%m-%d %H:%M:%S")
        s += ('.{:03d}'.format(ct.microsecond // 1000) + \
              '.{:03d}'.format(ct.microsecond % 1000))
        return s


def _get_logger(*, level=logging.ERROR, output=sys.stdout, file=None, name=None):
    torchair_logger = logging.getLogger(name)
    torchair_logger.setLevel(level)

    formatter = _MillisecAndMicrosecFormatter(
        f'[%(levelname)s] TORCHAIR({os.getpid()},{os.path.basename(sys.executable)})' \
        f':%(asctime)s [%(filename)s:%(lineno)d]{threading.get_native_id()} %(message)s')

    if output:
        console_handler = logging.StreamHandler(output)
        console_handler.setFormatter(formatter)
        torchair_logger.addHandler(console_handler)

    if file:
        file_handler = logging.FileHandler(file, encoding='utf-8', delay=False)
        file_handler.setFormatter(formatter)
        torchair_logger.addHandler(file_handler)

    @lru_cache
    def _warning_once(msg):
        torchair_logger.warning(msg)

    torchair_logger.warning_once = _warning_once

    return torchair_logger

logger = _get_logger(
    name="torchair",
    file=_torchair_debug_log_path,
    level=logging.DEBUG if os.getenv("TORCH_COMPILE_DEBUG") == "1" else logging.ERROR
)


def set_dump_options_json(ge_options: Dict[str, Any], ge_graph) -> None:
    """
    Generate dump_options_*.json based on ge_options and torchair.scope.data_dump.
    """
    global g_cached_dump_root

    has_enable_in_graph = False
    graph_nodes: List[str] = []
    for op in getattr(ge_graph, "op", []):
        attr_map = getattr(op, "attr", {})
        if "torchair_enable_data_dump" in attr_map:
            val = attr_map["torchair_enable_data_dump"]
            s = getattr(val, "s", val)
            if isinstance(s, (bytes, bytearray)):
                s = s.decode(errors="ignore")
            has_enable_in_graph = True
            op_type = getattr(op, "type", None) or getattr(op, "name", None)
            if op_type is not None:
                graph_nodes.append(str(op_type))

    if not has_enable_in_graph:
        logger.info("No torchair_enable_data_dump found in graph; skip writing dump_options.json")
        return

    logger.info("Collected graph_nodes for ge data dump: %s", graph_nodes)

    any_present = False
    for key, _ in DUMP_MAPPINGS:
        v = ge_options.get(key)
        if v is not None and str(v).strip():
            any_present = True
            break
    if not any_present:
        logger.info("No dump options found in ge_options; skip writing dump_options.json")
        return

    model_name = getattr(ge_graph, "name", "") or ""
    model_entry: Dict[str, Any] = {"model_name": model_name}

    uniq_layers: Set[str] = set()
    dump_layer_val = ge_options.get("ge.exec.dumpLayer")
    if dump_layer_val:
        for part in (p.strip() for p in str(dump_layer_val).split(" ") if p.strip()):
            uniq_layers.add(part)
    for n in graph_nodes:
        uniq_layers.add(n)
    if uniq_layers:
        model_entry["layer"] = list(uniq_layers)

    if g_cached_dump_root is not None:
        cached = g_cached_dump_root
        if "dump" not in cached or not isinstance(cached["dump"], dict):
            cached["dump"] = {}
        dump_obj = cached["dump"]
        if "dump_list" not in dump_obj or not isinstance(dump_obj["dump_list"], list):
            dump_obj["dump_list"] = []
        dump_obj["dump_list"].append(model_entry)
    else:
        dump_obj: Dict[str, Any] = {}
        for key, mapped in DUMP_MAPPINGS:
            if key == "ge.exec.dumpLayer":
                continue
            value = ge_options.get(key)
            if value is not None and str(value).strip():
                dump_obj[mapped] = str(value)
        dump_obj["dump_list"] = [model_entry]
        g_cached_dump_root = {"dump": dump_obj}

    dir_path = Path.cwd() / "ge_dump_data_json"
    dir_path.mkdir(parents=True, exist_ok=True)

    world_size = 1
    global_rank = 0
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized():
        world_size = dist.get_world_size()
        global_rank = dist.get_rank()

    out_path = dir_path / f"dump_options_worldsize{world_size}_rank{global_rank}.json"
    with out_path.open("w", encoding="utf-8") as ofs:
        json.dump(g_cached_dump_root, ofs, indent=4, ensure_ascii=False)
    logger.info("Dump options written to %s", str(out_path))

    try:
        from torchair.core import _torchair
        _torchair.AclmdlSetDump(str(out_path))
    except Exception as e:
        logger.error("AclmdlSetDump failed for %s: %s", out_path, e)
