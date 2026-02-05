import os
import re
import json
import warnings
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
import datetime
import hashlib 
import shutil 

import torch
import torch.distributed as dist
from torchair.core import _torchair
from torchair.core.utils import logger
from torchair._utils.graph_utils import debug_time


_uninstall_paths = []
_local_gloo_groups = None
_compiled_op_set = set()


@dataclass(frozen=True)
class CoreConfig:
    """Core configuration for operators (immutable, hashable)."""
    aicore_num: int
    vectorcore_num: int
    
    def __str__(self) -> str:
        return f"aicore{self.aicore_num}_vectorcore{self.vectorcore_num}"


# Default core configuration (platform-specific, may need adjustment)
DEFAULT_CORE_CONFIG = CoreConfig(aicore_num=24, vectorcore_num=48)


# =============================================================================
# Core Configuration Extraction and Matching (for limit_core_num support)
# =============================================================================

def _extract_core_config_map(fx_func) -> Dict[str, CoreConfig]:
    """
    Extract core configuration map from FX Graph metadata.
    
    The map is set by replace_core_limit_nodes() in graph_pass.py when
    torchair.scope.limit_core_num is used.
    
    Args:
        fx_func: FX GraphModule or callable
    
    Returns:
        Dict mapping node names to CoreConfig objects
    """
    if not isinstance(fx_func, torch.fx.GraphModule):
        return {}
    
    raw_map = fx_func.meta.get('_op_core_config_map')
    if not raw_map:
        return {}
    
    config_map = {
        name: CoreConfig(aicore_num=cfg[0], vectorcore_num=cfg[1])
        for name, cfg in raw_map.items()
    }
    logger.debug(f"Extracted {len(config_map)} operator core configurations from FX Graph")
    return config_map


def _find_all_matching_configs(
    op_name: str,
    op_core_config_map: Dict[str, CoreConfig]
) -> List[CoreConfig]:
    """
    Find all core configurations used by this operator type.
    
    Uses word-boundary matching to avoid false positives (e.g., "max" won't match "softmax").
    
    Args:
        op_name: Operator name from JSON file (e.g., "Add", "MatMul")
        op_core_config_map: Mapping from FX node names to core configurations
    
    Returns:
        List of unique CoreConfig objects that match this operator type
    
    Example:
        op_name = "Add"
        op_core_config_map = {
            "add_1": CoreConfig(24, 48),
            "add_2": CoreConfig(12, 24),
            "mul_3": CoreConfig(24, 48)
        }
        Returns: [CoreConfig(24, 48), CoreConfig(12, 24)]
    """
    if not op_name:
        return []
    
    matched_configs = set()
    op_lower = op_name.lower()
    
    # Direct match (exact key)
    if op_name in op_core_config_map:
        matched_configs.add(op_core_config_map[op_name])
        return list(matched_configs)
    
    # Word-boundary matching to avoid false positives
    # Pattern matches: "add" in "add_1", "add_pool", "add123"
    # Pattern rejects: "add" in "baddmm", "softmax" won't match "max"
    pattern = rf'(?:^|_){re.escape(op_lower)}(?:_|\d|$)'
    
    for node_name, config in op_core_config_map.items():
        if re.search(pattern, node_name.lower()):
            matched_configs.add(config)
    
    return list(matched_configs)


# =============================================================================
# JSON File Processing and Grouping
# =============================================================================

def _get_op_name_from_json(json_file: Path) -> Optional[str]:
    """Extract operator name from JSON file."""
    try:
        with open(json_file, 'r') as f:
            data = json.load(f)
        return data.get('op_name') or data.get('name') or data.get('op_type')
    except (json.JSONDecodeError, IOError) as e:
        logger.debug(f"Failed to parse {json_file}: {e}")
        return None


def _find_json_directory(result_root: Path) -> Optional[Path]:
    """
    Find directory containing operator JSON files.
    
    Searches for _opcompile directory first, then falls back to _debug directory.
    """
    # Try opcompile directory first
    opcompile_dirs = [d for d in result_root.iterdir() if d.is_dir() and d.name.endswith("_opcompile")]
    if opcompile_dirs:
        compile_dir = get_compile_dir(opcompile_dirs[0])
        if any(compile_dir.iterdir()):
            logger.debug(f"Using compile directory: {compile_dir}")
            return compile_dir
        logger.debug(f"Static compilation skipped: no operators in {compile_dir}")
        return None
    
    # Fallback to debug directory
    debug_dirs = [d for d in result_root.iterdir() if d.is_dir() and d.name.endswith("_debug")]
    if debug_dirs:
        logger.debug(f"Using debug directory: {debug_dirs[0]}")
        return debug_dirs[0]
    
    logger.debug("Cannot find JSON directory, skip op_compiler")
    return None


def _group_json_files_by_config(
    json_files: List[Path],
    op_core_config_map: Dict[str, CoreConfig]
) -> Dict[CoreConfig, List[Path]]:
    """
    Group JSON files by their core configuration.
    
    A single JSON file can appear in multiple groups if the operator type
    is used with different core configurations in the model.
    """
    groups: Dict[CoreConfig, List[Path]] = {}
    
    # Collect all unique configs used in the model
    all_configs = set(op_core_config_map.values())
    if not all_configs:
        # No core config, use default for all
        return {DEFAULT_CORE_CONFIG: list(json_files)}
    
    for json_file in json_files:
        op_name = _get_op_name_from_json(json_file)
        
        # Find all configs that match this operator type
        matched_configs = _find_all_matching_configs(op_name, op_core_config_map)
        
        if not matched_configs:
            # No match, use default config
            matched_configs = [DEFAULT_CORE_CONFIG]
        
        # Add this JSON file to all matched config groups
        for config in matched_configs:
            if config not in groups:
                groups[config] = []
            # Allow duplicates: same JSON in multiple groups
            if json_file not in groups[config]:
                groups[config].append(json_file)
    
    return groups


def _create_group_directories(
    groups: Dict[CoreConfig, List[Path]],
    result_root: Path
) -> Dict[CoreConfig, Path]:
    """Create directories and copy JSON files for each core config group."""
    config_to_dir: Dict[CoreConfig, Path] = {}
    pid = os.getpid()
    
    for config, files in groups.items():
        if not files:
            continue
        
        group_dir = result_root / f"core_config_{config}" / f"{pid}_opcompile_{config}"
        
        try:
            group_dir.mkdir(parents=True, exist_ok=True)
            for json_file in files:
                shutil.copy2(json_file, group_dir / json_file.name)
            config_to_dir[config] = group_dir
            logger.debug(f"Created group for {config} with {len(files)} operators")
        except (PermissionError, OSError) as e:
            logger.warning(f"Failed to create group for {config}: {e}")
    
    return config_to_dir


# =============================================================================
# Compilation Functions
# =============================================================================

def _run_op_compiler(
    input_dir: Path,
    output_dir: Path,
    core_config: Optional[CoreConfig] = None
) -> bool:
    """
    Run op_compiler to compile static kernels.
    
    Args:
        input_dir: Directory containing operator JSON files
        output_dir: Directory for compilation output
        core_config: Optional core configuration for compilation
    
    Returns:
        bool: True if compilation succeeded, False otherwise
    """
    cmd = [
        "op_compiler",
        "-p", str(input_dir),
        "-v", _torchair.GetSocName(),
        "-l", "info",
        "-j", _compute_opc_compile_jobs(),
        "-o", str(output_dir),
    ]
    
    if core_config is not None:
        cmd.extend([
            "--aicore-num", str(core_config.aicore_num),
            "--vectorcore-num", str(core_config.vectorcore_num),
        ])
    
    try:
        res = static_compile(cmd)
        logger.debug(f"op_compiler succeeded for {core_config or 'default'}: {res.stdout}")
        return True
    except subprocess.CalledProcessError as e:
        logger.warning(f"op_compiler failed for {core_config or 'default'}: {e.stderr}")
        return False


def _compile_with_core_config(
    json_files: List[Path],
    op_core_config_map: Dict[str, CoreConfig],
    result_root: Path
) -> None:
    """
    Compile operators grouped by core configuration.
    
    Groups JSON files by their core config, creates separate directories,
    and calls op_compiler for each group with the appropriate core parameters.
    """
    # Group files by config
    groups = _group_json_files_by_config(json_files, op_core_config_map)
    if not groups:
        logger.debug("No groups created, using default compile")
        _run_op_compiler(json_files[0].parent, result_root)
        return
    
    logger.debug(f"Grouped operators into {len(groups)} core configuration(s)")
    
    # Create directories and copy files
    config_to_dir = _create_group_directories(groups, result_root)
    if not config_to_dir:
        logger.warning("Failed to create any group directories")
        return
    
    # Compile each group
    compile_success = False
    for config, group_dir in config_to_dir.items():
        output_dir = result_root / f"output_{config}"
        output_dir.mkdir(exist_ok=True)
        
        if _run_op_compiler(group_dir, output_dir, config):
            compile_success = True
    
    if not compile_success:
        logger.warning("All core config groups failed to compile")


# =============================================================================
# Installation Functions
# =============================================================================

def _is_package_installed(install_dir: Path) -> bool:
    """Check if a static kernel package is already installed."""
    try:
        return install_dir.exists() and any(install_dir.iterdir())
    except (PermissionError, OSError):
        return False


def compile_static_kernel(fx_func, *args, build_dir=None, **kwargs):
    """
    Compile static kernels for operators in FX Graph.
    
    Supports grouping operators by core configuration when limit_core_num is used.
    """
    if not _is_single_card() and "LOCAL_WORLD_SIZE" not in os.environ:
        warnings.warn(
            "Environment variables 'LOCAL_WORLD_SIZE' is not set in a multi-card context. "
            "As a result, the static kernel feature will be disabled. "
            "To resolve this, please either launch the process via torchrun,"
            "or manually configure the 'LOCAL_WORLD_SIZE' environment variables."
        )
        return

    warnings.warn("Starting static kernel compilation")
    result_root = safe_resolve_output_dir(build_dir)

    # 1. Get core config map from FX Graph (set by replace_core_limit_nodes)
    op_core_config_map = _extract_core_config_map(fx_func)

    # 2. Execute operators to generate JSON files
    _fx_func_run(args, fx_func, kwargs, result_root)

    # 3. Find JSON directory
    chosen_dir = _find_json_directory(result_root)
    if chosen_dir is None:
        return
    
    json_files = list(chosen_dir.glob("*.json"))
    if not json_files:
        logger.debug(f"No JSON files in {chosen_dir}, skip op_compiler")
        return

    # 4. Compile (with or without core config grouping)
    if op_core_config_map:
        _compile_with_core_config(json_files, op_core_config_map, result_root)
    else:
        _run_op_compiler(chosen_dir, result_root)

    # 5. Install static kernel packages
    install_and_sync_run_pkgs(result_root)


def _compile_with_core_config(
    json_files: List[Path],
    op_core_config_map: Dict[str, CoreConfig],
    result_root: Path
) -> None:
    """Compile operators grouped by core configuration."""
    # Group files by config
    groups = _group_json_files_by_config(json_files, op_core_config_map)
    if not groups:
        logger.debug("No groups created, using default compile")
        _run_op_compiler(json_files[0].parent, result_root)
        return
    
    # Create directories and copy files
    config_to_dir = _create_group_directories(groups, result_root)
    if not config_to_dir:
        logger.warning("Failed to create any group directories")
        return
    
    # Compile each group
    compile_success = False
    for config, group_dir in config_to_dir.items():
        output_dir = result_root / f"output_{config}"
        output_dir.mkdir(exist_ok=True)
        
        if _run_op_compiler(group_dir, output_dir, config):
            compile_success = True
    
    if not compile_success:
        logger.warning("All core config groups failed to compile")


@debug_time(phase_name="[static kernel] static compile")
def static_compile(cmd):
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return res


@debug_time(phase_name="[static kernel] execute single operator")
def _fx_func_run(args, fx_func, kwargs, result_root):
    _torchair.AclopStartDumpArgs(1, str(result_root))
    try:
        if isinstance(fx_func, torch.fx.GraphModule):
            torch.fx.Interpreter(fx_func).run(*args, **kwargs)
        else:
            fx_func(*args, **kwargs)
        import torch_npu
        torch_npu.npu.current_stream().synchronize()
    finally:
        _torchair.AclopStopDumpArgs(1)
    logger.debug("static kernel run eager success")


def _is_single_card() -> bool:
    if not dist.is_available() or not dist.is_initialized():
        return True

    try:
        return dist.get_world_size() <= 1
    except Exception:
        return True


def _install_run_packages(result_root: Path, rank: int = None):
    # Recursively find all .run packages in result_root and subdirectories
    run_pkgs = list(result_root.glob("**/*.run"))
    prefix = f"Rank {rank}: " if rank is not None else ""
    
    if not run_pkgs:
        logger.debug(f"{prefix}no static kernel run packages to install")
        return

    # Get installation base path for checking if already installed
    ascend_home_str = os.environ.get("ASCEND_HOME_PATH", "")
    install_base: Optional[Path] = None
    if ascend_home_str:
        ascend_home = Path(ascend_home_str)
        if ascend_home.exists():
            install_base = ascend_home.parent / "opp" / "static_kernel" / "ai_core"

    for run_pkg in run_pkgs:
        filename = run_pkg.name
        package_name = run_pkg.stem  # Remove .run suffix
        
        # Check if package is already installed (incremental installation support)
        if install_base is not None:
            install_dir = install_base / package_name
            if _is_package_installed(install_dir):
                logger.debug(f"{prefix}{package_name} already installed, skipping installation")
                save_uninstall_info(package_name)  # Still record for uninstall
                continue
        
        # Execute installation
        try:
            res = subprocess.run([str(run_pkg)], check=True, capture_output=True, text=True)
            logger.debug(f"{prefix}{filename} install success, msg: {res.stdout}")
            save_uninstall_info(package_name)
        except subprocess.CalledProcessError as e:
            logger.warning(f"{prefix}{filename} install failed, msg: {e.stderr}")


def _reselect_static_kernel(rank: int = None):
    prefix = f"Rank {rank}: " if rank is not None else ""
    try:
        import torch_npu
        torch_npu.npu._aclnn_reselect_static_kernel()
        logger.debug(f"{prefix}reselect_static_kernel executed successfully")
    except Exception as e:
        logger.warning(f"{prefix}reselect_static_kernel failed: {e}")


# Example calculations:
# Nodes: 3 (Node A, Node B, Node C)
# GPUs per node: 4
# LOCAL_WORLD_SIZE = 4
# +---------------------+-------------+-------------+-------------------+----------------------+
# | Example Process     | node_idx    | global_rank | start = node_idx * | group_ranks         |
# |                     |             |             | local_world_size   |                     |
# +---------------------+-------------+-------------+--------------------+---------------------+
# | Node A GPU 2        | 0           | 2           | 0 * 4 = 0          | [0, 1, 2, 3]        |
# | Node B GPU 1        | 1           | 5           | 1 * 4 = 4          | [4, 5, 6, 7]        |
# | Node C GPU 3        | 2           | 11          | 2 * 4 = 8         | [8, 9, 10, 11]      |
# +---------------------+-------------+-------------+--------------------+---------------------+
def _get_local_gloo_group():
    try:
        local_world_size = int(os.environ['LOCAL_WORLD_SIZE'])
    except KeyError as e:
        raise RuntimeError(f"missing environment variable {e.args[0]}, cannot create local Gloo process group") from e
    except ValueError as e:
        raise RuntimeError("environment variables LOCAL_WORLD_SIZE must be integers") from e
    except Exception as e:
        logger.warning(f"get LOCAL_WORLD_SIZE failed: {e}")

    if local_world_size <= 0:
        raise RuntimeError("LOCAL_WORLD_SIZE must be > 0")

    world_size = dist.get_world_size()
    if world_size % local_world_size != 0:
        raise RuntimeError(f"world_size ({world_size}) is not divisible by LOCAL_WORLD_SIZE ({local_world_size}); ")

    global_rank = dist.get_rank()
    node_count = world_size // local_world_size
    global _local_gloo_groups
    _local_gloo_groups = [None] * node_count

    for node_idx in range(node_count):
        start = node_idx * local_world_size
        ranks = list(range(start, start + local_world_size))
        _local_gloo_groups[node_idx] = dist.new_group(ranks=ranks, backend="gloo")

    return _local_gloo_groups[global_rank // local_world_size]


def destroy_local_gloo_groups():
    global _local_gloo_groups
    if not _local_gloo_groups:
        return

    for idx, pg in enumerate(_local_gloo_groups):
        if pg is None:
            continue
        try:
            dist.destroy_process_group(pg)
        except Exception as e:
            logger.warning(f"destroy_process_group failed for local group idx {idx}: {e}")
    _local_gloo_groups = None
    logger.debug("cleared _local_gloo_groups")


@debug_time(phase_name="[static kernel] install static kernel run pkgs")
def install_and_sync_run_pkgs(result_root: Path):
    """
    Install static kernel packages and synchronize across distributed processes.
    
    In multi-card scenarios, only local_rank 0 on each node performs installation
    to avoid race conditions. All ranks synchronize before reloading kernels.
    """
    # 1. 检查是多卡还是单卡
    # Single card mode
    if _is_single_card():
        logger.debug("Single card: installing static kernel packages")
        _install_run_packages(result_root)
        _reselect_static_kernel()
        return

    # 2. 进入多卡流程
    # Multi-card mode
    rank = dist.get_rank()
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", 1))
    local_rank = rank % local_world_size
    gloo_group = _get_local_gloo_group()

    # Only local_rank 0 on each node installs to avoid race conditions
    if local_rank == 0:
        logger.debug(f"Rank {rank} (local leader): installing static kernel packages")
        _install_run_packages(result_root, rank)
    else:
        logger.debug(f"Rank {rank}: waiting for local leader to complete installation")

    # 3. barrier 等待所有安装完
    # Barrier: wait for installation to complete
    dist.barrier(group=gloo_group)

    # 4. 所有 rank 执行 reselect
    # All ranks reload static kernels
    logger.debug(f"Rank {rank}: reloading static kernels")
    _reselect_static_kernel(rank)

    # 5. barrier 等待所有 reselect 完
    # Barrier: wait for all ranks to reload
    dist.barrier(group=gloo_group)

    # 6. 通信完成后销毁本地 gloo 分组，释放资源，防止重复创建
    # Cleanup gloo groups
    try:
        destroy_local_gloo_groups()
    except Exception as e:
        logger.warning(f"Rank {rank}: failed to destroy local gloo groups: {e}")


def save_uninstall_info(filename: str):
    global _uninstall_paths
    latest = Path(os.environ["ASCEND_HOME_PATH"])
    root = latest.parent
    pattern = f"*/opp/static_kernel/ai_core/{filename}/uninstall.sh"
    match = next(root.glob(pattern), None)
    if match is None:
        logger.debug(f"can not find uninstall path, pattern: {pattern}")
    else:
        _uninstall_paths.append(str(match))
        warnings.warn(
            "Warning: If the process exits abnormally, "
            f"you must manually uninstall the static kernel package by executing: {match}"
        )


def uninstall_static_kernel():
    global _uninstall_paths
    if not _uninstall_paths:
        logger.debug(f"no static kernel uninstall paths recorded, skip uninstall static kernels")
        return

    for script_path in _uninstall_paths:
        try:
            result = subprocess.run(
                [script_path], check=True, capture_output=True, text=True
            )
            logger.debug(f"{script_path} uninstall success")
        except subprocess.CalledProcessError as e:
            logger.error(f"{script_path} uninstall failed, msg:\n{e.stderr}")

    _uninstall_paths.clear()


def safe_resolve_output_dir(build_dir: str):
    base_dir = Path.cwd().resolve()
    if build_dir is not None:
        if "\x00" in build_dir:
            raise ValueError("build_dir contains null byte")

        candidate = Path(build_dir)
        if ".." in candidate.parts:
            raise ValueError("build_dir must not contain '..'")

        script_dir = candidate if candidate.is_absolute() else base_dir / candidate

        cur = Path(script_dir.anchor)
        for part in script_dir.parts[1:]:
            cur = cur / part
            if cur.exists() and cur.is_symlink():
                raise ValueError(f"symlink detected in path: {cur}")

        try:
            script_dir = script_dir.resolve(strict=False)
        except Exception as e:
            raise ValueError(f"cannot resolve path {script_dir}: {e}")
    else:
        script_dir = base_dir  # 在同目录生成临时dump的文件夹，用于保存生成的算子信息json

    base_output_dir = script_dir / "aclnn_static_shape_kernel_outputs"
    try:
        base_output_dir.mkdir(exist_ok=True)
    except (PermissionError, OSError) as e:
        raise RuntimeError(f"failed to create base output directory {base_output_dir}: {e}") from e

    timestamp = datetime.datetime.now().strftime('%Y%m%d%H%M%S%f')
    result_root = base_output_dir / f"ts{timestamp}_pid{os.getpid()}_outputs"

    try:
        result_root.mkdir(exist_ok=True)
    except (PermissionError, OSError) as e:
        raise RuntimeError(f"failed to create output directory {result_root}: {e}") from e

    return result_root


def _compute_opc_compile_jobs():
    default = 16
    try:
        num_cpus = os.cpu_count() or 1
        number_of_devices = 1 if _is_single_card() else int(os.environ.get("LOCAL_WORLD_SIZE", 0))
        if number_of_devices <= 0:
            logger.warning("LOCAL_WORLD_SIZE invalid or missing, using default jobs")
            return str(default)
        jobs = num_cpus // number_of_devices
        if jobs < 1 or jobs > num_cpus:
            return str(default)
        return str(jobs)
    except Exception as e:
        logger.warning("compute jobs failed, using default: %s", e)
        return str(default)


def get_compile_dir(opcompile_dir: Path) -> Path:
    """
    Get the directory used for static compilation.

    Args:
        opcompile_dir (Path): Directory of compilable operator JSON files.

    Returns:
        Path to the selected operator JSON files directory.
    """

    result_root = opcompile_dir.parent
    opcompile_selected_dir = result_root / f"{os.getpid()}_opcompile_selected"
    try:
        opcompile_selected_dir.mkdir(exist_ok=True)
    except Exception as e:
        logger.warning(f"Failed to create directory {opcompile_selected_dir}: {e}")
        logger.warning(f"Fallback to opcompile directory {opcompile_dir}")
        return opcompile_dir
    
    op_files = [f for f in opcompile_dir.iterdir() if f.is_file() and f.suffix == ".json"]
    for op_json in op_files:
        op_hash = get_op_hash(op_json)
        if op_hash not in _compiled_op_set:
            try:
                shutil.copy2(op_json, opcompile_selected_dir / op_json.name)
            except Exception as e:
                logger.warning(f"Failed to copy {op_json} to {opcompile_selected_dir}: {e}")
                logger.warning(f"Fallback to opcompile directory {opcompile_dir}")
                return opcompile_dir
            _compiled_op_set.add(op_hash)
        else:
            logger.debug(f"Operator described in {op_json.name} was already compiled, skipping static compilation.")
    return opcompile_selected_dir


def get_op_hash(op_json: Path, algo: str = "sha256") -> str:
    """
    Compute a content hash for an operator JSON file.

    Args:
        op_json (Path): Path to the operator JSON file.
        algo (str): Hash algorithm name supported by hashlib (default: sha256).

    Returns:
        Hexadecimal digest string.
    """
    data = op_json.read_bytes()
    return hashlib.new(algo, data).hexdigest()