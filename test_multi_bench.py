import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess

def execute_benchmark(benchmark_path):
    """执行单个 benchmark.py 文件"""
    try:
        # print(f"正在执行: {benchmark_path}")
        subprocess.run(["python3", benchmark_path], check=True)
    except Exception as e:
        print(f"执行失败 {benchmark_path}: {str(e)}")

def find_latest_run_dir(base_path: Path) -> Path:
    """查找 base_path 下以 'run_' 开头的最新目录"""
    run_dirs = [d for d in base_path.iterdir() if d.is_dir() and d.name.startswith("run_")]
    if not run_dirs:
        raise FileNotFoundError("未找到任何以 'run_' 开头的目录")
    # 按修改时间排序，取最新的目录
    latest_dir = max(run_dirs, key=lambda x: x.stat().st_mtime)
    return latest_dir

def main():
    base_path = Path("./torch_compile_debug")

    try:
        latest_run_dir = find_latest_run_dir(base_path)
        print(f"将处理最新目录: {latest_run_dir}")
    except FileNotFoundError as e:
        print(e)
        return

    inductor_dir = latest_run_dir / "torchinductor"
    if not inductor_dir.exists():
        print(f"未找到 'torchinductor' 子目录: {inductor_dir}")
        return

    with ThreadPoolExecutor(max_workers=4) as executor:
        for model_dir in inductor_dir.iterdir():
            if not model_dir.is_dir():
                continue

            sub_dirs = [d for d in model_dir.iterdir() if d.is_dir()]
            if len(sub_dirs) != 1:
                print(f"模型目录 {model_dir} 下未找到唯一算子目录（找到 {len(sub_dirs)} 个）")
                continue

            op_dir = sub_dirs[0]

            # benchmark_path = op_dir / "benchmark.py"
            benchmark_path = op_dir / "test_multi_path.py"
            if benchmark_path.exists():
                executor.submit(execute_benchmark, benchmark_path)
            else:
                print(f"未找到 benchmark.py: {benchmark_path}")

if __name__ == "__main__":
    main()