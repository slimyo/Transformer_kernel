"""兼容旧版 build_ext --inplace 命令。三算子共用根目录的 CMake 工程。"""
import os
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    if sys.argv[1:] != ["build_ext", "--inplace"]:
        raise SystemExit("Use the root setup.py or bash scripts/build.sh")
    subprocess.run(["bash", "scripts/build.sh"], cwd=Path(__file__).resolve().parents[2],
                   env=dict(os.environ, PYTHON=sys.executable), check=True)
