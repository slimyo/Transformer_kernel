"""兼容 E06 的 import。旧驱动传入的 out/partial 张量仍由原有 CUDA schema 写回。"""
from pathlib import Path
import sys

# 独立运行 bench/flashdecoding/*.py 时，搜索路径起点是驱动目录。
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from transformer_kernel import get_ops

get_ops("v0")
