"""FA 的 v0/v1/v2 与两个 v0 算子共用一份 torch.ops 库。原始调用签名保留在各算子的 schema 中。

FA 的 torch.ops 暴露显式前向和反向，训练自动求导仍用源码树 flash_attn_func。
FD 复用 E06 的可写 out/partial_o/partial_lse。前处理只原位写两份 KV 池。
"""
# [M2 5070 Ti] B1 4K 因果 BF16 D64，v0 → v1 → v2 融合前反向 387.440 → 273.952 → 205.344 μs。
# dQ 长等待 7.70% → 1.70% → 0.86%。TMA 单线程等待降低此比例，但核时间略升，详见 EVOLUTION.md。
import os
from pathlib import Path
from typing import NamedTuple

import torch

# ================= 先定位同一份 DSO，避免重复执行 TORCH_LIBRARY 注册 =================
_here = Path(__file__).resolve().parent
_default = _here / "libflash_cute.so"
if not _default.exists():
    _default = _here.parent / "build/libflash_cute.so"
LIB = Path(os.getenv("FLASH_CUTE_LIB", _default)).resolve()
if not LIB.is_file():
    raise ImportError(f"Build with bash scripts/build.sh before importing transformer_kernel ({LIB})")
torch.ops.load_library(str(LIB))


class Ops(NamedTuple):
    flash_fwd: object
    flash_bwd: object
    paged_decode_fwd: object
    paged_decode_fp8_fwd: object
    fused_qk_rmsnorm_mrope_paged_kv_quant_append: object


# ================= 固定三套独立句柄，未知版本不能悄悄回落 =================
_tk = torch.ops.transformer_kernel
_fd = torch.ops.cute_flashdecoding
_V0 = Ops(_tk.flash_fwd, _tk.flash_bwd, _fd.paged_decode_fwd, _fd.paged_decode_fp8_fwd,
          _tk.fused_qk_rmsnorm_mrope_paged_kv_quant_append)


_OPS = {
    "v0": _V0,
    "v1": _V0._replace(flash_fwd=_tk.fa_v1_fwd, flash_bwd=_tk.fa_v1_bwd),
    "v2": _V0._replace(flash_fwd=_tk.fa_v2_fwd, flash_bwd=_tk.fa_v2_bwd),
}


def get_ops(version="v2"):
    """版本只切换 FA。v2 前向还接受 4D、cu_seqlens 和 bottom_right。"""
    if version not in _OPS:
        raise ValueError(f"unavailable kernel version {version!r}")
    return _OPS[version]
