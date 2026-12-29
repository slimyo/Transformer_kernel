"""FA、FD 的 v0/v1/v2 与前处理 v0/v1共用一份 torch.ops 库。原始调用签名保留在各算子的 schema 中。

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
    fused_qk_rmsnorm_mrope_paged_kv_quant_append_out: object = None


# ================= 固定三套独立句柄，未知版本不能悄悄回落 =================
_tk = torch.ops.transformer_kernel
_fd = torch.ops.cute_flashdecoding
_V0 = Ops(_tk.flash_fwd, _tk.flash_bwd, _fd.paged_decode_fwd, _fd.paged_decode_fp8_fwd,
          _tk.fused_qk_rmsnorm_mrope_paged_kv_quant_append)


def mrope_axis_mask(section=(11,11,10), interleaved=True):
    """按 SGLang MRotaryEmbedding 的标准三轴顺序编码。最高位通过有符号 int64 原样传递。"""
    if len(section)!=3 or any(type(n) is not int or n<0 for n in section) or sum(section)!=32:
        raise ValueError("three nonnegative integer sections summing to 32 required")
    # (1) 交错时只有预算内的 H/W 槽覆盖 T。连续时各轴独占一段相邻频率。
    if interleaved:
        axis=[i%3 if i%3 and i//3<section[i%3] else 0 for i in range(32)]
    else:
        axis=[a for a,n in enumerate(section) for _ in range(n)]
    # (2) 两位描述一对 NeoX 频率，不在 GPU 上构造 axis_map 或做除法。
    bits=sum(a<<(2*i) for i,a in enumerate(axis))
    return bits if bits<2**63 else bits-2**64


def _bind(tag):
    return Ops(getattr(_tk,f"fa_{tag}_fwd"),getattr(_tk,f"fa_{tag}_bwd"),
               getattr(_fd,f"{tag}_paged_decode_fwd"),getattr(_fd,f"{tag}_paged_decode_fp8_fwd"),
               _tk.append_v1,_tk.fused_qk_rmsnorm_mrope_paged_kv_quant_append_out)


_OPS = {"v0":_V0,"v1":_bind("v1"),"v2":_bind("v2")}


def get_ops(version="v2"):
    """v2 默认选择 FA v2、FD v2 和前处理 v1，v0 保留原三路句柄。"""
    if version not in _OPS:
        raise ValueError(f"unavailable kernel version {version!r}")
    return _OPS[version]
