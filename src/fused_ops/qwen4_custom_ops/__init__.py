"""SGLang-compatible custom op wrappers for Qwen4 C++/CUDA kernels."""
import glob
import os
import torch

_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_DIR)

# Load compiled shared library
_SO_CANDIDATES = glob.glob(os.path.join(_DIR, "_C*.so")) + glob.glob(
    os.path.join(_ROOT, "qwen4_custom_ops", "_C*.so")
)
if not _SO_CANDIDATES:
    raise ImportError(
        "qwen4_custom_ops._C not built. Run: python setup.py build_ext --inplace"
    )
torch.ops.load_library(_SO_CANDIDATES[0])


@torch.library.register_fake("qwen4_ops::fused_add_rmsnorm")
def _fused_add_rmsnorm_fake(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> None:
    torch._check(input.shape == residual.shape)
    torch._check(input.dtype == residual.dtype)
    torch._check(input.dtype == weight.dtype)


@torch.library.register_fake("qwen4_ops::fused_partial_mrope_inplace")
def _fused_partial_mrope_inplace_fake(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    sec_t: int,
    sec_h: int,
    sec_w: int,
    head_size: int,
    rotary_dim: int,
    mrope_interleaved: bool = True,
    is_neox_style: bool = True,
) -> None:
    torch._check(query.shape[0] == key.shape[0])
    torch._check(query.dtype == key.dtype)


def fused_add_rmsnorm(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> None:
    torch.ops.qwen4_ops.fused_add_rmsnorm(input, residual, weight, eps)


def fused_partial_mrope_inplace(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    mrope_section: list[int],
    head_size: int = 256,
    rotary_dim: int = 64,
    mrope_interleaved: bool = True,
    is_neox_style: bool = True,
) -> None:
    torch.ops.qwen4_ops.fused_partial_mrope_inplace(
        positions,
        query,
        key,
        cos_sin_cache,
        mrope_section[0],
        mrope_section[1],
        mrope_section[2],
        head_size,
        rotary_dim,
        mrope_interleaved,
        is_neox_style,
    )
