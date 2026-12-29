"""PyTorch wrapper of the compiled CuTe kernels. Inputs are [batch*heads, rows, 64]."""
import ctypes as c
from functools import lru_cache
import os
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable

ROOT = Path(__file__).resolve().parents[2]
LIB = Path(os.environ.get("FLASH_CUTE_LIB", ROOT / "build/libflash_cute.so")).resolve()


@lru_cache(maxsize=1)
def library():
    lib = c.CDLL(str(LIB))
    for name, ptrs in (("fa_forward", 5), ("fa_backward", 10)):
        fn = getattr(lib, name)
        fn.argtypes = [c.c_void_p] * ptrs + [c.c_int] * 4 + [c.c_void_p]
        fn.restype = c.c_int
    return lib


def check(q, k, v, causal):
    if not isinstance(causal, bool):
        raise TypeError("causal must be bool")
    for t in (q, k, v):
        if (not t.is_cuda or t.device != q.device or t.dtype != torch.bfloat16 or
                t.ndim != 3 or t.size(-1) != 64 or not t.is_contiguous() or t.data_ptr() % 16):
            raise ValueError("expected aligned contiguous CUDA BF16 [B,N,64] on the same device")
    if (q.size(0) != k.size(0) or k.shape != v.shape or not 1 <= q.size(0) <= 65535
            or not 1 <= min(q.size(1), k.size(1)) <= max(q.size(1), k.size(1)) < 2**31 - 64):
        raise ValueError("positive compatible batch and sequence lengths required")


def launch(fn, tensors, q, k, causal):
    with torch.cuda.device(q.device):
        stream = torch.cuda.current_stream(q.device)
        status = fn(*(t.data_ptr() for t in tensors), q.size(0), q.size(1), k.size(1),
                    int(causal), stream.cuda_stream)
        if status:
            raise RuntimeError(f"CUDA launch failed with error {status}")


def forward(q, k, v, causal=False):
    """Raw forward for validation/inference. Returns BF16 O and FP32 log2 partition."""
    check(q, k, v, causal)
    out = torch.empty_like(q)
    lse = torch.empty(q.shape[:2], device=q.device, dtype=torch.float32)
    launch(library().fa_forward, (q,k,v,out,lse), q,k,causal)
    return out, lse


class _Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, causal):
        out, lse = forward(q,k,v,causal)
        ctx.save_for_backward(q,k,v,out,lse)
        ctx.causal = causal
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, do):
        q,k,v,out,lse = ctx.saved_tensors
        do = do.contiguous()
        if do.data_ptr() % 16:
            do = do.clone()
        dq,dk,dv = map(torch.empty_like, (q,k,v))
        delta = torch.empty_like(lse)
        launch(library().fa_backward, (q,k,v,out,lse,do,dq,dk,dv,delta), q,k,ctx.causal)
        return dq,dk,dv,None


def attention(q, k, v, causal=False):
    """Differentiable output. No dropout, top-left causal semantics, first derivative only."""
    return _Attention.apply(q,k,v,causal)
