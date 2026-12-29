"""与 dsl/flash_attn_autograd.py 同接口。D64 BF16 训练默认 v2，另有独立 GQA 前向。

flash_fwd_cute 返回 O、L2。flash_attn_func 只返回 O，默认使用分块 torch 反向；
use_cute_bwd() 选择 C++ 分离版，use_cute_bwd(fused=True) 选择融合版。
两种 C++ 反向也可直接调用。所有发射使用 Q 所在设备的 PyTorch 当前流。
"""
# [M2 5070 Ti] B1 4K 因果 BF16 D64，v0 → v1 → v2 融合前反向 387.440 → 273.952 → 205.344 μs。
# dQ 长等待 7.70% → 1.70% → 0.86%。TMA 单线程等待降低此比例，但核时间略升，详见 EVOLUTION.md。
import ctypes as c
from functools import lru_cache, partial
from contextvars import ContextVar
import os
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable

# DSL 包装层延迟导入 cutlass。共用输入检查、视图整理与 torch 参考，不触发 DSL JIT。
from .dsl.flash_attn_autograd import (
    HEAD_DIM, LN2, LOG2E, _check_inputs, _parse_env_kw, _prep, flash_bwd_tiled_torch,
)

ROOT = Path(__file__).resolve().parents[2]
LIB = Path(os.environ.get("FLASH_CUTE_LIB", ROOT / "build/libflash_cute.so")).resolve()


class _Config(c.Structure):
    # 与 forward.cu 的 Config 顺序一致。只在 CPU 侧读一次，按值传入核函数。
    _fields_ = [(name, c.c_int) for name in (
        "bq", "bk", "stages", "reverse_blocks", "ilp_reduce", "lazy_rescale",
        "alias_q", "smem_slack", "use_swizzle")]


@lru_cache(maxsize=1)
def library():
    lib = c.CDLL(str(LIB))
    for fn, ptrs, extra in ((lib.flash_fwd_cute, 5, [c.POINTER(_Config)]),
                            (lib.flash_bwd_cute, 11, [])):
        fn.argtypes = [c.c_void_p]*ptrs + [c.c_int]*4 + extra + [c.c_void_p]
        fn.restype = c.c_int
    return lib


def _config(*, bq=64, bk=64, stages=2, reverse_blocks=True, ilp_reduce=False,
            lazy_rescale=False, alias_q=False, smem_slack=1024, use_swizzle=True,
            use_pred=True, zero_fill=True):
    if (bq,bk) not in {(32,32), (64,32), (64,64), (128,64), (128,128)}:
        raise ValueError("tile not compiled, see dsl/sweep_tiles.py")
    if stages not in (1,2,3) or not 0 <= smem_slack <= 1024:
        raise ValueError("expected 1–3 stages and 0–1024 bytes of slack")
    if alias_q and (bq != bk or stages != 2):
        raise ValueError("alias_q requires bq=bk and stages=2")
    if not use_swizzle and (bq,bk) != (64,64):
        raise ValueError("unswizzled specialization requires bq=bk=64")
    if not use_pred or not zero_fill:
        raise ValueError("C++ always protects and zero-fills tail rows")
    return _Config(bq,bk,stages,reverse_blocks,ilp_reduce,lazy_rescale,
                   alias_q,smem_slack,use_swizzle)


# ================= 版本和历史扫参分开管理。反向绑定前向时的版本 =================
_VERSION = ContextVar("flash_version", default="v2")
_CUSTOM = bool(_parse_env_kw())
_FWD = _config(**_parse_env_kw())


def set_version(version="v2"):
    """仅影响当前上下文新建的调用，不切换已经创建的 runner 或计算图。"""
    if version not in ("v0","v1","v2"):
        raise ValueError(f"unknown FlashAttention version {version!r}")
    _VERSION.set(version)


def _ops(version):
    from transformer_kernel import get_ops
    return get_ops(version)


def flash_prefill(q,k,v,causal=False,*,cu_seqlens_q=None,cu_seqlens_k=None,
                  max_seqlen_q=0,max_seqlen_k=0,bottom_right=None):
    """v2 推理。4D [B,N,H,D] 或 packed [T,H,D]，返回 O 与同顺序 FP32 L2。"""
    if _VERSION.get() != "v2":
        raise ValueError("GQA prefill requires v2")
    return _ops("v2").flash_fwd(q,k,v,causal,cu_seqlens_q,cu_seqlens_k,
                                max_seqlen_q,max_seqlen_k,bottom_right)


def set_fwd_config(**kw):
    """按 DSL 同名参数选预编译布局。无参数恢复默认；已创建的 runner 保留旧配置。"""
    global _FWD, _CUSTOM
    _FWD = _config(**kw)
    _CUSTOM = bool(kw)


def _check(Q, K, V, is_causal):
    _check_inputs(Q, K, V)
    if not isinstance(is_causal, bool):
        raise TypeError("is_causal must be bool")
    if Q.device != K.device or Q.device != V.device:
        raise ValueError("Q/K/V must be on the same CUDA device")
    if not 1 <= Q.size(0) <= 65535 or max(Q.size(1), K.size(1)) >= 2**31 - 128:
        raise ValueError("batch or sequence length exceeds kernel limits")


def _bind(fn, tensors, is_causal, *extra):
    # 闭包保留整理后的张量，避免临时 contiguous/clone 的存储在下一次 run 前被释放。
    Q, K = tensors[:2]
    args = (*(x.data_ptr() if x is not None else None for x in tensors),
            Q.size(0), Q.size(1), K.size(1), int(is_causal), *extra)

    def run():
        with torch.cuda.device(tensors[0].device):
            stream = torch.cuda.current_stream()
            status = fn(*args, stream.cuda_stream)
            if status:
                raise RuntimeError(f"{fn.__name__} launch failed with CUDA error {status}")

    return run


def make_fwd_runner(Q, K, V, is_causal=False):
    """返回 (run, O, L2)。run() 复用输入与输出缓冲；视图若需拷贝，在建 runner 时完成。"""
    _check(Q, K, V, is_causal)
    Q, K, V = map(_prep, (Q,K,V))
    O = torch.empty_like(Q)
    L2 = torch.empty(Q.shape[:2], device=Q.device, dtype=torch.float32)
    # (1) 显式 DSL tile 扫描使用 v0 的 Config ABI。无覆盖参数时选用独立的版本符号。
    version = _VERSION.get()
    if version == "v0" or _CUSTOM:
        run = _bind(library().flash_fwd_cute, (Q,K,V,O,L2), is_causal, c.pointer(_FWD))
    else:
        _ops(version)
        fn = getattr(torch.ops.transformer_kernel, f"fa_{version}_out")
        run = partial(fn,Q,K,V,is_causal,O,L2)
    return run, O, L2


def flash_fwd_cute(Q, K, V, is_causal=False):
    """返回 BF16 O[B,Nq,64] 与 FP32 L2[B,Nq]，因果掩码左上对齐。"""
    version = _VERSION.get()
    if not _CUSTOM and version != "v0":
        _check(Q,K,V,is_causal)
        return _ops(version).flash_fwd(Q,K,V,is_causal)
    run, O, L2 = make_fwd_runner(Q,K,V,is_causal)
    run()
    return O, L2


def _backward(Q, K, V, O, L2, dO, is_causal, need, fused, version=None):
    _check(Q, K, V, is_causal)
    if len(need) != 3 or not all(isinstance(v, bool) for v in need):
        raise ValueError("need must contain three booleans")
    for t, shape, dtype in ((O,Q.shape,Q.dtype), (dO,Q.shape,Q.dtype),
                            (L2,Q.shape[:2],torch.float32)):
        if t.device != Q.device or t.shape != shape or t.dtype != dtype:
            raise ValueError("incompatible O, L2 or dO")
    if not any(need):
        return None, None, None
    # (2) 新版一次 dispatcher 调用提交所有梯度，未请求项保持 DSL 的 None 约定。
    version = version or _VERSION.get()
    if version != "v0":
        grads = _ops(version).flash_bwd(Q,K,V,O,L2,dO,is_causal,fused)
        return tuple(t if requested else None for t,requested in zip(grads,need))
    Q, K, V, O, L2, dO = map(_prep, (Q,K,V,O,L2,dO))
    dQ = torch.empty_like(Q) if need[0] and not fused else None
    dK = torch.empty_like(K) if need[1] else None
    dV = torch.empty_like(V) if need[2] else None
    delta = torch.empty_like(L2)
    dQacc = torch.zeros_like(Q, dtype=torch.float32) if need[0] and fused else None
    tensors = (Q,K,V,O,L2,dO,dQ,dK,dV,delta,dQacc)
    _bind(library().flash_bwd_cute, tensors, is_causal)()
    if dQacc is not None:
        dQ = dQacc.mul_(HEAD_DIM ** -0.5).to(Q.dtype)
    return dQ, dK, dV


def flash_bwd_cute(Q, K, V, O, L2, dO, is_causal=False, *, need=(True, True, True)):
    """分离的 dQ、dKV 核各自独占输出行。未请求项返回 None。"""
    return _backward(Q,K,V,O,L2,dO,is_causal,need,False)


def flash_bwd_cute_fused(Q, K, V, O, L2, dO, is_causal=False, *, need=(True, True, True)):
    """共用 dS，FP32 atomicAdd 累加 dQ；浮点加法顺序可能变化。"""
    return _backward(Q,K,V,O,L2,dO,is_causal,need,True)


_BWD_IMPL = flash_bwd_tiled_torch


def set_backward_impl(fn):
    global _BWD_IMPL
    _BWD_IMPL = fn


def use_cute_bwd(fused: bool = False):
    set_backward_impl(flash_bwd_cute_fused if fused else flash_bwd_cute)


def use_torch_bwd():
    set_backward_impl(flash_bwd_tiled_torch)


def use_reference_bwd(flash_bwd_tiled):
    """接入使用自然对数 LSE 的外部反向实现。"""
    def impl(Q, K, V, O, L2, dO, is_causal=False, *, need=(True, True, True)):
        return flash_bwd_tiled(Q,K,V,O,L2*LN2,dO,is_causal)
    set_backward_impl(impl)


class FlashAttnFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        O, L2 = flash_fwd_cute(Q,K,V,is_causal)
        ctx.save_for_backward(Q,K,V,O,L2)
        ctx.is_causal = is_causal
        # (3) 捕获当前版本。两张计算图允许交错反传，用户自定义的 backward 仍按原接口调用。
        if _BWD_IMPL is flash_bwd_cute or _BWD_IMPL is flash_bwd_cute_fused:
            ctx.bwd = partial(_backward, fused=_BWD_IMPL is flash_bwd_cute_fused, version=_VERSION.get())
        else:
            ctx.bwd = _BWD_IMPL
        return O

    @staticmethod
    @once_differentiable
    def backward(ctx, dO):
        need = ctx.needs_input_grad[:3]
        grads = ctx.bwd(*ctx.saved_tensors, dO.contiguous(), ctx.is_causal, need=need)
        return (*grads, None)


def flash_attn_func(q, k, v, causal=False):
    """可求一阶导的入口，返回 O。前向时确定本张计算图使用的反向实现。"""
    return FlashAttnFunction.apply(q,k,v,causal)
