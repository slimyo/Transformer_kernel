#!/usr/bin/env python3
"""Correctness reference (exact FP32) and backend wrappers for Paged GQA Decode Attention (BF16/FP16 + FP8 E4M3)."""

from __future__ import annotations

import math
import sys
from typing import Any, Callable

import torch

from pathlib import Path
import os
SGLANG_PY = os.environ.get("SGLANG_PY", str(Path(__file__).resolve().parent))
TASK_CSRC = str(Path(__file__).resolve().parents[2] / "src/flashdecoding")
if SGLANG_PY not in sys.path:
    sys.path.insert(0, SGLANG_PY)

FP8_E4M3_MAX = 448.0


def make_paged_inputs(
    kv_lens: list[int],
    h_q: int,
    h_kv: int,
    head_dim: int,
    page_size: int,
    dtype: torch.dtype,
    kv_dtype: str = "same",
    device: str = "cuda",
    seed: int = 42,
    qk_scale: float = 1.0,
    v_scale_mag: float = 1.0,
) -> dict[str, Any]:
    """Build unified NHD paged KV cache `[num_pages, page_size, H_kv, D]` with shuffled page IDs.

    When `kv_dtype == "fp8_e4m3"`, K and V caches are quantized to `torch.float8_e4m3fn` with
    explicit per-tensor scalar `k_scale` and `v_scale` (aligned with FlashInfer & SGLang):
        K_real = k_cache.float() * k_scale
        V_real = v_cache.float() * v_scale
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    B = len(kv_lens)
    num_blocks_per_req = [(L + page_size - 1) // page_size for L in kv_lens]
    max_blocks = max(num_blocks_per_req)
    total_pages = sum(num_blocks_per_req) + 4  # extra unused guard pages to catch OOB reads

    perm = torch.randperm(total_pages, generator=g).tolist()
    block_table = torch.zeros((B, max_blocks), dtype=torch.int32)
    fi_indptr = [0]
    fi_indices: list[int] = []
    fi_last_page_len: list[int] = []

    triton_indptr = [0]
    triton_indices: list[int] = []

    cursor = 0
    for b, L in enumerate(kv_lens):
        nb = num_blocks_per_req[b]
        pages = perm[cursor : cursor + nb]
        cursor += nb
        block_table[b, :nb] = torch.tensor(pages, dtype=torch.int32)
        fi_indices.extend(pages)
        fi_indptr.append(len(fi_indices))
        rem = L % page_size
        fi_last_page_len.append(page_size if rem == 0 else rem)

        triton_indptr.append(triton_indptr[-1] + L)
        for t in range(L):
            triton_indices.append(pages[t // page_size] * page_size + (t % page_size))

    g_cuda = torch.Generator(device=device).manual_seed(seed)
    q = (torch.randn((B, h_q, head_dim), generator=g_cuda, device=device, dtype=torch.float32) * qk_scale).to(dtype)

    if kv_dtype == "fp8_e4m3":
        k_fp32 = torch.randn((total_pages, page_size, h_kv, head_dim), generator=g_cuda, device=device, dtype=torch.float32)
        if qk_scale != 1.0:
            k_fp32.mul_(qk_scale)
        k_scale = absmax_scale(k_fp32)
        k_fp32.div_(k_scale).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX)
        k_cache = k_fp32.to(torch.float8_e4m3fn)
        del k_fp32

        v_fp32 = torch.randn((total_pages, page_size, h_kv, head_dim), generator=g_cuda, device=device, dtype=torch.float32)
        if v_scale_mag != 1.0:
            v_fp32.mul_(v_scale_mag)
        v_scale = absmax_scale(v_fp32)
        v_fp32.div_(v_scale).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX)
        v_cache = v_fp32.to(torch.float8_e4m3fn)
        del v_fp32
        kv_dtype_name = "fp8_e4m3"
    else:
        k_cache = (
            torch.randn((total_pages, page_size, h_kv, head_dim), generator=g_cuda, device=device, dtype=torch.float32)
            .mul_(qk_scale)
        ).to(dtype)
        v_cache = (
            torch.randn((total_pages, page_size, h_kv, head_dim), generator=g_cuda, device=device, dtype=torch.float32)
            .mul_(v_scale_mag)
        ).to(dtype)
        k_scale = 1.0
        v_scale = 1.0
        kv_dtype_name = "bf16" if dtype == torch.bfloat16 else "fp16"

    return dict(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        k_scale=k_scale,
        v_scale=v_scale,
        kv_dtype=kv_dtype_name,
        block_table=block_table.to(device),
        kv_lens=torch.tensor(kv_lens, dtype=torch.int32, device=device),
        kv_lens_list=list(kv_lens),
        page_size=page_size,
        h_q=h_q,
        h_kv=h_kv,
        head_dim=head_dim,
        sm_scale=1.0 / math.sqrt(head_dim),
        fi_indptr=torch.tensor(fi_indptr, dtype=torch.int32, device=device),
        fi_indices=torch.tensor(fi_indices, dtype=torch.int32, device=device),
        fi_last_page_len=torch.tensor(fi_last_page_len, dtype=torch.int32, device=device),
        triton_indptr=torch.tensor(triton_indptr, dtype=torch.int32, device=device),
        triton_indices=torch.tensor(triton_indices, dtype=torch.int32, device=device),
    )


@torch.no_grad()
def paged_gqa_decode_ref(inp: dict[str, Any]) -> torch.Tensor:
    """Exact PyTorch FP32 per-head reference (including exact FP32 dequant for FP8 KV)."""
    q = inp["q"]
    k_cache = inp["k_cache"]
    v_cache = inp["v_cache"]
    k_scale = float(inp.get("k_scale", 1.0))
    v_scale = float(inp.get("v_scale", 1.0))
    block_table = inp["block_table"]
    kv_lens = inp["kv_lens_list"]
    page_size = inp["page_size"]
    B, H_q, D = q.shape
    H_kv = k_cache.shape[2]
    group = H_q // H_kv
    sm_scale = inp["sm_scale"]

    out = torch.empty((B, H_q, D), dtype=torch.float32, device=q.device)
    for b, L in enumerate(kv_lens):
        nb = (L + page_size - 1) // page_size
        pages = block_table[b, :nb].long()
        k = k_cache[pages].reshape(nb * page_size, H_kv, D)[:L].float() * k_scale
        v = v_cache[pages].reshape(nb * page_size, H_kv, D)[:L].float() * v_scale
        qb = q[b].float()
        for hq in range(H_q):
            hkv = hq // group
            scores = torch.matmul(k[:, hkv, :], qb[hq]) * sm_scale
            probs = torch.softmax(scores, dim=0)
            out[b, hq] = torch.matmul(probs, v[:, hkv, :])
    return out.to(q.dtype)


class FlashInferBackend:
    """FlashInfer BatchDecodeWithPagedKVCacheWrapper (kv_layout='NHD', BF16/FP16 & FP8 E4M3)."""

    def __init__(self, use_tensor_cores: bool = False):
        import flashinfer

        self.use_tensor_cores = use_tensor_cores
        self.workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        self.wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            self.workspace,
            kv_layout="NHD",
            use_tensor_cores=use_tensor_cores,
        )
        self._out: torch.Tensor | None = None

    def plan(self, inp: dict[str, Any]) -> None:
        self._out = torch.empty_like(inp["q"])
        self.wrapper.plan(
            inp["fi_indptr"],
            inp["fi_indices"],
            inp["fi_last_page_len"],
            inp["h_q"],
            inp["h_kv"],
            inp["head_dim"],
            inp["page_size"],
            q_data_type=inp["q"].dtype,
            kv_data_type=inp["k_cache"].dtype,
            sm_scale=inp["sm_scale"],
        )

    def run(self, inp: dict[str, Any]) -> torch.Tensor:
        if inp["k_cache"].dtype == torch.float8_e4m3fn:
            return self.wrapper.run(
                inp["q"],
                (inp["k_cache"], inp["v_cache"]),
                k_scale=inp["k_scale"],
                v_scale=inp["v_scale"],
                out=self._out,
            )
        return self.wrapper.run(inp["q"], (inp["k_cache"], inp["v_cache"]), out=self._out)


class TritonBackend:
    """SGLang Triton Paged Decode Attention (zero-copy view of NHD cache; BF16/FP16 & FP8 E4M3)."""

    def __init__(self):
        from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd

        self.fn = decode_attention_fwd
        self._state: dict[str, Any] = {}

    def plan(self, inp: dict[str, Any]) -> None:
        B = inp["q"].shape[0]
        H_q = inp["h_q"]
        D = inp["head_dim"]
        max_L = max(inp["kv_lens_list"])
        if max_L >= 32768:
            splits = 64
        elif max_L >= 8192:
            splits = 32
        elif max_L >= 2048:
            splits = 16
        else:
            splits = 8
        splits = max(1, min(splits, max_L))
        self._state = dict(
            max_splits=splits,
            num_kv_splits=torch.full((B,), splits, dtype=torch.int32, device="cuda"),
            attn_logits=torch.empty((B, H_q, splits, D), dtype=torch.float32, device="cuda"),
            attn_lse=torch.empty((B, H_q, splits), dtype=torch.float32, device="cuda"),
            o=torch.empty_like(inp["q"]),
            k_flat=inp["k_cache"].view(-1, inp["h_kv"], D),
            v_flat=inp["v_cache"].view(-1, inp["h_kv"], D),
        )

    def run(self, inp: dict[str, Any]) -> torch.Tensor:
        s = self._state
        self.fn(
            inp["q"],
            s["k_flat"],
            s["v_flat"],
            s["o"],
            inp["triton_indptr"],
            inp["triton_indices"],
            s["attn_logits"],
            s["attn_lse"],
            s["num_kv_splits"],
            s["max_splits"],
            inp["sm_scale"],
            inp["k_scale"],
            inp["v_scale"],
            page_size=1,
        )
        return s["o"]


class CuteBackend:
    """CuTe C++ Split-KV Paged GQA Decode Attention via TORCH_LIBRARY (V2 isolated build)."""

    def __init__(self, split_mode: str = "wave70"):
        if TASK_CSRC not in sys.path:
            sys.path.insert(0, TASK_CSRC)
        import cute_flashdecoding_ext  # noqa: F401

        self.op = torch.ops.cute_flashdecoding.paged_decode_fwd
        self.fp8_op = getattr(torch.ops.cute_flashdecoding, "paged_decode_fp8_fwd", None)
        self.split_mode = split_mode
        self._state: dict[str, Any] = {}

    def _choose_splits(self, B: int, H_kv: int, D: int, max_L: int, is_fp8: bool = False) -> int:
        if self.split_mode == "v2" and is_fp8:
            tile_n = 64 if D == 128 else 32
            base_ctas = B * H_kv
            max_useful = max(1, (max_L + tile_n - 1) // tile_n)
            if base_ctas >= 210:
                return 1
            if max_L <= 2048:
                target_ctas = 70
            elif max_L <= 8192:
                target_ctas = 140
            else:
                target_ctas = 210 if base_ctas >= 8 else 140
            splits = max(1, target_ctas // base_ctas)
            return min(splits, max_useful, 210)
        tile_n = 32 if (self.split_mode == "v2" and D == 128) else 16
        base_ctas = B * H_kv
        max_useful = max(1, (max_L + tile_n - 1) // tile_n)
        if self.split_mode == "v2" and D == 128 and not is_fp8:
            # D=128 E05a uses 32.0 KiB smem + 80 regs -> up to 3 CTAs/SM (210 CTAs/wave).
            # Use 140 CTAs (2/SM) when base_ctas <= 8 to minimize Stage-2 merge splits and keep >=64 tiles/CTA;
            # Use 210 CTAs (3/SM) when base_ctas >= 16 (e.g., B=4 H_kv=4 -> 13*16=208 CTAs vs 8*16=128!).
            if base_ctas >= 210:
                return 1
            if max_L <= 2048:
                target_ctas = 70
            elif base_ctas >= 16 and max_L >= 16384:
                target_ctas = 210
            else:
                target_ctas = 140
            splits = max(1, target_ctas // base_ctas)
            return min(splits, max_useful, 210)
        if base_ctas >= 140:
            return 1
        target_ctas = 70 if max_L <= 2048 else 140
        splits = max(1, target_ctas // base_ctas)
        return min(splits, max_useful, 140)

    def plan(self, inp: dict[str, Any]) -> None:
        B = inp["q"].shape[0]
        H_q, H_kv, D = inp["h_q"], inp["h_kv"], inp["head_dim"]
        max_L = max(inp["kv_lens_list"])
        is_fp8 = inp["k_cache"].dtype == torch.float8_e4m3fn
        splits = self._choose_splits(B, H_kv, D, max_L, is_fp8=is_fp8)
        self._state = dict(
            num_splits=splits,
            is_fp8=is_fp8,
            out=torch.empty_like(inp["q"]),
            partial_o=torch.empty((B, H_q, splits, D), dtype=torch.float32, device="cuda"),
            partial_lse=torch.empty((B, H_q, splits), dtype=torch.float32, device="cuda"),
        )

    def run(self, inp: dict[str, Any]) -> torch.Tensor:
        s = self._state
        if s["is_fp8"]:
            assert self.fp8_op is not None, "paged_decode_fp8_fwd not yet registered"
            self.fp8_op(
                inp["q"],
                inp["k_cache"],
                inp["v_cache"],
                inp["block_table"],
                inp["kv_lens"],
                s["out"],
                s["partial_o"],
                s["partial_lse"],
                inp["sm_scale"],
                inp["k_scale"],
                inp["v_scale"],
                s["num_splits"],
            )
            return s["out"]
        self.op(
            inp["q"],
            inp["k_cache"],
            inp["v_cache"],
            inp["block_table"],
            inp["kv_lens"],
            s["out"],
            s["partial_o"],
            s["partial_lse"],
            inp["sm_scale"],
            s["num_splits"],
        )
        return s["out"]


def check_close(actual: torch.Tensor, ref: torch.Tensor, dtype: torch.dtype) -> dict[str, Any]:
    assert actual.shape == ref.shape and actual.dtype == ref.dtype, (actual.shape, ref.shape, actual.dtype, ref.dtype)
    finite = bool(torch.isfinite(actual).all().item())
    diff = (actual.float() - ref.float()).abs()
    max_abs = float(diff.max().item())
    tol = 1e-2 if dtype == torch.bfloat16 else 1e-3
    passed = finite and bool(torch.allclose(actual.float(), ref.float(), atol=tol, rtol=tol))
    return dict(passed=passed, finite=finite, max_abs=max_abs, tol=tol)


def absmax_scale(x: torch.Tensor) -> float:
    # A 128K, B=8 FP32 cache can reach 4 GiB. Avoid an equally large abs() temporary.
    lo, hi = torch.aminmax(x)
    return float(max(-lo.item(), hi.item(), 1e-6) / FP8_E4M3_MAX)


def run_correctness_suite(
    backend_name: str,
    make_backend: Callable[[], Any],
    dtypes: tuple[str, ...] = ("bf16", "fp16"),
    kv_dtype: str = "same",
    check_cuda_graph: bool = False,
) -> dict[str, Any]:
    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16}
    # (name, kv_lens, H_q, H_kv, D, page_size, seed, qk_scale, v_scale_mag)
    cases = [
        ("unaligned_1", [1], 16, 2, 256, 16, 42, 1.0, 1.0),
        ("unaligned_17", [17], 16, 2, 256, 16, 42, 1.0, 1.0),
        ("unaligned_2053", [2053], 16, 2, 256, 16, 123, 1.0, 1.0),
        ("unaligned_65537", [65537], 16, 2, 256, 16, 2026, 1.0, 1.0),
        ("varlen_mix", [64, 1025, 8192, 32768], 32, 4, 256, 16, 42, 1.0, 1.0),
        ("page64_varlen", [19, 130, 4097], 16, 2, 256, 64, 123, 1.0, 1.0),
        ("d128_varlen", [64, 2053, 8192], 32, 4, 128, 16, 2026, 1.0, 1.0),
        ("d128_page64_unaligned", [33, 2053], 32, 4, 128, 64, 123, 1.0, 1.0),
        ("high_mag_qk", [128, 2048], 16, 2, 256, 16, 42, 12.0, 6.0 if kv_dtype == "fp8_e4m3" else 1.0),
    ]

    backend = make_backend()
    records = []
    all_passed = True

    for dt_name in dtypes:
        dt = dtype_map[dt_name]
        for cname, kv_lens, hq, hkv, d, ps, seed, qk_scale, v_mag in cases:
            inp = make_paged_inputs(
                kv_lens, hq, hkv, d, ps, dt, kv_dtype=kv_dtype, seed=seed, qk_scale=qk_scale, v_scale_mag=v_mag
            )
            ref = paged_gqa_decode_ref(inp)
            backend.plan(inp)
            out = backend.run(inp)
            torch.cuda.synchronize()
            res = check_close(out, ref, dt)
            rec = dict(
                case=cname,
                dtype=dt_name,
                kv_dtype=inp["kv_dtype"],
                kv_lens=kv_lens,
                geom=[hq, hkv, d],
                page_size=ps,
                **res,
            )
            records.append(rec)
            all_passed = all_passed and res["passed"]
            status = "PASS" if res["passed"] else "FAIL"
            print(
                f"[CORRECTNESS] {backend_name} q={dt_name} kv={inp['kv_dtype']} {cname}: {status} "
                f"(max_abs={res['max_abs']:.6f}, tol={res['tol']})",
                flush=True,
            )

    cg_passed = None
    tc_passed = None
    if check_cuda_graph:
        inp = make_paged_inputs([2048, 8192], 16, 2, 256, 16, torch.bfloat16, kv_dtype=kv_dtype, seed=42)
        backend.plan(inp)
        eager = backend.run(inp).clone()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_buf = backend.run(inp)
        g.replay()
        r1 = out_buf.clone()
        g.replay()
        r2 = out_buf.clone()
        torch.cuda.synchronize()
        cg_passed = bool(torch.equal(r1, r2) and check_close(r1, eager, torch.bfloat16)["passed"])
        all_passed = all_passed and cg_passed
        print(f"[CUDA_GRAPH] {backend_name} kv={kv_dtype}: {'PASS' if cg_passed else 'FAIL'}", flush=True)

        if hasattr(backend, "op"):
            s = backend._state
            if kv_dtype == "fp8_e4m3" and backend.fp8_op is not None:
                def fn(q, k, v, bt, kl, o, po, pl):
                    backend.fp8_op(
                        q, k, v, bt, kl, o, po, pl,
                        inp["sm_scale"], inp["k_scale"], inp["v_scale"], s["num_splits"]
                    )
                    return o
            else:
                def fn(q, k, v, bt, kl, o, po, pl):
                    backend.op(q, k, v, bt, kl, o, po, pl, inp["sm_scale"], s["num_splits"])
                    return o
            compiled = torch.compile(fn, fullgraph=True)
            o_c = torch.empty_like(inp["q"])
            po_c = torch.empty_like(s["partial_o"])
            pl_c = torch.empty_like(s["partial_lse"])
            out_c = compiled(
                inp["q"], inp["k_cache"], inp["v_cache"], inp["block_table"], inp["kv_lens"], o_c, po_c, pl_c
            )
            torch.cuda.synchronize()
            tc_passed = check_close(out_c, eager, torch.bfloat16)["passed"]
            all_passed = all_passed and tc_passed
            print(f"[TORCH_COMPILE fullgraph=True] {backend_name} kv={kv_dtype}: {'PASS' if tc_passed else 'FAIL'}", flush=True)

            # Explicit v_scale single-split (num_splits=1) vs multi-split (Stage-2 Merge) consistency check for FP8
            if kv_dtype == "fp8_e4m3" and backend.fp8_op is not None:
                for d_chk in (128, 256):
                    inp_s = make_paged_inputs([257, 1031], 16, 2, d_chk, 16, torch.bfloat16, kv_dtype="fp8_e4m3", seed=2026, qk_scale=2.0, v_scale_mag=5.0)
                    o1 = torch.empty_like(inp_s["q"])
                    po1 = torch.empty((2, 16, 1, d_chk), dtype=torch.float32, device="cuda")
                    pl1 = torch.empty((2, 16, 1), dtype=torch.float32, device="cuda")
                    backend.fp8_op(inp_s["q"], inp_s["k_cache"], inp_s["v_cache"], inp_s["block_table"], inp_s["kv_lens"],
                                   o1, po1, pl1, inp_s["sm_scale"], inp_s["k_scale"], inp_s["v_scale"], 1)
                    o8 = torch.empty_like(inp_s["q"])
                    po8 = torch.empty((2, 16, 8, d_chk), dtype=torch.float32, device="cuda")
                    pl8 = torch.empty((2, 16, 8), dtype=torch.float32, device="cuda")
                    backend.fp8_op(inp_s["q"], inp_s["k_cache"], inp_s["v_cache"], inp_s["block_table"], inp_s["kv_lens"],
                                   o8, po8, pl8, inp_s["sm_scale"], inp_s["k_scale"], inp_s["v_scale"], 8)
                    torch.cuda.synchronize()
                    split_ok = check_close(o1, o8, torch.bfloat16)["passed"]
                    all_passed = all_passed and split_ok
                    diff_s = float((o1.float() - o8.float()).abs().max().item())
                    print(f"[FP8 V_SCALE SPLIT1 vs SPLIT8] D={d_chk}: {'PASS' if split_ok else 'FAIL'} (max_abs={diff_s:.6f}, v_scale={inp_s['v_scale']:.5f})", flush=True)

    return dict(
        backend=backend_name,
        kv_dtype=kv_dtype,
        passed=all_passed,
        cuda_graph_passed=cg_passed,
        torch_compile_passed=tc_passed,
        cases=records,
    )
