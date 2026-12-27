#!/usr/bin/env python3
"""E05c: SGLang AttentionBackend integration & 32-Layer Continuous CUDA Graph Decode Loop (BF16 D=128/256 + FP8 E4M3).

Tests our V2 CuTe FlashDecoding TORCH_LIBRARY ops (`paged_decode_fwd` & `paged_decode_fp8_fwd`)
inside a real SGLang AttentionBackend subclass against SGLang's native Triton, FlashInfer (CUDA-core),
and FlashInfer-TC decode adapters under identical ForwardBatch / ReqToTokenPool / TokenToKVPool layouts
and mandatory 256 MiB Cold-L2 Flush.
"""

from __future__ import annotations

import json
import math
import statistics as st
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

TASK_DIR = Path(__file__).resolve().parents[2] / "runs"
import os
SGLANG_PY = os.environ.get("SGLANG_PY", str(Path(__file__).resolve().parent))
TASK_CSRC = str(Path(__file__).resolve().parents[2] / "src/flashdecoding")
FD_BENCH = str(Path(__file__).resolve().parent)
OUT_PATH = TASK_DIR / "results" / "E05c_sglang_32l_cg.json"

for p in (SGLANG_PY, TASK_CSRC, FD_BENCH):
    if p not in sys.path:
        sys.path.insert(0, p)

import cute_flashdecoding_ext  # noqa: E402, F401
import flashinfer  # noqa: E402
from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd  # noqa: E402
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend  # noqa: E402
from correctness import make_paged_inputs  # noqa: E402

L2_FLUSH_MIB = 256
EMPIRICAL_PEAK_BW_GB_S = 882.0


def _choose_v2_splits(B: int, H_kv: int, D: int, max_L: int, is_fp8: bool) -> int:
    if is_fp8:
        tile_n = 64 if D == 128 else 32
        base_ctas = B * H_kv
        max_useful = max(1, (max_L + tile_n - 1) // tile_n)
        if base_ctas >= 210:
            return 1
        target_ctas = 70 if max_L <= 2048 else (140 if max_L <= 8192 else (210 if base_ctas >= 8 else 140))
        return min(max(1, target_ctas // base_ctas), max_useful, 210)
    tile_n = 32 if D == 128 else 16
    base_ctas = B * H_kv
    max_useful = max(1, (max_L + tile_n - 1) // tile_n)
    if D == 128:
        if base_ctas >= 210:
            return 1
        if max_L <= 2048:
            target_ctas = 70
        elif base_ctas >= 16 and max_L >= 16384:
            target_ctas = 210
        else:
            target_ctas = 140
        return min(max(1, target_ctas // base_ctas), max_useful, 210)
    if base_ctas >= 140:
        return 1
    target_ctas = 70 if max_L <= 2048 else 140
    return min(max(1, target_ctas // base_ctas), max_useful, 140)


def build_sglang_forward_batch(inp: dict[str, Any], num_layers: int = 1) -> SimpleNamespace:
    k_cache = inp["k_cache"]
    v_cache = inp["v_cache"]
    k_bufs = [k_cache for _ in range(num_layers)]
    v_bufs = [v_cache for _ in range(num_layers)]
    k_flat_bufs = [k_cache.view(-1, inp["h_kv"], inp["head_dim"]) for _ in range(num_layers)]
    v_flat_bufs = [v_cache.view(-1, inp["h_kv"], inp["head_dim"]) for _ in range(num_layers)]

    token_to_kv_pool = SimpleNamespace(
        k_buffer=k_bufs,
        v_buffer=v_bufs,
        k_flat_buffer=k_flat_bufs,
        v_flat_buffer=v_flat_bufs,
        page_size=inp["page_size"],
        dtype=k_cache.dtype,
    )
    req_to_token_pool = SimpleNamespace(req_to_token=inp["block_table"])
    return SimpleNamespace(
        batch_size=inp["q"].shape[0],
        seq_lens=inp["kv_lens"],
        seq_lens_list=inp["kv_lens_list"],
        req_to_token_pool=req_to_token_pool,
        token_to_kv_pool=token_to_kv_pool,
        fi_indptr=inp["fi_indptr"],
        fi_indices=inp["fi_indices"],
        fi_last_page_len=inp["fi_last_page_len"],
        triton_indptr=inp["triton_indptr"],
        triton_indices=inp["triton_indices"],
    )


class SGLangTritonDecodeAdapter(AttentionBackend):
    def __init__(self):
        self.meta: dict[str, Any] = {}

    def init_forward_metadata(self, forward_batch: Any, h_q: int, h_kv: int, d: int, dtype: torch.dtype):
        B = forward_batch.batch_size
        max_L = max(forward_batch.seq_lens_list)
        splits = 64 if max_L >= 32768 else (32 if max_L >= 8192 else 16)
        splits = max(1, min(splits, max_L))
        self.meta = dict(
            max_splits=splits,
            num_kv_splits=torch.full((B,), splits, dtype=torch.int32, device="cuda"),
            attn_logits=torch.empty((B, h_q, splits, d), dtype=torch.float32, device="cuda"),
            attn_lse=torch.empty((B, h_q, splits), dtype=torch.float32, device="cuda"),
            out=torch.empty((B, h_q, d), dtype=dtype, device="cuda"),
        )

    def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=False, **kwargs):
        m = self.meta
        lid = layer.layer_id
        decode_attention_fwd(
            q,
            forward_batch.token_to_kv_pool.k_flat_buffer[lid],
            forward_batch.token_to_kv_pool.v_flat_buffer[lid],
            m["out"],
            forward_batch.triton_indptr,
            forward_batch.triton_indices,
            m["attn_logits"],
            m["attn_lse"],
            m["num_kv_splits"],
            m["max_splits"],
            layer.scaling,
            layer.k_scale_float,
            layer.v_scale_float,
            page_size=1,
        )
        return m["out"]


class SGLangFlashInferDecodeAdapter(AttentionBackend):
    def __init__(self, use_tensor_cores: bool = False):
        self.workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        self.wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            self.workspace, kv_layout="NHD", use_tensor_cores=use_tensor_cores
        )
        self.out: torch.Tensor | None = None
        self.is_fp8: bool = False

    def init_forward_metadata(self, forward_batch: Any, h_q: int, h_kv: int, d: int, dtype: torch.dtype):
        kv_dt = forward_batch.token_to_kv_pool.dtype
        self.is_fp8 = (kv_dt == torch.float8_e4m3fn)
        self.out = torch.empty((forward_batch.batch_size, h_q, d), dtype=dtype, device="cuda")
        self.wrapper.plan(
            forward_batch.fi_indptr,
            forward_batch.fi_indices,
            forward_batch.fi_last_page_len,
            h_q,
            h_kv,
            d,
            forward_batch.token_to_kv_pool.page_size,
            q_data_type=dtype,
            kv_data_type=kv_dt,
            sm_scale=1.0 / math.sqrt(d),
        )

    def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=False, **kwargs):
        lid = layer.layer_id
        kv_pair = (
            forward_batch.token_to_kv_pool.k_buffer[lid],
            forward_batch.token_to_kv_pool.v_buffer[lid],
        )
        if self.is_fp8:
            return self.wrapper.run(
                q, kv_pair, k_scale=layer.k_scale_float, v_scale=layer.v_scale_float, out=self.out
            )
        return self.wrapper.run(q, kv_pair, out=self.out)


class CuteFlashDecodeAttnBackend(AttentionBackend):
    """Custom SGLang AttentionBackend integrating CuTe FlashDecoding V2 (BF16 D=128/256 + FP8 E4M3)."""

    def __init__(self):
        self.op_bf16 = torch.ops.cute_flashdecoding.paged_decode_fwd
        self.op_fp8 = torch.ops.cute_flashdecoding.paged_decode_fp8_fwd
        self.meta: dict[str, Any] = {}

    def init_forward_metadata(self, forward_batch: Any, h_q: int, h_kv: int, d: int, dtype: torch.dtype):
        B = forward_batch.batch_size
        max_L = max(forward_batch.seq_lens_list)
        is_fp8 = (forward_batch.token_to_kv_pool.dtype == torch.float8_e4m3fn)
        splits = _choose_v2_splits(B, h_kv, d, max_L, is_fp8=is_fp8)
        self.meta = dict(
            num_splits=splits,
            is_fp8=is_fp8,
            out=torch.empty((B, h_q, d), dtype=dtype, device="cuda"),
            partial_o=torch.empty((B, h_q, splits, d), dtype=torch.float32, device="cuda"),
            partial_lse=torch.empty((B, h_q, splits), dtype=torch.float32, device="cuda"),
        )

    def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=False, **kwargs):
        m = self.meta
        lid = layer.layer_id
        if m["is_fp8"]:
            self.op_fp8(
                q,
                forward_batch.token_to_kv_pool.k_buffer[lid],
                forward_batch.token_to_kv_pool.v_buffer[lid],
                forward_batch.req_to_token_pool.req_to_token,
                forward_batch.seq_lens,
                m["out"],
                m["partial_o"],
                m["partial_lse"],
                layer.scaling,
                layer.k_scale_float,
                layer.v_scale_float,
                m["num_splits"],
            )
        else:
            self.op_bf16(
                q,
                forward_batch.token_to_kv_pool.k_buffer[lid],
                forward_batch.token_to_kv_pool.v_buffer[lid],
                forward_batch.req_to_token_pool.req_to_token,
                forward_batch.seq_lens,
                m["out"],
                m["partial_o"],
                m["partial_lse"],
                layer.scaling,
                m["num_splits"],
            )
        return m["out"]


def time_cold_l2(fn, l2_buf: torch.Tensor, warmup: int = 8, iters: int = 25) -> float:
    for _ in range(warmup):
        l2_buf.zero_()
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        l2_buf.zero_()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000.0)
    return st.median(ts)


def main() -> None:
    torch.cuda.set_device(0)
    l2_buf = torch.empty(L2_FLUSH_MIB * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")

    be_triton = SGLangTritonDecodeAdapter()
    be_fi = SGLangFlashInferDecodeAdapter(use_tensor_cores=False)
    be_fi_tc = SGLangFlashInferDecodeAdapter(use_tensor_cores=True)
    be_cute = CuteFlashDecodeAttnBackend()

    # 32-Layer Continuous CUDA Graph Decode Loop (BF16 D=128/256 & FP8 E4M3 D=128/256)
    cg32_configs = [
        ("same",     16, 2, 256, 16, 1, 32768),
        ("same",     32, 4, 256, 16, 1, 32768),
        ("same",     32, 4, 128, 16, 1, 32768),
        ("same",     32, 4, 128, 16, 4, 32768),
        ("fp8_e4m3", 16, 2, 256, 16, 1, 32768),
        ("fp8_e4m3", 32, 4, 256, 16, 1, 32768),
        ("fp8_e4m3", 32, 4, 128, 16, 1, 32768),
        ("fp8_e4m3", 32, 4, 128, 16, 4, 32768),
    ]

    NUM_LAYERS = 32
    cg32_results = []
    all_passed = True

    for kv_dt, hq, hkv, d, ps, B, L in cg32_configs:
        inp = make_paged_inputs([L] * B, hq, hkv, d, ps, torch.bfloat16, kv_dtype=kv_dt, seed=42)
        fb = build_sglang_forward_batch(inp, num_layers=NUM_LAYERS)
        layers = [
            SimpleNamespace(
                layer_id=i,
                scaling=inp["sm_scale"],
                k_scale_float=inp["k_scale"],
                v_scale_float=inp["v_scale"],
            )
            for i in range(NUM_LAYERS)
        ]

        timings = {}
        outs = {}
        for name, be in (
            ("sglang_triton", be_triton),
            ("sglang_flashinfer", be_fi),
            ("sglang_flashinfer_tc", be_fi_tc),
            ("sglang_cute_v2", be_cute),
        ):
            be.init_forward_metadata(fb, hq, hkv, d, torch.bfloat16)
            for ly in layers:
                be.forward_decode(inp["q"], None, None, ly, fb)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for ly in layers:
                    o_cg = be.forward_decode(inp["q"], None, None, ly, fb)
            g.replay()
            r1 = o_cg.clone()
            g.replay()
            r2 = o_cg.clone()
            torch.cuda.synchronize()
            if name == "sglang_cute_v2":
                assert torch.equal(r1, r2), f"CUDA Graph non-deterministic for {kv_dt} ({hq}/{hkv}/{d})"
            outs[name] = r1
            timings[name] = time_cold_l2(lambda g=g: g.replay(), l2_buf, warmup=5, iters=20)
            del g

        err_fi = float((outs["sglang_cute_v2"].float() - outs["sglang_flashinfer"].float()).abs().max().item())
        err_fi_tc = float((outs["sglang_cute_v2"].float() - outs["sglang_flashinfer_tc"].float()).abs().max().item())
        err_tri = float((outs["sglang_cute_v2"].float() - outs["sglang_triton"].float()).abs().max().item())
        passed = bool(
            torch.allclose(outs["sglang_cute_v2"].float(), outs["sglang_flashinfer_tc"].float(), atol=1e-2, rtol=1e-2)
        )
        all_passed = all_passed and passed
        assert passed, f"Mismatch vs flashinfer_tc: err_fi_tc={err_fi_tc}"

        rec = dict(
            num_layers=NUM_LAYERS,
            kv_dtype=inp["kv_dtype"],
            geom=[hq, hkv, d],
            page_size=ps,
            B=B,
            L=L,
            sglang_triton_32l_us=round(timings["sglang_triton"], 1),
            sglang_flashinfer_32l_us=round(timings["sglang_flashinfer"], 1),
            sglang_flashinfer_tc_32l_us=round(timings["sglang_flashinfer_tc"], 1),
            sglang_cute_v2_32l_us=round(timings["sglang_cute_v2"], 1),
            per_layer_cute_us=round(timings["sglang_cute_v2"] / NUM_LAYERS, 2),
            speedup_vs_triton=round(timings["sglang_triton"] / timings["sglang_cute_v2"], 3),
            speedup_vs_fi=round(timings["sglang_flashinfer"] / timings["sglang_cute_v2"], 3),
            speedup_vs_fi_tc=round(timings["sglang_flashinfer_tc"] / timings["sglang_cute_v2"], 3),
            max_err_vs_fi=round(err_fi, 6),
            max_err_vs_fi_tc=round(err_fi_tc, 6),
            max_err_vs_triton=round(err_tri, 6),
            passed=passed,
        )
        cg32_results.append(rec)
        print(
            f"[32L-CG] kv={inp['kv_dtype']:8s} ({hq}/{hkv}/{d}) B={B} L={L}: "
            f"cute_v2={timings['sglang_cute_v2']:.1f}us ({timings['sglang_cute_v2']/NUM_LAYERS:.1f}us/L) | "
            f"tri={timings['sglang_triton']:.1f}us ({rec['speedup_vs_triton']:.2f}x) | "
            f"fi={timings['sglang_flashinfer']:.1f}us ({rec['speedup_vs_fi']:.2f}x) | "
            f"fi_tc={timings['sglang_flashinfer_tc']:.1f}us ({rec['speedup_vs_fi_tc']:.2f}x) | "
            f"err_fi_tc={err_fi_tc:.5f}",
            flush=True,
        )
        del inp, fb
        torch.cuda.empty_cache()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_PATH.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            dict(
                tag="E05c_sglang_32l_cg",
                timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                gpu=torch.cuda.get_device_name(0),
                l2_flush_mib=L2_FLUSH_MIB,
                all_passed=all_passed,
                cuda_graph_32layer_loop=cg32_results,
            ),
            indent=2,
            allow_nan=False,
        )
    )
    tmp.replace(OUT_PATH)
    print(f"[DONE] Saved {OUT_PATH} (all_passed={all_passed})", flush=True)


if __name__ == "__main__":
    main()
