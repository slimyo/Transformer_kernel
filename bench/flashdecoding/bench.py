#!/usr/bin/env python3
"""Cold-L2 (256 MiB Flush) microbenchmark harness for CuTe FlashDecoding V2 (D=128 + FP8 E4M3) on sm_120."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics as st
import time
from pathlib import Path
from typing import Any

import torch

from correctness import (
    CuteBackend,
    FlashInferBackend,
    TritonBackend,
    check_close,
    make_paged_inputs,
    paged_gqa_decode_ref,
    run_correctness_suite,
)

TASK_DIR = Path(__file__).resolve().parents[2] / "runs"
L2_FLUSH_MIB = 256
EMPIRICAL_PEAK_BW_GB_S = 882.0

# Suite definitions: (H_q, H_kv, D, page_size, q_dtype, kv_dtype, B_list, L_list)
SUITES: dict[str, list[tuple[int, int, int, int, str, str, list[int], list[int]]]] = {
    # Full BF16/FP16 matrix (V1 58 points + D=128 B=2 coverage -> 63 points)
    "bf16_fp16_full": [
        (16, 2, 256, 16, "bf16", "same", [1, 2, 4, 8], [2048, 8192, 32768, 65536, 131072]),
        (32, 4, 256, 16, "bf16", "same", [1, 2, 4, 8], [2048, 8192, 32768, 65536, 131072]),
        (32, 4, 128, 16, "bf16", "same", [1, 2, 4], [2048, 8192, 32768, 65536, 131072]),
        (16, 2, 256, 64, "bf16", "same", [1, 4], [32768, 131072]),
        (16, 2, 256, 16, "fp16", "same", [1, 4], [32768, 131072]),
    ],
    # Focused Phase A V1 regression & D=128 baseline verification (fast & targeted)
    "v1_d128_regression": [
        (32, 4, 128, 16, "bf16", "same", [1, 2, 4], [2048, 8192, 32768, 65536, 131072]),
        (32, 4, 128, 64, "bf16", "same", [1, 4], [32768, 131072]),
        (32, 4, 128, 16, "fp16", "same", [1, 4], [32768, 131072]),
        (16, 2, 256, 16, "bf16", "same", [1, 4], [32768, 65536, 131072]),
        (32, 4, 256, 16, "bf16", "same", [1, 4], [32768, 65536, 131072]),
    ],
    # Full FP8 E4M3 Paged KV matrix (D=256 & D=128, ps=16/64, BF16/FP16 Q)
    "fp8_full": [
        (16, 2, 256, 16, "bf16", "fp8_e4m3", [1, 2, 4, 8], [2048, 8192, 32768, 65536, 131072]),
        (32, 4, 256, 16, "bf16", "fp8_e4m3", [1, 2, 4, 8], [2048, 8192, 32768, 65536, 131072]),
        (32, 4, 128, 16, "bf16", "fp8_e4m3", [1, 2, 4], [2048, 8192, 32768, 65536, 131072]),
        (16, 2, 256, 64, "bf16", "fp8_e4m3", [1, 4], [32768, 131072]),
        (32, 4, 128, 64, "bf16", "fp8_e4m3", [1, 4], [32768, 131072]),
        (16, 2, 256, 16, "fp16", "fp8_e4m3", [1, 4], [32768, 131072]),
        (32, 4, 128, 16, "fp16", "fp8_e4m3", [1, 4], [32768, 131072]),
    ],
    # Focused Phase A FP8 E00 baseline (covers all key D=256 & D=128 long-context points)
    "fp8_e00": [
        (16, 2, 256, 16, "bf16", "fp8_e4m3", [1, 2, 4], [8192, 32768, 65536, 131072]),
        (32, 4, 256, 16, "bf16", "fp8_e4m3", [1, 4], [8192, 32768, 65536, 131072]),
        (32, 4, 128, 16, "bf16", "fp8_e4m3", [1, 2, 4], [8192, 32768, 65536, 131072]),
        (16, 2, 256, 64, "bf16", "fp8_e4m3", [1, 4], [32768, 131072]),
        (32, 4, 128, 64, "bf16", "fp8_e4m3", [1, 4], [32768, 131072]),
        (16, 2, 256, 16, "fp16", "fp8_e4m3", [1, 4], [32768, 131072]),
        (32, 4, 128, 16, "fp16", "fp8_e4m3", [1, 4], [32768, 131072]),
    ],
}


def measure_dram_copy_bw(l2_buf: torch.Tensor) -> float:
    """Standalone 256 MiB device-to-device copy bandwidth reference (GB/s)."""
    dst = torch.empty_like(l2_buf)
    for _ in range(5):
        dst.copy_(l2_buf)
    torch.cuda.synchronize()
    times_ms = []
    for _ in range(20):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        dst.copy_(l2_buf)
        e.record()
        torch.cuda.synchronize()
        times_ms.append(s.elapsed_time(e))
    del dst
    med_s = st.median(times_ms) * 1e-3
    total_bytes = 2.0 * l2_buf.numel() * l2_buf.element_size()
    return (total_bytes / med_s) / 1e9


def bench_point(
    backend: Any,
    inp: dict[str, Any],
    l2_buf: torch.Tensor,
    warmup: int = 10,
    iters: int = 30,
    verify: bool = True,
) -> dict[str, Any]:
    backend.plan(inp)
    # Bind the FP32 checks to this exact page table and format, outside the events.
    if verify:
        ref = paged_gqa_decode_ref(inp)
        pre = check_close(backend.run(inp), ref, inp["q"].dtype)
        if not pre["passed"]:
            raise ValueError(("before timing", pre))
    for _ in range(warmup):
        l2_buf.zero_()
        backend.run(inp)
    torch.cuda.synchronize()

    times_us: list[float] = []
    for _ in range(iters):
        l2_buf.zero_()
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        actual = backend.run(inp)
        ev_e.record()
        torch.cuda.synchronize()
        times_us.append(ev_s.elapsed_time(ev_e) * 1000.0)

    if verify:
        post = check_close(actual, ref, inp["q"].dtype)
        if not post["passed"]:
            raise ValueError(("after timing", post))
    med_us = st.median(times_us)
    q = st.quantiles(times_us, n=10, method="inclusive")
    cv = st.stdev(times_us) / st.mean(times_us) if st.mean(times_us) > 0 else 0.0

    B = len(inp["kv_lens_list"])
    sum_L = sum(inp["kv_lens_list"])
    H_q, H_kv, D = inp["h_q"], inp["h_kv"], inp["head_dim"]
    qo_bytes = inp["q"].element_size()
    kv_bytes = inp["k_cache"].element_size()
    eff_bytes = 2 * sum_L * H_kv * D * kv_bytes + 2 * B * H_q * D * qo_bytes
    eff_bw_gb_s = (eff_bytes / (med_us * 1e-6)) / 1e9
    pct_roofline = (eff_bw_gb_s / EMPIRICAL_PEAK_BW_GB_S) * 100.0

    return dict(
        B=B,
        L=inp["kv_lens_list"][0],
        H_q=H_q,
        H_kv=H_kv,
        D=D,
        page_size=inp["page_size"],
        dtype="bf16" if inp["q"].dtype == torch.bfloat16 else "fp16",
        kv_dtype=inp["kv_dtype"],
        eff_bytes=eff_bytes,
        check=pre if verify else None,
        post=post if verify else None,
        us=times_us,
        median_us=round(med_us, 3),
        p10_us=round(q[0], 3),
        p90_us=round(q[-1], 3),
        cv=round(cv, 4),
        eff_bw_gb_s=round(eff_bw_gb_s, 2),
        pct_roofline=round(pct_roofline, 2),
    )


def get_backend_factory(name: str):
    if name == "triton":
        return lambda: TritonBackend()
    if name == "flashinfer":
        return lambda: FlashInferBackend(use_tensor_cores=False)
    if name == "flashinfer_tc":
        return lambda: FlashInferBackend(use_tensor_cores=True)
    if name == "cute_v1":
        return lambda: CuteBackend(split_mode="wave70")
    if name == "cute_v2":
        return lambda: CuteBackend(split_mode="v2")
    raise ValueError(f"Unknown backend: {name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--suite", required=True, choices=list(SUITES.keys()))
    ap.add_argument("--backends", nargs="+", required=True)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--allow-speed-ref", nargs="*", default=[], help="External baselines allowed to record speed even if unscaled FP8 fails strict FP32 tol (e.g. triton)")
    args = ap.parse_args()
    if not args.tag.isidentifier():
        ap.error("tag must be an identifier")

    torch.cuda.set_device(0)
    l2_buf = torch.empty(L2_FLUSH_MIB * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")
    dram_copy_bw = measure_dram_copy_bw(l2_buf)
    print(f"[ENV] GPU0={torch.cuda.get_device_name(0)} L2_flush={L2_FLUSH_MIB}MiB copy_bw={dram_copy_bw:.2f} GB/s", flush=True)

    groups = SUITES[args.suite]
    kv_mode = "fp8_e4m3" if any(g[5] == "fp8_e4m3" for g in groups) else "same"
    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16}

    out_data: dict[str, Any] = dict(
        tag=args.tag,
        source_sha256={name: hashlib.sha256((TASK_DIR.parent / name).read_bytes()).hexdigest()
                       for name in ("bench/flashdecoding/bench.py", "bench/flashdecoding/correctness.py",
                                    "src/flashdecoding/flash_decoding_cute.cu", "src/flashdecoding/setup.py")},
        seed=42,
        suite=args.suite,
        kv_mode=kv_mode,
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        gpu=torch.cuda.get_device_name(0),
        l2_flush_mib=L2_FLUSH_MIB,
        empirical_peak_bw_gb_s=EMPIRICAL_PEAK_BW_GB_S,
        measured_copy_bw_gb_s=round(dram_copy_bw, 2),
        warmup=args.warmup,
        iters=args.iters,
        backends={},
    )

    for bname in args.backends:
        print(f"\n=== Correctness ({kv_mode}): {bname} ===", flush=True)
        factory = get_backend_factory(bname)
        corr = run_correctness_suite(
            bname,
            factory,
            dtypes=("bf16", "fp16"),
            kv_dtype=kv_mode,
            check_cuda_graph=bname.startswith("cute"),
        )
        speed_ref_only = (not corr["passed"]) and (bname in args.allow_speed_ref) and (not bname.startswith("cute"))
        if not corr["passed"] and not speed_ref_only:
            print(f"[ERROR] {bname} failed correctness; skipping benchmark!", flush=True)
            out_data["backends"][bname] = dict(correctness=corr, speed_ref_only=False, points=[])
            continue
        if speed_ref_only:
            print(f"[WARN] {bname} marked speed_ref_only (external baseline fails strict FP32 FP8 tol due to unscaled Q/P FP8 cast).", flush=True)

        print(f"\n=== Benchmark ({args.suite}, Cold L2 = {L2_FLUSH_MIB} MiB): {bname} ===", flush=True)
        backend = factory()
        pts = []
        for hq, hkv, d, ps, dt_name, kv_dt, b_list, l_list in groups:
            dt = dtype_map[dt_name]
            for B in b_list:
                for L in l_list:
                    inp = make_paged_inputs([L] * B, hq, hkv, d, ps, dt, kv_dtype=kv_dt, seed=42)
                    rec = bench_point(backend, inp, l2_buf, warmup=args.warmup, iters=args.iters,
                                      verify=not speed_ref_only)
                    pts.append(rec)
                    print(
                        f"[{bname}] q={dt_name} kv={rec['kv_dtype']} ({hq},{hkv},{d}) ps={ps} B={B} L={L}: "
                        f"{rec['median_us']:.1f} us | {rec['eff_bw_gb_s']:.1f} GB/s ({rec['pct_roofline']:.1f}%) cv={rec['cv']:.4f}",
                        flush=True,
                    )
                    del inp
            torch.cuda.empty_cache()

        out_data["backends"][bname] = dict(correctness=corr, speed_ref_only=speed_ref_only, points=pts)

    out_path = TASK_DIR / "results" / f"{args.tag}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out_data, indent=2, allow_nan=False))
    tmp.replace(out_path)
    print(f"\n[DONE] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
