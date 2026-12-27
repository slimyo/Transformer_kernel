"""Benchmark harness for Qwen4 Partial Interleaved M-RoPE (SPEC-compliant: CUDA events + L2 flush)."""
import argparse
import json
import os
import statistics
import time
import torch

from correctness import (
    HEAD_SIZE,
    MAX_POS,
    ROTARY_DIM,
    DTYPES,
    TOLS,
    WORKLOADS,
    build_cos_sin_cache_fp32,
    make_runner,
    reference_partial_mrope,
)


def measure(run_fn, positions, q, k, warmup=20, iters=100, flush_l2=True):
    l2_buf = torch.empty(256 * 1024 * 1024 // 4, device="cuda", dtype=torch.float32) if flush_l2 else None
    for _ in range(warmup):
        run_fn(positions, q, k)
    torch.cuda.synchronize()

    times_us = []
    for _ in range(iters):
        if l2_buf is not None:
            l2_buf.zero_()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        run_fn(positions, q, k)
        e.record()
        e.synchronize()
        times_us.append(s.elapsed_time(e) * 1000.0)

    times_us.sort()
    med = statistics.median(times_us)
    mean = statistics.mean(times_us)
    stdev = statistics.stdev(times_us) if len(times_us) > 1 else 0.0
    p10 = times_us[int(0.1 * len(times_us))]
    p90 = times_us[int(0.9 * len(times_us))]
    cv = (stdev / mean * 100.0) if mean > 0 else 0.0
    return {"median_us": med, "p10_us": p10, "p90_us": p90, "cv_pct": cv}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--impl", choices=["sgl_mrope", "sgl_triton", "custom"], required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--no-flush", action="store_true")
    args = parser.parse_args()

    cos_sin_fp32 = build_cos_sin_cache_fp32()
    runners = {}
    results = {
        "impl": args.impl,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "device": torch.cuda.get_device_name(0),
        "warmup": args.warmup,
        "iters": args.iters,
        "flush_l2": not args.no_flush,
        "workloads": {},
    }

    for wid, n, pos_ndim, hq, hkv, dt_str in WORKLOADS:
        dt = DTYPES[dt_str]
        atol, rtol = TOLS[dt_str]
        if dt_str not in runners:
            runners[dt_str] = make_runner(args.impl, dt, cos_sin_fp32)
        run_fn = runners[dt_str]

        torch.manual_seed(42)
        if pos_ndim == 2:
            positions = torch.randint(0, MAX_POS, (3, n), device="cuda", dtype=torch.int64)
        else:
            positions = torch.randint(0, MAX_POS, (n,), device="cuda", dtype=torch.int64)

        q0 = torch.randn(n, hq * HEAD_SIZE, device="cuda", dtype=dt)
        k0 = torch.randn(n, hkv * HEAD_SIZE, device="cuda", dtype=dt)

        # Correctness binding per AGENTS.md hard rule C
        ref_q, ref_k = reference_partial_mrope(positions, q0, k0, cos_sin_fp32)
        qc, kc = q0.clone(), k0.clone()
        oq, ok_t = run_fn(positions, qc, kc)
        torch.cuda.synchronize()
        ok = (
            torch.isfinite(oq).all().item()
            and torch.isfinite(ok_t).all().item()
            and torch.allclose(oq, ref_q, atol=atol, rtol=rtol)
            and torch.allclose(ok_t, ref_k, atol=atol, rtol=rtol)
            and torch.equal(
                oq.view(n, hq, HEAD_SIZE)[..., ROTARY_DIM:],
                q0.view(n, hq, HEAD_SIZE)[..., ROTARY_DIM:],
            )
            and torch.equal(
                ok_t.view(n, hkv, HEAD_SIZE)[..., ROTARY_DIM:],
                k0.view(n, hkv, HEAD_SIZE)[..., ROTARY_DIM:],
            )
        )

        stats = measure(run_fn, positions, q0.clone(), k0.clone(), args.warmup, args.iters, flush_l2=not args.no_flush)
        # Minimal required DRAM traffic: read+write rotated Q & K slices (2 * 2B * N * (Hq+Hkv) * rot_D)
        # + read positions (8B * pos_rows * N) + read cos_sin (4B * N * rot_D)
        pos_rows = 3 if pos_ndim == 2 else 1
        min_bytes = n * (2 * 2 * (hq + hkv) * ROTARY_DIM + 8 * pos_rows + 4 * ROTARY_DIM)
        bw_gbs = min_bytes / (stats["median_us"] * 1e-6) / 1e9
        stats["bw_gbs"] = bw_gbs
        stats["correct"] = ok
        stats["shape"] = [n, pos_ndim, hq, hkv]
        stats["dtype"] = dt_str
        results["workloads"][wid] = stats
        print(
            f"{wid} (N={n}, {pos_ndim}D, H={hq}/{hkv} {dt_str}): "
            f"med={stats['median_us']:.2f}us p10={stats['p10_us']:.2f} p90={stats['p90_us']:.2f} "
            f"cv={stats['cv_pct']:.1f}% bw={bw_gbs:.1f}GB/s ok={ok}"
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
