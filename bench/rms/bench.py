"""Benchmark harness for fused_add_rmsnorm (SPEC-compliant: CUDA events + L2 flush)."""
import argparse
import json
import os
import statistics
import time
import torch

from correctness import WORKLOADS, DTYPES, EPS, get_impl, reference_fused_add_rmsnorm, TOLS


def measure(fn, x, r, w, warmup=20, iters=100, flush_l2=True):
    l2_buf = torch.empty(256 * 1024 * 1024 // 4, device="cuda", dtype=torch.float32) if flush_l2 else None
    for _ in range(warmup):
        fn(x, r, w, EPS)
    torch.cuda.synchronize()

    times_us = []
    for _ in range(iters):
        if l2_buf is not None:
            l2_buf.zero_()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn(x, r, w, EPS)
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
    parser.add_argument("--impl", choices=["eager", "sgl_kernel", "custom"], required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--no-flush", action="store_true")
    args = parser.parse_args()

    fn = get_impl(args.impl)
    results = {
        "impl": args.impl,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "device": torch.cuda.get_device_name(0),
        "warmup": args.warmup,
        "iters": args.iters,
        "flush_l2": not args.no_flush,
        "workloads": {},
    }

    for wid, m, k, dt_str in WORKLOADS:
        dt = DTYPES[dt_str]
        atol, rtol = TOLS[dt_str]
        torch.manual_seed(42)
        x0 = torch.randn(m, k, device="cuda", dtype=dt)
        r0 = torch.randn(m, k, device="cuda", dtype=dt)
        w = torch.randn(k, device="cuda", dtype=dt) * 0.5 + 1.0

        # Correctness binding per AGENTS.md hard rule C
        ref_out, ref_res = reference_fused_add_rmsnorm(x0, r0, w, EPS)
        xc, rc = x0.clone(), r0.clone()
        fn(xc, rc, w, EPS)
        torch.cuda.synchronize()
        ok = (
            torch.isfinite(xc).all().item()
            and torch.isfinite(rc).all().item()
            and torch.allclose(xc, ref_out, atol=atol, rtol=rtol)
            and torch.allclose(rc, ref_res, atol=atol, rtol=rtol)
        )

        # Timing (note: in-place mutation during timing loop is fine for latency; reset not needed for perf)
        stats = measure(fn, x0.clone(), r0.clone(), w, args.warmup, args.iters, flush_l2=not args.no_flush)
        # Effective DRAM bytes: read x(2B) + read res(2B) + write x(2B) + write res(2B) + read w(2B*K)
        elem_bytes = 2
        total_bytes = (4 * m * k + k) * elem_bytes
        bw_gbs = total_bytes / (stats["median_us"] * 1e-6) / 1e9
        stats["bw_gbs"] = bw_gbs
        stats["correct"] = ok
        stats["shape"] = [m, k]
        stats["dtype"] = dt_str
        results["workloads"][wid] = stats
        print(f"{wid} ({m}x{k} {dt_str}): med={stats['median_us']:.2f}us p10={stats['p10_us']:.2f} p90={stats['p90_us']:.2f} cv={stats['cv_pct']:.1f}% bw={bw_gbs:.1f}GB/s ok={ok}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
