"""Correctness verification for fused_add_rmsnorm (reference vs sgl_kernel / custom)."""
import argparse
import sys
import torch

EPS = 1e-6

WORKLOADS = [
    ("W1", 1, 2048, "bfloat16"),
    ("W2", 4, 2048, "bfloat16"),
    ("W3", 32, 2048, "bfloat16"),
    ("W4", 512, 2048, "bfloat16"),
    ("W5", 4096, 2048, "bfloat16"),
    ("W6", 17, 2048, "bfloat16"),
    ("W7", 128, 2048, "float16"),
]

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16}
TOLS = {
    "bfloat16": (1e-2, 1e-2),
    "float16": (1e-3, 1e-3),
}


def reference_fused_add_rmsnorm(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = EPS):
    res_fp32 = residual.float() + x.float()
    var = res_fp32.pow(2).mean(dim=-1, keepdim=True)
    out_fp32 = res_fp32 * torch.rsqrt(var + eps) * weight.float()
    return out_fp32.to(x.dtype), res_fp32.to(residual.dtype)


def get_impl(name: str):
    if name == "eager":
        def fn(x, residual, weight, eps):
            out, res = reference_fused_add_rmsnorm(x, residual, weight, eps)
            x.copy_(out)
            residual.copy_(res)
        return fn
    if name == "sgl_kernel":
        import sgl_kernel
        def fn(x, residual, weight, eps):
            sgl_kernel.fused_add_rmsnorm(x, residual, weight, eps)
        return fn
    if name == "custom":
        import os
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/fused_ops"))
        import qwen4_custom_ops  # noqa: F401
        def fn(x, residual, weight, eps):
            torch.ops.qwen4_ops.fused_add_rmsnorm(x, residual, weight, eps)
        return fn
    raise ValueError(f"Unknown impl: {name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--impl", choices=["eager", "sgl_kernel", "custom"], default="sgl_kernel")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    fn = get_impl(args.impl)
    all_ok = True

    for wid, m, k, dt_str in WORKLOADS:
        dt = DTYPES[dt_str]
        atol, rtol = TOLS[dt_str]
        x0 = torch.randn(m, k, device="cuda", dtype=dt)
        r0 = torch.randn(m, k, device="cuda", dtype=dt)
        w = torch.randn(k, device="cuda", dtype=dt) * 0.5 + 1.0

        ref_out, ref_res = reference_fused_add_rmsnorm(x0, r0, w, EPS)
        x = x0.clone()
        r = r0.clone()
        fn(x, r, w, EPS)
        torch.cuda.synchronize()

        finite = torch.isfinite(x).all().item() and torch.isfinite(r).all().item()
        out_ok = torch.allclose(x, ref_out, atol=atol, rtol=rtol)
        res_ok = torch.allclose(r, ref_res, atol=atol, rtol=rtol)
        max_abs_out = (x.float() - ref_out.float()).abs().max().item()
        max_abs_res = (r.float() - ref_res.float()).abs().max().item()
        ok = finite and out_ok and res_ok
        all_ok &= ok
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {wid} ({m}, {k}) {dt_str}: out_err={max_abs_out:.2e}, res_err={max_abs_res:.2e}")

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
