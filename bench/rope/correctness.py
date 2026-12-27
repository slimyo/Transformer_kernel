"""Correctness verification for Qwen4 Partial Interleaved M-RoPE (reference vs sgl_mrope / sgl_triton / custom)."""
import argparse
import sys
import torch

HEAD_SIZE = 256
ROTARY_DIM = 64
MROPE_SECTION = [11, 11, 10]
ROPE_THETA = 10000000
MAX_POS = 8192

# (ID, num_tokens, pos_ndim, num_q_heads, num_kv_heads, dtype_str)
WORKLOADS = [
    ("W1", 1, 2, 8, 1, "bfloat16"),
    ("W2", 4, 2, 8, 1, "bfloat16"),
    ("W3", 32, 2, 8, 1, "bfloat16"),
    ("W4", 512, 2, 8, 1, "bfloat16"),
    ("W5", 4096, 2, 8, 1, "bfloat16"),
    ("W6", 4, 1, 8, 1, "bfloat16"),
    ("W7", 4096, 1, 16, 2, "bfloat16"),
    ("W8", 17, 2, 8, 1, "float16"),
]

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16}
TOLS = {
    "bfloat16": (2e-2, 2e-2),
    "float16": (2e-3, 2e-3),
}


def build_cos_sin_cache_fp32(max_pos: int = MAX_POS, rotary_dim: int = ROTARY_DIM, base: float = ROPE_THETA) -> torch.Tensor:
    inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device="cuda") / rotary_dim))
    t = torch.arange(0, max_pos, dtype=torch.float32, device="cuda")
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).contiguous()


def apply_interleaved_mrope_fp32(x: torch.Tensor, mrope_section: list[int]) -> torch.Tensor:
    # x: [3, num_tokens, rotary_dim // 2]
    out = x[0].clone()
    out[..., 1 : mrope_section[1] * 3 : 3] = x[1, ..., 1 : mrope_section[1] * 3 : 3]
    out[..., 2 : mrope_section[2] * 3 : 3] = x[2, ..., 2 : mrope_section[2] * 3 : 3]
    return out


def reference_partial_mrope(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    cos_sin_cache_fp32: torch.Tensor,
    mrope_section: list[int] = MROPE_SECTION,
    head_size: int = HEAD_SIZE,
    rotary_dim: int = ROTARY_DIM,
):
    num_tokens = query.shape[0]
    cos_sin = cos_sin_cache_fp32[positions]  # [N, 64] or [3, N, 64]
    cos, sin = cos_sin.chunk(2, dim=-1)
    if positions.ndim == 2:
        cos = apply_interleaved_mrope_fp32(cos, mrope_section)
        sin = apply_interleaved_mrope_fp32(sin, mrope_section)

    cos = cos.unsqueeze(1)  # [N, 1, 32]
    sin = sin.unsqueeze(1)  # [N, 1, 32]

    def _rot(x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xv = x.view(num_tokens, -1, head_size)
        x_rot = xv[..., :rotary_dim].float()
        x_pass = xv[..., rotary_dim:]
        x1, x2 = x_rot.chunk(2, dim=-1)
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        rot_out = torch.cat((o1, o2), dim=-1).to(orig_dtype)
        return torch.cat((rot_out, x_pass), dim=-1).reshape_as(x)

    return _rot(query), _rot(key)


def make_runner(impl: str, dtype: torch.dtype, cos_sin_fp32: torch.Tensor):
    if impl == "sgl_mrope":
        from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
        mod = MRotaryEmbedding(
            head_size=HEAD_SIZE,
            rotary_dim=ROTARY_DIM,
            max_position_embeddings=MAX_POS,
            base=ROPE_THETA,
            is_neox_style=True,
            dtype=dtype,
            mrope_section=list(MROPE_SECTION),
            mrope_interleaved=True,
        ).cuda()
        mod.cos_sin_cache = cos_sin_fp32.to(dtype)

        def run(positions, q, k):
            return mod.forward_cuda(positions, q, k)

        return run

    if impl == "sgl_triton":
        from sglang.kernels.ops.attention.rotary_triton import triton_mrope_fused
        cache_dt = cos_sin_fp32.to(dtype)

        def run(positions, q, k):
            pos2d = positions if positions.ndim == 2 else positions.unsqueeze(0).expand(3, -1)
            triton_mrope_fused(
                q,
                k,
                cache_dt,
                pos2d,
                MROPE_SECTION,
                HEAD_SIZE,
                ROTARY_DIM,
                True,
                False,
                True,
                None,
            )
            return q, k

        return run

    if impl == "custom":
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/fused_ops"))
        import qwen4_custom_ops  # noqa: F401

        def run(positions, q, k):
            torch.ops.qwen4_ops.fused_partial_mrope_inplace(
                positions,
                q,
                k,
                cos_sin_fp32,
                MROPE_SECTION[0],
                MROPE_SECTION[1],
                MROPE_SECTION[2],
                HEAD_SIZE,
                ROTARY_DIM,
                True,
                True,
            )
            return q, k

        return run

    raise ValueError(f"Unknown impl: {impl}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--impl", choices=["sgl_mrope", "sgl_triton", "custom"], default="sgl_mrope")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    cos_sin_fp32 = build_cos_sin_cache_fp32()
    runners = {}
    all_ok = True

    for wid, n, pos_ndim, hq, hkv, dt_str in WORKLOADS:
        dt = DTYPES[dt_str]
        atol, rtol = TOLS[dt_str]
        if dt_str not in runners:
            runners[dt_str] = make_runner(args.impl, dt, cos_sin_fp32)
        run = runners[dt_str]

        if pos_ndim == 2:
            positions = torch.randint(0, MAX_POS, (3, n), device="cuda", dtype=torch.int64)
        else:
            positions = torch.randint(0, MAX_POS, (n,), device="cuda", dtype=torch.int64)

        q0 = torch.randn(n, hq * HEAD_SIZE, device="cuda", dtype=dt)
        k0 = torch.randn(n, hkv * HEAD_SIZE, device="cuda", dtype=dt)

        ref_q, ref_k = reference_partial_mrope(positions, q0, k0, cos_sin_fp32)
        q, k = q0.clone(), k0.clone()
        out_q, out_k = run(positions, q, k)
        torch.cuda.synchronize()

        finite = torch.isfinite(out_q).all().item() and torch.isfinite(out_k).all().item()
        q_ok = torch.allclose(out_q, ref_q, atol=atol, rtol=rtol)
        k_ok = torch.allclose(out_k, ref_k, atol=atol, rtol=rtol)

        # Bitwise untouched check on pass-through [64:256]
        q_pass_same = torch.equal(
            out_q.view(n, hq, HEAD_SIZE)[..., ROTARY_DIM:],
            q0.view(n, hq, HEAD_SIZE)[..., ROTARY_DIM:],
        )
        k_pass_same = torch.equal(
            out_k.view(n, hkv, HEAD_SIZE)[..., ROTARY_DIM:],
            k0.view(n, hkv, HEAD_SIZE)[..., ROTARY_DIM:],
        )

        q_err = (out_q.float() - ref_q.float()).abs().max().item()
        k_err = (out_k.float() - ref_k.float()).abs().max().item()
        ok = finite and q_ok and k_ok and q_pass_same and k_pass_same
        all_ok &= ok
        status = "PASS" if ok else "FAIL"
        print(
            f"[{status}] {wid} N={n} {pos_ndim}D H=({hq},{hkv}) {dt_str}: "
            f"q_err={q_err:.2e}, k_err={k_err:.2e}, pass_untouched={q_pass_same and k_pass_same}"
        )

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
