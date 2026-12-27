"""Python runtime wrapper & Triton FP4 Sparse Prefill kernel for 1M HiSparse-QSA.

Provides:
  - ctypes binding to libqsa_hisparse_ops.so (CUDA Graph safe on Decode)
  - On-the-fly FP4 dequant Triton sparse chunked prefill kernel (0 BF16 unpack VRAM)
  - QSAHiSparseTieredKVManager: manages 1M Packed-288B Pinned Host Pool,
    3-Zone Wave Buffer Block-4 LRU state, and shared 18 MiB Prefill FP4 Scratchpad.
"""
from __future__ import annotations

import atexit
import ctypes
import logging
import os
from pathlib import Path
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_DEFAULT_SO_PATH = Path(__file__).resolve().parent / "libqsa_hisparse_ops.so"
_LIB_CACHE: Optional[ctypes.CDLL] = None

PACKED_BYTES_PER_TOK = 288
SINK_TOKENS = 256
RECENT_TOKENS = 2048
COMPRESS_RATIO = 4
BLOCK_TOPK = 512
TOKEN_TOPK_OUT = 2051


def load_hisparse_lib(so_path: Optional[str | Path] = None) -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None and so_path is None:
        return _LIB_CACHE
    path = Path(so_path) if so_path is not None else Path(
        os.environ.get("SGLANG_QSA_HISPARSE_LIB", str(_DEFAULT_SO_PATH))
    )
    if not path.exists():
        raise FileNotFoundError(f"QSA HiSparse CUDA library not found: {path}")
    lib = ctypes.CDLL(str(path))

    u64 = ctypes.c_uint64
    i64 = ctypes.c_int64
    i32 = ctypes.c_int32
    pu64 = ctypes.POINTER(ctypes.c_uint64)

    lib.qsa_alloc_pinned_uva.argtypes = [i64, pu64, pu64]
    lib.qsa_alloc_pinned_uva.restype = ctypes.c_int

    lib.qsa_free_pinned_uva.argtypes = [u64]
    lib.qsa_free_pinned_uva.restype = ctypes.c_int

    lib.qsa_store_fp4_decode_dual_uva.argtypes = [
        u64, u64, i64, i64,
        u64, u64, u64, u64,
        u64, u64, u64, u64,
        u64, i32, i32, u64,
    ]
    lib.qsa_store_fp4_decode_dual_uva.restype = None

    lib.qsa_store_fp4_prefill_dual_uva.argtypes = [
        u64, u64, i64, i64,
        u64, u64, u64, u64, u64,
        u64, u64, u64, u64,
        u64, i32, i32, u64,
    ]
    lib.qsa_store_fp4_prefill_dual_uva.restype = None

    swap_args = [
        u64, i64, u64, u64,
        u64, i64, u64, u64,
        u64, u64, u64,
        u64, u64, u64, u64,
        u64, i64, u64, u64,
        i32, i32, u64,
    ]
    lib.qsa_fused_lru_swap_uva_b16384.argtypes = swap_args
    lib.qsa_fused_lru_swap_uva_b16384.restype = None
    lib.qsa_fused_lru_swap_uva_b32768.argtypes = swap_args
    lib.qsa_fused_lru_swap_uva_b32768.restype = None

    lib.qsa_prefill_dedup_blocks.argtypes = [
        u64, i64, i32, i32, i32,
        u64, i32, u64, u64, i32, u64,
    ]
    lib.qsa_prefill_dedup_blocks.restype = None

    lib.qsa_prefill_gather_remap_uva.argtypes = [
        u64, i32, u64, i32, u64,
        u64, u64, u64, u64,
        u64, i64, u64, i64, u64,
        i32, i32, u64,
    ]
    lib.qsa_prefill_gather_remap_uva.restype = None

    if so_path is None:
        _LIB_CACHE = lib
    return lib


# ============================================================================
# On-the-fly FP4 Dequant Triton Sparse Chunked Prefill Kernel
# Exact mathematical mirror of sparse_attn.py:_sparse_gqa_chunk_prefill +
# fp4_compressed_kv.py:dequant_compressed_kv_fp4, with ZERO BF16 unpack VRAM!
# ============================================================================
@triton.jit
def _dequant_fp4_e4m3(byte, high, scale_byte):
    nib = tl.where(high, byte >> 4, byte & 15).to(tl.int32)
    e = (nib >> 1) & 3
    man = (nib & 1).to(tl.float32)
    mag = tl.where(
        e == 0, man * 0.5, (1.0 + man * 0.5) * tl.exp2((e - 1).to(tl.float32))
    )
    scale = scale_byte.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    return tl.where((nib & 8) != 0, -mag, mag) * scale


@triton.jit
def _sparse_gqa_chunk_prefill_fp4_kernel(
    q,
    k_codes,
    v_codes,
    k_scales,
    v_scales,
    out,
    slots,
    scale,
    topk,
    num_q,
    prefix_len,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    sk_n: tl.constexpr,
    sk_h: tl.constexpr,
    sks_n: tl.constexpr,
    sks_h: tl.constexpr,
    sv_n: tl.constexpr,
    sv_h: tl.constexpr,
    svs_n: tl.constexpr,
    svs_h: tl.constexpr,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    si_m: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    query_rel = tl.program_id(0).to(tl.int64)
    if query_rel >= num_q:
        return
    group = tl.program_id(1)

    visible = prefix_len + query_rel + 1
    row_topk = tl.minimum(topk, visible)
    row_limit = tl.minimum(topk, ((row_topk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N)

    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    byte_d = offs_d >> 1
    high_d = (offs_d & 1) == 1
    sf_d = offs_d >> 4

    q_values = tl.load(
        q + query_rel * sq_m + (group * GROUP_SIZE + offs_h[:, None]) * sq_h + offs_d[None, :] * sq_d,
        mask=(offs_h < GROUP_SIZE)[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)

    k_base = k_codes + group * sk_h
    ks_base = k_scales + group * sks_h
    v_base = v_codes + group * sv_h
    vs_base = v_scales + group * svs_h
    idx_row = slots + query_rel * si_m

    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)

    for start in range(0, row_limit, BLOCK_N):
        current = start + offs_n
        slot = tl.load(idx_row + current, mask=current < topk, other=-1)
        valid = slot >= 0
        s64 = tl.where(valid, slot.to(tl.int64), 0)

        # Load FP4 codes & E4M3 scales and dequantize in registers
        kb = tl.load(k_base + s64[None, :] * sk_n + byte_d[:, None], mask=valid[None, :], other=0)
        ksb = tl.load(ks_base + s64[None, :] * sks_n + sf_d[:, None], mask=valid[None, :], other=0)
        keys = _dequant_fp4_e4m3(kb, high_d[:, None], ksb).to(q_values.dtype)

        vb = tl.load(v_base + s64[:, None] * sv_n + byte_d[None, :], mask=valid[:, None], other=0)
        vsb = tl.load(vs_base + s64[:, None] * svs_n + sf_d[None, :], mask=valid[:, None], other=0)
        values = _dequant_fp4_e4m3(vb, high_d[None, :], vsb).to(q_values.dtype)

        scores = tl.where(valid[None, :], tl.dot(q_values, keys), -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        alpha = tl.math.exp2(max_value - next_max)
        probs = tl.math.exp2(scores - next_max[:, None])
        accumulator = tl.dot(probs.to(values.dtype), values, accumulator * alpha[:, None])
        normalizer = normalizer * alpha + tl.sum(probs, 1)
        max_value = next_max

    output = accumulator / normalizer[:, None]
    tl.store(
        out + query_rel * so_m + (group * GROUP_SIZE + offs_h[:, None]) * so_h + offs_d[None, :] * so_d,
        output,
        mask=(offs_h < GROUP_SIZE)[:, None],
    )


def sparse_gqa_chunk_prefill_fp4(
    q: torch.Tensor,
    k_codes: torch.Tensor,
    v_codes: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    remapped_slots: torch.Tensor,
    prefix_len: int,
    scale: float,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single-request (or sub-chunk) on-the-fly FP4 sparse attention over scratchpad slots."""
    num_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k_codes.shape[1]
    group_size = num_q_heads // num_kv_heads
    if out is None:
        out = torch.empty_like(q)
    if num_q == 0:
        return out
    block_m = max(16, triton.next_power_of_2(group_size))
    block_n = 16 if num_q >= 512 else 32
    num_warps = 4
    _sparse_gqa_chunk_prefill_fp4_kernel[(num_q, num_kv_heads)](
        q,
        k_codes,
        v_codes,
        k_scales,
        v_scales,
        out,
        remapped_slots,
        scale,
        remapped_slots.shape[1],
        num_q,
        int(prefix_len),
        q.stride(0), q.stride(1), q.stride(2),
        k_codes.stride(0), k_codes.stride(1),
        k_scales.stride(0), k_scales.stride(1),
        v_codes.stride(0), v_codes.stride(1),
        v_scales.stride(0), v_scales.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        remapped_slots.stride(0),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        num_warps=num_warps,
        num_stages=2,
    )
    return out


# ============================================================================
# QSAHiSparseTieredKVManager
# ============================================================================
class QSAHiSparseTieredKVManager:
    """Manages 1M Host Pinned Packed-288B FP4 KV + Bounded GPU Wave Buffer + Prefill Scratchpad."""

    def __init__(
        self,
        *,
        num_layers: int,
        layer_id_mapping: dict[int, int],
        max_host_tokens: int,
        hot_tokens_per_req: int,
        max_req_slots: int,
        device: torch.device | str,
        prefill_scratch_tokens: int = 65536,
        max_graph_tokens: int = 8,
        max_prefill_tokens: int = 4096,
        so_path: Optional[str | Path] = None,
    ) -> None:
        if hot_tokens_per_req not in (16384, 32768):
            raise ValueError(f"hot_tokens_per_req must be 16384 or 32768, got {hot_tokens_per_req}")
        if prefill_scratch_tokens < 4096 or prefill_scratch_tokens % 4 != 0:
            raise ValueError(f"prefill_scratch_tokens must be >= 4096 and multiple of 4, got {prefill_scratch_tokens}")

        self.lib = load_hisparse_lib(so_path)
        self.device = torch.device(device)
        self.num_layers = int(num_layers)
        self.layer_id_mapping = {int(k): int(v) for k, v in layer_id_mapping.items()}
        self.max_host_tokens = int(max_host_tokens)
        self.hot_tokens_per_req = int(hot_tokens_per_req)
        self.max_req_slots = int(max_req_slots)  # includes dummy slot 0
        self.active_req_capacity = max(1, self.max_req_slots - 1)
        self.lru_blks_per_req = (self.hot_tokens_per_req - SINK_TOKENS - RECENT_TOKENS) // COMPRESS_RATIO
        self.prefill_scratch_tokens = int(prefill_scratch_tokens)
        self.prefill_scratch_blks = self.prefill_scratch_tokens // COMPRESS_RATIO

        # GPU hot pool total slots: 64 inert padding slots + active_req_capacity * B
        self.total_gpu_hot_slots = 64 + self.active_req_capacity * self.hot_tokens_per_req

        # 1. Allocate 1M Packed-288B Pinned Host UVA buffer (per layer contiguous)
        self.layer_host_bytes = self.max_host_tokens * PACKED_BYTES_PER_TOK
        self.total_host_bytes = self.num_layers * self.layer_host_bytes
        h_ptr = ctypes.c_uint64(0)
        d_ptr = ctypes.c_uint64(0)
        rc = self.lib.qsa_alloc_pinned_uva(
            self.total_host_bytes, ctypes.byref(h_ptr), ctypes.byref(d_ptr)
        )
        if rc != 0:
            raise RuntimeError(
                f"Failed to allocate {self.total_host_bytes / (1<<30):.3f} GiB pinned UVA host pool (rc={rc})"
            )
        self._host_ptr_raw = int(h_ptr.value)
        self._dev_ptr_raw = int(d_ptr.value)
        self.layer_host_dev_ptrs = [
            self._dev_ptr_raw + l * self.layer_host_bytes for l in range(self.num_layers)
        ]
        atexit.register(self.close)

        # 2. Bounded GPU Wave Buffer & LRU Metadata (static addresses -> CUDA Graph safe!)
        req_bases = [0] + [64 + (r - 1) * self.hot_tokens_per_req for r in range(1, self.max_req_slots)]
        self.req_gpu_base = torch.tensor(req_bases, dtype=torch.int32, device=self.device)
        self.req_epoch = torch.ones(self.max_req_slots, dtype=torch.int32, device=self.device)
        self._req_epoch_cpu = [1] * self.max_req_slots

        self.lru_block_tags = torch.full(
            (self.num_layers, self.max_req_slots, self.lru_blks_per_req),
            -1, dtype=torch.int32, device=self.device,
        )
        self._lru_init_row = torch.arange(self.lru_blks_per_req, dtype=torch.int16, device=self.device)
        self.lru_order = (
            self._lru_init_row.view(1, 1, -1)
            .repeat(self.num_layers, self.max_req_slots, 1)
            .contiguous()
        )
        self.decode_gpu_slots = torch.full(
            (max_graph_tokens, TOKEN_TOPK_OUT), -1, dtype=torch.int32, device=self.device
        )
        self.decode_valid_counts = torch.zeros(max_graph_tokens, dtype=torch.int32, device=self.device)
        self.stats = torch.zeros((self.num_layers, 4), dtype=torch.int64, device=self.device)

        # 3. Shared 10-layer Prefill FP4 Scratchpad (~18 MiB for 65536 tokens)
        self.scr_k = torch.zeros((self.prefill_scratch_tokens, 1, 128), dtype=torch.uint8, device=self.device)
        self.scr_v = torch.zeros((self.prefill_scratch_tokens, 1, 128), dtype=torch.uint8, device=self.device)
        self.scr_ks = torch.zeros((self.prefill_scratch_tokens, 1, 16), dtype=torch.uint8, device=self.device)
        self.scr_vs = torch.zeros((self.prefill_scratch_tokens, 1, 16), dtype=torch.uint8, device=self.device)
        self.max_blks = (self.max_host_tokens + 3) // 4
        self.block_to_scr = torch.full((self.max_blks,), -1, dtype=torch.int32, device=self.device)
        self.unique_blks = torch.empty((self.prefill_scratch_blks,), dtype=torch.int32, device=self.device)
        self.unique_count = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.remapped_slots = torch.full(
            (max_prefill_tokens, TOKEN_TOPK_OUT), -1, dtype=torch.int32, device=self.device
        )
        self.prefill_subchunk_splits = 0
        self.prefill_total_chunks = 0

        # 4. Dedicated async backup stream & per-layer events for GDN 3:1 overlap
        self.backup_stream = torch.cuda.Stream(device=self.device)
        self.backup_events = [torch.cuda.Event() for _ in range(self.num_layers)]
        self.has_pending_backup = [False] * self.num_layers

        logger.info(
            "[QSA-HiSparse] Initialized: layers=%d, max_host_tokens=%d (%.3f GiB pinned UVA), "
            "hot_B=%d/req (gpu_slots=%d, %.1f MiB), prefill_scratch=%d (%.1f MiB)",
            self.num_layers,
            self.max_host_tokens,
            self.total_host_bytes / (1 << 30),
            self.hot_tokens_per_req,
            self.total_gpu_hot_slots,
            self.total_gpu_hot_slots * PACKED_BYTES_PER_TOK * self.num_layers / (1 << 20),
            self.prefill_scratch_tokens,
            self.prefill_scratch_tokens * PACKED_BYTES_PER_TOK / (1 << 20),
        )

    def close(self) -> None:
        if getattr(self, "_host_ptr_raw", 0):
            ptr = self._host_ptr_raw
            self._host_ptr_raw = 0
            self._dev_ptr_raw = 0
            try:
                self.lib.qsa_free_pinned_uva(ptr)
            except Exception:
                pass

    def __del__(self) -> None:
        self.close()

    def local_layer(self, layer_id: int) -> int:
        return self.layer_id_mapping[int(layer_id)]

    def reset_request(self, rid: int) -> None:
        """Double-locked cross-request isolation (Invariant #3): bump epoch AND reset LRU state."""
        rid = int(rid)
        if rid <= 0 or rid >= self.max_req_slots:
            return
        new_ep = (self._req_epoch_cpu[rid] % 4095) + 1
        self._req_epoch_cpu[rid] = new_ep
        self.req_epoch[rid] = new_ep
        self.lru_block_tags[:, rid, :].fill_(-1)
        self.lru_order[:, rid, :].copy_(self._lru_init_row)

    def reset_stats(self) -> None:
        self.stats.zero_()
        self.prefill_subchunk_splits = 0
        self.prefill_total_chunks = 0

    def get_stats_summary(self) -> dict:
        s = self.stats.detach().cpu().tolist()
        per_layer = []
        tot_b = tot_z01 = tot_lru = tot_m = 0
        for l, (b, z01, lh, m) in enumerate(s):
            tot_b += b
            tot_z01 += z01
            tot_lru += lh
            tot_m += m
            hr = (z01 + lh) / b if b > 0 else 0.0
            per_layer.append({
                "layer_idx": l,
                "total_blks": b,
                "zone01_hits": z01,
                "lru_hits": lh,
                "misses": m,
                "hit_rate": round(hr, 5),
            })
        return {
            "total_blks": tot_b,
            "zone01_hits": tot_z01,
            "lru_hits": tot_lru,
            "misses": tot_m,
            "overall_hit_rate": round((tot_z01 + tot_lru) / tot_b, 5) if tot_b > 0 else 0.0,
            "prefill_total_chunks": self.prefill_total_chunks,
            "prefill_subchunk_splits": self.prefill_subchunk_splits,
            "per_layer": per_layer,
        }

    def store_decode_dual(
        self,
        layer_id: int,
        k: torch.Tensor,
        v: torch.Tensor,
        seq_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        out_cache_loc: torch.Tensor,
        gpu_k: torch.Tensor,
        gpu_v: torch.Tensor,
        gpu_ks: torch.Tensor,
        gpu_vs: torch.Tensor,
    ) -> None:
        """CUDA-Graph safe decode write-through to GPU Wave Buffer + Host Pinned UVA."""
        l = self.local_layer(layer_id)
        bs = int(seq_lens.numel())
        k2 = k.reshape(bs, -1)
        v2 = v.reshape(bs, -1)
        loc64 = out_cache_loc if out_cache_loc.dtype == torch.int64 else out_cache_loc.to(torch.int64)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        self.lib.qsa_store_fp4_decode_dual_uva(
            k2.data_ptr(), v2.data_ptr(), k2.stride(0), v2.stride(0),
            seq_lens.data_ptr(), req_pool_indices.data_ptr(), loc64.data_ptr(),
            self.req_gpu_base.data_ptr(),
            gpu_k.data_ptr(), gpu_v.data_ptr(), gpu_ks.data_ptr(), gpu_vs.data_ptr(),
            self.layer_host_dev_ptrs[l],
            bs, self.max_req_slots, stream,
        )

    def store_prefill_dual(
        self,
        layer_id: int,
        k: torch.Tensor,
        v: torch.Tensor,
        out_cache_loc: torch.Tensor,
        logical_pos: torch.Tensor,
        tok_req_ids: torch.Tensor,
        tok_seq_lens: torch.Tensor,
        gpu_k: torch.Tensor,
        gpu_v: torch.Tensor,
        gpu_ks: torch.Tensor,
        gpu_vs: torch.Tensor,
        async_backup: bool = False,
    ) -> None:
        """Prefill chunk FP4 quant + Host UVA backup + Sink/Recent GPU warm."""
        l = self.local_layer(layer_id)
        num_tokens = int(logical_pos.numel())
        if num_tokens == 0:
            return
        k2 = k.reshape(num_tokens, -1)
        v2 = v.reshape(num_tokens, -1)
        loc64 = out_cache_loc if out_cache_loc.dtype == torch.int64 else out_cache_loc.to(torch.int64)
        pos32 = logical_pos if logical_pos.dtype == torch.int32 else logical_pos.to(torch.int32)
        req32 = tok_req_ids if tok_req_ids.dtype == torch.int32 else tok_req_ids.to(torch.int32)
        seq32 = tok_seq_lens if tok_seq_lens.dtype == torch.int32 else tok_seq_lens.to(torch.int32)

        if async_backup:
            cur = torch.cuda.current_stream(self.device)
            self.backup_stream.wait_stream(cur)
            with torch.cuda.stream(self.backup_stream):
                self.lib.qsa_store_fp4_prefill_dual_uva(
                    k2.data_ptr(), v2.data_ptr(), k2.stride(0), v2.stride(0),
                    loc64.data_ptr(), pos32.data_ptr(), req32.data_ptr(), seq32.data_ptr(),
                    self.req_gpu_base.data_ptr(),
                    gpu_k.data_ptr(), gpu_v.data_ptr(), gpu_ks.data_ptr(), gpu_vs.data_ptr(),
                    self.layer_host_dev_ptrs[l],
                    num_tokens, self.max_req_slots, self.backup_stream.cuda_stream,
                )
                for t in (k2, v2, loc64, pos32, req32, seq32):
                    t.record_stream(self.backup_stream)
                self.backup_events[l].record(self.backup_stream)
            self.has_pending_backup[l] = True
        else:
            stream = torch.cuda.current_stream(self.device).cuda_stream
            self.lib.qsa_store_fp4_prefill_dual_uva(
                k2.data_ptr(), v2.data_ptr(), k2.stride(0), v2.stride(0),
                loc64.data_ptr(), pos32.data_ptr(), req32.data_ptr(), seq32.data_ptr(),
                self.req_gpu_base.data_ptr(),
                gpu_k.data_ptr(), gpu_v.data_ptr(), gpu_ks.data_ptr(), gpu_vs.data_ptr(),
                self.layer_host_dev_ptrs[l],
                num_tokens, self.max_req_slots, stream,
            )

    def wait_backup(self, layer_id: int) -> None:
        """Enforce D2H prior visibility fence (Invariant #1) before reading Host UVA."""
        l = self.local_layer(layer_id)
        if self.has_pending_backup[l]:
            torch.cuda.current_stream(self.device).wait_event(self.backup_events[l])
            self.has_pending_backup[l] = False

    def swap_decode(
        self,
        layer_id: int,
        block_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        req_to_token: torch.Tensor,
        gpu_k: torch.Tensor,
        gpu_v: torch.Tensor,
        gpu_ks: torch.Tensor,
        gpu_vs: torch.Tensor,
        out_slots: Optional[torch.Tensor] = None,
        out_valid_counts: Optional[torch.Tensor] = None,
        record_stats: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single-kernel fused 3-Zone Wave Buffer Block-4 LRU + 128b UVA swap (CUDA Graph safe)."""
        l = self.local_layer(layer_id)
        bs = int(block_indices.shape[0])
        if out_slots is None:
            out_slots = self.decode_gpu_slots[:bs]
        if out_valid_counts is None:
            out_valid_counts = self.decode_valid_counts[:bs]
        fn = (
            self.lib.qsa_fused_lru_swap_uva_b16384
            if self.hot_tokens_per_req == 16384
            else self.lib.qsa_fused_lru_swap_uva_b32768
        )
        stream = torch.cuda.current_stream(self.device).cuda_stream
        fn(
            block_indices.data_ptr(), block_indices.stride(0),
            seq_lens.data_ptr(), req_pool_indices.data_ptr(),
            req_to_token.data_ptr(), req_to_token.stride(0),
            self.req_gpu_base.data_ptr(), self.req_epoch.data_ptr(),
            self.lru_block_tags[l].data_ptr(), self.lru_order[l].data_ptr(),
            self.layer_host_dev_ptrs[l],
            gpu_k.data_ptr(), gpu_v.data_ptr(), gpu_ks.data_ptr(), gpu_vs.data_ptr(),
            out_slots.data_ptr(), out_slots.stride(0),
            out_valid_counts.data_ptr(),
            self.stats[l].data_ptr() if record_stats else 0,
            bs, self.max_req_slots, stream,
        )
        return out_slots, out_valid_counts

    def forward_prefill_fp4_request(
        self,
        layer_id: int,
        q_req: torch.Tensor,
        topk_req: torch.Tensor,
        req_to_token_row: torch.Tensor,
        prefix_len: int,
        seq_len: int,
        scale: float,
    ) -> torch.Tensor:
        """Bounded-VRAM Prefill Sparse FP4 Attention for 1 request's chunk with adaptive sub-chunk fallback."""
        self.wait_backup(layer_id)
        l = self.local_layer(layer_id)
        num_q = int(q_req.shape[0])
        out = torch.empty_like(q_req)
        if num_q == 0:
            return out

        self.prefill_total_chunks += 1
        topk_cols = int(topk_req.shape[1])
        if self.remapped_slots.shape[0] < num_q or self.remapped_slots.shape[1] < topk_cols:
            self.remapped_slots = torch.full(
                (max(num_q, self.remapped_slots.shape[0]), max(topk_cols, self.remapped_slots.shape[1])),
                -1, dtype=torch.int32, device=self.device,
            )

        num_seq_blks = (int(seq_len) + 3) // 4
        stream = torch.cuda.current_stream(self.device).cuda_stream

        # Iterative stack for adaptive sub-chunk splitting when unique blocks > scratchpad capacity
        stack = [(0, num_q)]
        while stack:
            q0, q1 = stack.pop()
            sub_q = q1 - q0
            sub_topk = topk_req[q0:q1]
            self.lib.qsa_prefill_dedup_blocks(
                sub_topk.data_ptr(), sub_topk.stride(0), sub_q, topk_cols, int(seq_len),
                self.block_to_scr.data_ptr(), num_seq_blks,
                self.unique_blks.data_ptr(), self.unique_count.data_ptr(),
                self.prefill_scratch_blks, stream,
            )
            u_cnt = int(self.unique_count.item())
            if u_cnt > self.prefill_scratch_blks:
                if sub_q <= 1:
                    raise RuntimeError(
                        f"Single query row selected {u_cnt} blocks > scratchpad {self.prefill_scratch_blks} blocks"
                    )
                self.prefill_subchunk_splits += 1
                mid = q0 + (sub_q // 2)
                stack.append((mid, q1))
                stack.append((q0, mid))
                continue

            sub_remap = self.remapped_slots[:sub_q, :topk_cols]
            self.lib.qsa_prefill_gather_remap_uva(
                self.unique_blks.data_ptr(), u_cnt,
                req_to_token_row.data_ptr(), int(seq_len),
                self.layer_host_dev_ptrs[l],
                self.scr_k.data_ptr(), self.scr_v.data_ptr(),
                self.scr_ks.data_ptr(), self.scr_vs.data_ptr(),
                sub_topk.data_ptr(), sub_topk.stride(0),
                sub_remap.data_ptr(), sub_remap.stride(0),
                self.block_to_scr.data_ptr(),
                sub_q, topk_cols, stream,
            )
            sparse_gqa_chunk_prefill_fp4(
                q=q_req[q0:q1],
                k_codes=self.scr_k,
                v_codes=self.scr_v,
                k_scales=self.scr_ks,
                v_scales=self.scr_vs,
                remapped_slots=sub_remap,
                prefix_len=int(prefix_len) + q0,
                scale=scale,
                out=out[q0:q1],
            )
        return out
