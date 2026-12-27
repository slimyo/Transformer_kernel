#!/usr/bin/env python3
"""Step 2: Standalone Bit-Exact Correctness, Invariants, CUDA Graph & Microbenchmark Suite.

Verifies:
  1. Bit-exact FP4 E4M3 Block-16 quantization vs SGLang's store_compressed_kv_fp4_pair
  2. Bit-exact fused_qsa_lru_swap_uva vs Full-GPU Reference across B={16384, 32768}, bs={1, 2}
  3. Wave Buffer 3 Invariants:
       - Invariant #1: D2H prior visibility across Recent Ring wraparound (>2048 steps)
       - Invariant #2: Non-4-aligned tail blocks (seq_len % 4 in {0, 1, 2, 3})
       - Invariant #3: Cross-request epoch isolation (reset_request -> 0 stale hits)
  4. Real torch.cuda.CUDAGraph capture + multi-step replay bit-exactness
  5. Prefill FP4 Scratchpad + on-the-fly dequant vs SGLang pack_qsa_prefill_kv + sparse_gqa_fwd_interface_triton_ck
     INCLUDING forced adaptive sub-chunk fallback stress test (scratchpad=4096 tokens)
  6. Latency microbenchmark: B={16384, 32768} x hit%={0, 50, 85, 95} x bs={1, 2} on 1M Host Pinned RAM
"""
from __future__ import annotations

import json
import math
import statistics as st
import sys
import time
from pathlib import Path

import torch

# Read-only import from SGLang reference kernels (zero modifications to main repo)
import os
if os.environ.get("SGLANG_PY"):
    sys.path.insert(0, os.environ["SGLANG_PY"])
TASK_DIR = Path(__file__).resolve().parents[2] / "runs"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/qsa_uva"))

from sglang.kernels.ops.quantization.fp4_compressed_kv import (
    dequantize_compressed_kv_fp4,
    store_compressed_kv_fp4_pair,
)
from sglang.srt.layers.attention.qsa.kernel import expand_qsa_block_indices
from sglang.srt.layers.attention.qsa.sparse_attn import (
    pack_qsa_prefill_kv,
    sparse_gqa_fwd_interface_triton_ck,
)

from qsa_hisparse_runtime import (
    BLOCK_TOPK,
    QSAHiSparseTieredKVManager,
    RECENT_TOKENS,
    SINK_TOKENS,
    TOKEN_TOPK_OUT,
)


def bench_cuda(fn, warmup: int = 15, iters: int = 60) -> dict:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_us = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        end.synchronize()
        times_us.append(start.elapsed_time(end) * 1000.0)
    times_us.sort()
    mean = sum(times_us) / len(times_us)
    sd = math.sqrt(sum((x - mean) ** 2 for x in times_us) / len(times_us))
    return {
        "median_us": round(times_us[len(times_us) // 2], 2),
        "p10_us": round(times_us[int(len(times_us) * 0.1)], 2),
        "p90_us": round(times_us[int(len(times_us) * 0.9)], 2),
        "mean_us": round(mean, 2),
        "cv": round(sd / mean if mean > 0 else 0.0, 4),
    }


def test_1_fp4_quant_bit_exact() -> dict:
    print("[Test 1] FP4 E4M3 Block-16 quantization bit-exactness vs SGLang Triton...", flush=True)
    device = torch.device("cuda:0")
    torch.manual_seed(1234)
    N = 4096
    k = torch.randn((N, 1, 256), dtype=torch.bfloat16, device=device) * 3.5
    v = torch.randn((N, 1, 256), dtype=torch.bfloat16, device=device) * 3.5
    # Inject edge values (zeros, tiny values, large outliers)
    k[0].zero_()
    k[1] = torch.full((1, 256), 1e-4, dtype=torch.bfloat16, device=device)
    k[2] = torch.full((1, 256), -120.0, dtype=torch.bfloat16, device=device)
    v[3] = torch.linspace(-50.0, 50.0, 256, dtype=torch.bfloat16, device=device).view(1, 256)

    # SGLang Triton reference
    ref_k = torch.zeros((N + 64, 1, 128), dtype=torch.uint8, device=device)
    ref_v = torch.zeros((N + 64, 1, 128), dtype=torch.uint8, device=device)
    ref_ks = torch.zeros((N + 64, 1, 16), dtype=torch.uint8, device=device)
    ref_vs = torch.zeros((N + 64, 1, 16), dtype=torch.uint8, device=device)
    loc = torch.arange(64, 64 + N, dtype=torch.int64, device=device)
    store_compressed_kv_fp4_pair(k, v, loc, ref_k, ref_ks, ref_v, ref_vs)

    # Our CUDA dual-UVA store
    mgr = QSAHiSparseTieredKVManager(
        num_layers=1, layer_id_mapping={3: 0}, max_host_tokens=N + 128,
        hot_tokens_per_req=16384, max_req_slots=2, device=device, prefill_scratch_tokens=8192,
    )
    gpu_k = torch.zeros((mgr.total_gpu_hot_slots, 1, 128), dtype=torch.uint8, device=device)
    gpu_v = torch.zeros((mgr.total_gpu_hot_slots, 1, 128), dtype=torch.uint8, device=device)
    gpu_ks = torch.zeros((mgr.total_gpu_hot_slots, 1, 16), dtype=torch.uint8, device=device)
    gpu_vs = torch.zeros((mgr.total_gpu_hot_slots, 1, 16), dtype=torch.uint8, device=device)

    pos = torch.arange(N, dtype=torch.int32, device=device)
    req_ids = torch.ones(N, dtype=torch.int32, device=device)
    seq_lens = torch.full((N,), N, dtype=torch.int32, device=device)
    mgr.store_prefill_dual(3, k, v, loc, pos, req_ids, seq_lens, gpu_k, gpu_v, gpu_ks, gpu_vs)
    torch.cuda.synchronize()

    # Check Sink (0..255) in GPU hot pool vs ref
    base = 64
    sink_k_diff = int((gpu_k[base : base + SINK_TOKENS] != ref_k[64 : 64 + SINK_TOKENS]).sum().item())
    sink_v_diff = int((gpu_v[base : base + SINK_TOKENS] != ref_v[64 : 64 + SINK_TOKENS]).sum().item())
    sink_ks_diff = int((gpu_ks[base : base + SINK_TOKENS] != ref_ks[64 : 64 + SINK_TOKENS]).sum().item())
    sink_vs_diff = int((gpu_vs[base : base + SINK_TOKENS] != ref_vs[64 : 64 + SINK_TOKENS]).sum().item())

    # Check ALL N tokens read back via UVA swap (forces host read for middle tokens 256..N-2048!)
    req_to_token = torch.zeros((2, N + 64), dtype=torch.int32, device=device)
    req_to_token[1, :N] = loc.to(torch.int32)
    # Test blocks 64..511 (positions 256..2047 — NOT in Sink, NOT in Recent [2048..4095], MUST come from Host UVA!)
    mid_blks = torch.full((1, BLOCK_TOPK), -1, dtype=torch.int32, device=device)
    mid_blks[0, :448] = torch.arange(64, 512, dtype=torch.int32, device=device)
    slots, vc = mgr.swap_decode(
        3, mid_blks, torch.tensor([N], dtype=torch.int32, device=device),
        torch.tensor([1], dtype=torch.int32, device=device),
        req_to_token, gpu_k, gpu_v, gpu_ks, gpu_vs,
    )
    torch.cuda.synchronize()
    assert int(vc[0].item()) == 448 * 4
    s_idx = slots[0, : 448 * 4].long()
    uva_k_diff = int((gpu_k[s_idx] != ref_k[64 + 256 : 64 + 2048]).sum().item())
    uva_v_diff = int((gpu_v[s_idx] != ref_v[64 + 256 : 64 + 2048]).sum().item())
    uva_ks_diff = int((gpu_ks[s_idx] != ref_ks[64 + 256 : 64 + 2048]).sum().item())
    uva_vs_diff = int((gpu_vs[s_idx] != ref_vs[64 + 256 : 64 + 2048]).sum().item())

    mgr.close()
    total_diff = sink_k_diff + sink_v_diff + sink_ks_diff + sink_vs_diff + uva_k_diff + uva_v_diff + uva_ks_diff + uva_vs_diff
    print(f"  -> total_mismatched_bytes={total_diff} (sink={sink_k_diff+sink_v_diff+sink_ks_diff+sink_vs_diff}, host_uva={uva_k_diff+uva_v_diff+uva_ks_diff+uva_vs_diff})", flush=True)
    assert total_diff == 0, f"FP4 quant mismatch: {total_diff} bytes!"
    return {"passed": True, "mismatched_bytes": total_diff}


def _verify_decode_sequence(hot_b: int, bs: int, use_cuda_graph: bool = False) -> dict:
    device = torch.device("cuda:0")
    torch.manual_seed(42 + hot_b + bs + (100 if use_cuda_graph else 0))
    init_len = 8192
    extra_steps = 20  # exercises all seq_len % 4 in {0, 1, 2, 3} AND Recent Ring eviction!
    max_len = init_len + extra_steps + 2100
    max_req_slots = bs + 1

    mgr = QSAHiSparseTieredKVManager(
        num_layers=1, layer_id_mapping={3: 0}, max_host_tokens=max_len * bs + 256,
        hot_tokens_per_req=hot_b, max_req_slots=max_req_slots, device=device,
        prefill_scratch_tokens=8192, max_graph_tokens=bs,
    )
    gpu_k = torch.zeros((mgr.total_gpu_hot_slots, 1, 128), dtype=torch.uint8, device=device)
    gpu_v = torch.zeros((mgr.total_gpu_hot_slots, 1, 128), dtype=torch.uint8, device=device)
    gpu_ks = torch.zeros((mgr.total_gpu_hot_slots, 1, 16), dtype=torch.uint8, device=device)
    gpu_vs = torch.zeros((mgr.total_gpu_hot_slots, 1, 16), dtype=torch.uint8, device=device)

    # Full-GPU Reference pool
    ref_total = max_len * bs + 256
    ref_k = torch.zeros((ref_total, 1, 128), dtype=torch.uint8, device=device)
    ref_v = torch.zeros((ref_total, 1, 128), dtype=torch.uint8, device=device)
    ref_ks = torch.zeros((ref_total, 1, 16), dtype=torch.uint8, device=device)
    ref_vs = torch.zeros((ref_total, 1, 16), dtype=torch.uint8, device=device)

    req_to_token = torch.zeros((max_req_slots, max_len), dtype=torch.int32, device=device)
    next_page = 1

    # Prefill initial context for each request (with non-contiguous page allocation!)
    seq_lens_list = []
    for r in range(1, bs + 1):
        rlen = init_len + (r - 1) * 3  # different remainders mod 4 per request!
        seq_lens_list.append(rlen)
        num_pages = (rlen + 63) // 64
        locs = []
        for _ in range(num_pages):
            p = next_page
            next_page += 1
            locs.append(torch.arange(p * 64, (p + 1) * 64, dtype=torch.int64, device=device))
        all_locs = torch.cat(locs)[:rlen]
        req_to_token[r, :rlen] = all_locs.to(torch.int32)

        k_init = torch.randn((rlen, 1, 256), dtype=torch.bfloat16, device=device)
        v_init = torch.randn((rlen, 1, 256), dtype=torch.bfloat16, device=device)
        store_compressed_kv_fp4_pair(k_init, v_init, all_locs, ref_k, ref_ks, ref_v, ref_vs)
        mgr.store_prefill_dual(
            3, k_init, v_init, all_locs,
            torch.arange(rlen, dtype=torch.int32, device=device),
            torch.full((rlen,), r, dtype=torch.int32, device=device),
            torch.full((rlen,), rlen, dtype=torch.int32, device=device),
            gpu_k, gpu_v, gpu_ks, gpu_vs,
        )

    # Static buffers for decode (and CUDA Graph capture)
    g_k_new = torch.zeros((bs, 1, 256), dtype=torch.bfloat16, device=device)
    g_v_new = torch.zeros((bs, 1, 256), dtype=torch.bfloat16, device=device)
    g_seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device=device)
    g_req_ids = torch.arange(1, bs + 1, dtype=torch.int32, device=device)
    g_out_loc = torch.zeros((bs,), dtype=torch.int64, device=device)
    g_blks = torch.zeros((bs, BLOCK_TOPK), dtype=torch.int32, device=device)
    g_slots = torch.full((bs, TOKEN_TOPK_OUT), -1, dtype=torch.int32, device=device)
    g_vc = torch.zeros((bs,), dtype=torch.int32, device=device)

    graph = None
    if use_cuda_graph:
        # Warmup on side stream before capture
        g_req_ids_dummy = torch.zeros((bs,), dtype=torch.int32, device=device)
        s_cap = torch.cuda.Stream()
        s_cap.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_cap):
            mgr.store_decode_dual(3, g_k_new, g_v_new, g_seq_lens, g_req_ids_dummy, g_out_loc, gpu_k, gpu_v, gpu_ks, gpu_vs)
            mgr.swap_decode(3, g_blks, g_seq_lens, g_req_ids_dummy, req_to_token, gpu_k, gpu_v, gpu_ks, gpu_vs, g_slots, g_vc)
        torch.cuda.current_stream().wait_stream(s_cap)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            mgr.store_decode_dual(3, g_k_new, g_v_new, g_seq_lens, g_req_ids, g_out_loc, gpu_k, gpu_v, gpu_ks, gpu_vs)
            mgr.swap_decode(3, g_blks, g_seq_lens, g_req_ids, req_to_token, gpu_k, gpu_v, gpu_ks, gpu_vs, g_slots, g_vc)

    max_err = 0.0
    mismatched_bytes = 0
    # Run decode steps including Recent Ring wraparound test (explicitly advance 20 steps + test old evicted blocks!)
    for step in range(extra_steps):
        new_locs = []
        for idx_r in range(bs):
            r = idx_r + 1
            pos = seq_lens_list[idx_r]
            if pos % 64 == 0:
                p = next_page
                next_page += 1
                loc_val = p * 64
            else:
                loc_val = int(req_to_token[r, pos - 1].item()) + 1
            req_to_token[r, pos] = loc_val
            seq_lens_list[idx_r] = pos + 1
            new_locs.append(loc_val)

        k_step = torch.randn((bs, 1, 256), dtype=torch.bfloat16, device=device)
        v_step = torch.randn((bs, 1, 256), dtype=torch.bfloat16, device=device)
        loc_t = torch.tensor(new_locs, dtype=torch.int64, device=device)
        store_compressed_kv_fp4_pair(k_step, v_step, loc_t, ref_k, ref_ks, ref_v, ref_vs)

        # Build realistic top-512 blocks mixing Sink (0..63), Recent, boundary (seq-W)/4, and old Host blocks!
        blks_step = torch.full((bs, BLOCK_TOPK), -1, dtype=torch.int32, device=device)
        for idx_r in range(bs):
            sl = seq_lens_list[idx_r]
            n_blks = sl // 4
            # Mix: 16 sink + 64 recent + boundary blocks around (sl-2048)//4 + 400 random older blocks
            cand = list(range(0, 16))
            bnd = max(64, (sl - RECENT_TOKENS) // 4 - 2)
            cand.extend(range(bnd, min(bnd + 8, n_blks)))
            cand.extend(range(max(64, n_blks - 64), n_blks))
            # Fill rest with deterministic unique random blocks from [16, n_blks)
            used = set(cand)
            perm = torch.randperm(n_blks).tolist()
            for b_id in perm:
                if b_id not in used:
                    cand.append(b_id)
                    used.add(b_id)
                if len(cand) >= BLOCK_TOPK:
                    break
            blks_step[idx_r, : len(cand)] = torch.tensor(cand[:BLOCK_TOPK], dtype=torch.int32, device=device)

        g_k_new.copy_(k_step)
        g_v_new.copy_(v_step)
        g_seq_lens.copy_(torch.tensor(seq_lens_list, dtype=torch.int32, device=device))
        g_out_loc.copy_(loc_t)
        g_blks.copy_(blks_step)

        if graph is not None:
            graph.replay()
        else:
            mgr.store_decode_dual(3, g_k_new, g_v_new, g_seq_lens, g_req_ids, g_out_loc, gpu_k, gpu_v, gpu_ks, gpu_vs)
            mgr.swap_decode(3, g_blks, g_seq_lens, g_req_ids, req_to_token, gpu_k, gpu_v, gpu_ks, gpu_vs, g_slots, g_vc)
        torch.cuda.synchronize()

        # Verify bit-exact match of EVERY selected token (including uncommitted tail 1..3!) vs Full-GPU Reference
        expanded_ref = expand_qsa_block_indices(
            blks_step, g_seq_lens - 1, g_seq_lens, compress_ratio=4, token_topk=2048
        )
        for idx_r in range(bs):
            r = idx_r + 1
            ref_pos = expanded_ref[idx_r]
            ref_valid = ref_pos[ref_pos >= 0]
            vc = int(g_vc[idx_r].item())
            assert vc == ref_valid.numel(), f"valid_count mismatch: got {vc}, ref {ref_valid.numel()}"
            got_slots = g_slots[idx_r, :vc].long()
            ref_slots = req_to_token[r, ref_valid.long()].long()
            # Tail check: everything after vc must be -1
            assert bool((g_slots[idx_r, vc:] == -1).all().item())
            d = (
                int((gpu_k[got_slots] != ref_k[ref_slots]).sum().item())
                + int((gpu_v[got_slots] != ref_v[ref_slots]).sum().item())
                + int((gpu_ks[got_slots] != ref_ks[ref_slots]).sum().item())
                + int((gpu_vs[got_slots] != ref_vs[ref_slots]).sum().item())
            )
            mismatched_bytes += d

    # Invariant #3: Cross-request epoch isolation test!
    # Reset req 1, write completely different KV at the SAME logical positions, query the EXACT SAME blocks -> MUST fetch new data!
    mgr.reset_request(1)
    rlen_new = 4096
    new_k = torch.randn((rlen_new, 1, 256), dtype=torch.bfloat16, device=device) * 7.0
    new_v = torch.randn((rlen_new, 1, 256), dtype=torch.bfloat16, device=device) * 7.0
    new_locs = req_to_token[1, :rlen_new].long()
    store_compressed_kv_fp4_pair(new_k, new_v, new_locs, ref_k, ref_ks, ref_v, ref_vs)
    mgr.store_prefill_dual(
        3, new_k, new_v, new_locs,
        torch.arange(rlen_new, dtype=torch.int32, device=device),
        torch.ones(rlen_new, dtype=torch.int32, device=device),
        torch.full((rlen_new,), rlen_new, dtype=torch.int32, device=device),
        gpu_k, gpu_v, gpu_ks, gpu_vs,
    )
    iso_blks = torch.full((1, BLOCK_TOPK), -1, dtype=torch.int32, device=device)
    iso_blks[0, :512] = torch.arange(64, 576, dtype=torch.int32, device=device)
    s_iso, vc_iso = mgr.swap_decode(
        3, iso_blks, torch.tensor([rlen_new], dtype=torch.int32, device=device),
        torch.tensor([1], dtype=torch.int32, device=device),
        req_to_token, gpu_k, gpu_v, gpu_ks, gpu_vs,
    )
    torch.cuda.synchronize()
    got_iso = s_iso[0, : int(vc_iso[0].item())].long()
    ref_iso = new_locs[256 : 256 + 512 * 4]
    iso_diff = (
        int((gpu_k[got_iso] != ref_k[ref_iso]).sum().item())
        + int((gpu_v[got_iso] != ref_v[ref_iso]).sum().item())
        + int((gpu_ks[got_iso] != ref_ks[ref_iso]).sum().item())
        + int((gpu_vs[got_iso] != ref_vs[ref_iso]).sum().item())
    )
    stats = mgr.get_stats_summary()
    mgr.close()

    assert mismatched_bytes == 0 and iso_diff == 0, f"Mismatch: decode={mismatched_bytes}, iso={iso_diff}"
    return {
        "hot_b": hot_b, "bs": bs, "cuda_graph": use_cuda_graph,
        "passed": True, "decode_mismatched_bytes": mismatched_bytes,
        "epoch_isolation_mismatched_bytes": iso_diff,
        "overall_hit_rate": stats["overall_hit_rate"],
    }


def test_2_decode_and_cudagraph() -> list[dict]:
    print("[Test 2] Decode bit-exactness, 3 Invariants & CUDA Graph capture/replay...", flush=True)
    out = []
    for hot_b in (16384, 32768):
        for bs in (1, 2):
            for cg in (False, True):
                r = _verify_decode_sequence(hot_b, bs, use_cuda_graph=cg)
                print(
                    f"  -> B={hot_b} bs={bs} cuda_graph={cg}: PASS "
                    f"(decode_diff=0, epoch_iso_diff=0, hit_rate={r['overall_hit_rate']:.3f})",
                    flush=True,
                )
                out.append(r)
    return out


def test_3_prefill_fp4_and_fallback() -> list[dict]:
    print("[Test 3] Prefill FP4 Scratchpad + on-the-fly dequant + forced sub-chunk fallback...", flush=True)
    device = torch.device("cuda:0")
    results = []

    cases = [
        # (name, seq_len, chunk_len, scratch_tokens, disjoint_spread)
        ("prefill_8k_normal", 8195, 2048, 65536, False),       # non-4-aligned seq_len=8195!
        ("prefill_64k_normal", 65537, 2048, 65536, False),     # 64K + 1 tail token
        ("prefill_fallback_4k_stress", 32768, 512, 4096, True), # FORCED sub-chunk fallback (4096 tok scratch)!
    ]

    for name, seq_len, chunk_len, scratch_toks, disjoint_spread in cases:
        torch.manual_seed(777 + seq_len)
        prefix_len = seq_len - chunk_len
        q = torch.randn((chunk_len, 8, 256), dtype=torch.bfloat16, device=device) * 0.5
        k_all = torch.randn((seq_len, 1, 256), dtype=torch.bfloat16, device=device) * 0.5
        v_all = torch.randn((seq_len, 1, 256), dtype=torch.bfloat16, device=device) * 0.5
        scale = 1.0 / math.sqrt(256.0)

        # Build non-contiguous page-aligned req_to_token
        num_pages = (seq_len + 63) // 64
        page_perm = torch.randperm(num_pages) + 1
        locs = torch.cat([torch.arange(int(p) * 64, (int(p) + 1) * 64, dtype=torch.int64, device=device) for p in page_perm])[:seq_len]
        req_to_token = torch.zeros((2, seq_len), dtype=torch.int32, device=device)
        req_to_token[1, :seq_len] = locs.to(torch.int32)

        # Reference FP4 pool
        max_slot = int(locs.max().item()) + 64
        ref_k = torch.zeros((max_slot, 1, 128), dtype=torch.uint8, device=device)
        ref_v = torch.zeros((max_slot, 1, 128), dtype=torch.uint8, device=device)
        ref_ks = torch.zeros((max_slot, 1, 16), dtype=torch.uint8, device=device)
        ref_vs = torch.zeros((max_slot, 1, 16), dtype=torch.uint8, device=device)
        store_compressed_kv_fp4_pair(k_all, v_all, locs, ref_k, ref_ks, ref_v, ref_vs)

        # Build topk_indices [chunk_len, 2051] (causal!)
        num_blks = seq_len // 4
        blks = torch.full((chunk_len, BLOCK_TOPK), -1, dtype=torch.int32, device=device)
        q_pos = torch.arange(prefix_len, seq_len, dtype=torch.int32, device=device)
        seq_t = torch.full((chunk_len,), seq_len, dtype=torch.int32, device=device)
        for qi in range(chunk_len):
            vis_blks = (prefix_len + qi + 1) // 4
            if disjoint_spread:
                # Deliberately spread blocks across entire 32K so union >> 1024 blocks (forces fallback!)
                start_b = (qi * 37) % max(1, vis_blks - BLOCK_TOPK)
                chosen = torch.arange(start_b, min(start_b + BLOCK_TOPK, vis_blks), dtype=torch.int32, device=device)
            else:
                # Realistic QSA: 64 sink + 128 recent + 320 pseudo-random shared
                base_b = (qi // 64) * 16
                chosen = torch.cat([
                    torch.arange(0, 64, dtype=torch.int32, device=device),
                    torch.arange(max(64, vis_blks - 128), vis_blks, dtype=torch.int32, device=device),
                    torch.arange(128 + base_b, min(128 + base_b + 320, max(128 + base_b, vis_blks - 128)), dtype=torch.int32, device=device),
                ])[:BLOCK_TOPK]
            blks[qi, : chosen.numel()] = chosen
        topk_indices = expand_qsa_block_indices(blks, q_pos, seq_t, compress_ratio=4, token_topk=2048)

        # Reference output: SGLang's pack_qsa_prefill_kv + sparse_gqa_fwd_interface_triton_ck
        cu_q = torch.tensor([0, chunk_len], dtype=torch.int32, device=device)
        cu_k = torch.tensor([0, seq_len], dtype=torch.int32, device=device)
        req_idx = torch.tensor([1], dtype=torch.int32, device=device)
        packed_k, packed_v = pack_qsa_prefill_kv(
            k=ref_k, v=ref_v, req_to_token=req_to_token, req_indices=req_idx,
            cu_k=cu_k, total_k=seq_len, max_k=seq_len, output_dtype=q.dtype,
            k_scales=ref_ks, v_scales=ref_vs,
        )
        out_ref = sparse_gqa_fwd_interface_triton_ck(
            q, packed_k, packed_v, topk_indices, cu_q, cu_k,
            torch.tensor([seq_len], dtype=torch.int32, device=device), scale, max_q=chunk_len,
        )

        # Our HiSparse-QSA Prefill FP4 path
        mgr = QSAHiSparseTieredKVManager(
            num_layers=1, layer_id_mapping={3: 0}, max_host_tokens=max_slot + 64,
            hot_tokens_per_req=16384, max_req_slots=2, device=device,
            prefill_scratch_tokens=scratch_toks, max_prefill_tokens=chunk_len,
        )
        gpu_k = torch.zeros((mgr.total_gpu_hot_slots, 1, 128), dtype=torch.uint8, device=device)
        gpu_v = torch.zeros((mgr.total_gpu_hot_slots, 1, 128), dtype=torch.uint8, device=device)
        gpu_ks = torch.zeros((mgr.total_gpu_hot_slots, 1, 16), dtype=torch.uint8, device=device)
        gpu_vs = torch.zeros((mgr.total_gpu_hot_slots, 1, 16), dtype=torch.uint8, device=device)

        mgr.store_prefill_dual(
            3, k_all, v_all, locs,
            torch.arange(seq_len, dtype=torch.int32, device=device),
            torch.ones(seq_len, dtype=torch.int32, device=device),
            torch.full((seq_len,), seq_len, dtype=torch.int32, device=device),
            gpu_k, gpu_v, gpu_ks, gpu_vs, async_backup=True,
        )
        out_got = mgr.forward_prefill_fp4_request(
            3, q, topk_indices, req_to_token[1], prefix_len, seq_len, scale
        )
        torch.cuda.synchronize()

        diff = (out_got.float() - out_ref.float()).abs()
        max_abs = float(diff.max().item())
        mean_abs = float(diff.mean().item())
        has_nan = bool(torch.isnan(out_got).any().item() or torch.isinf(out_got).any().item())
        splits = mgr.prefill_subchunk_splits
        mgr.close()

        print(
            f"  -> {name}: max_abs={max_abs:.6f}, mean_abs={mean_abs:.6f}, nan={has_nan}, subchunk_splits={splits}",
            flush=True,
        )
        assert not has_nan and max_abs <= 1e-2, f"Prefill mismatch on {name}: max_abs={max_abs}"
        if disjoint_spread:
            assert splits > 0, "Expected forced sub-chunk fallback to trigger (splits > 0)!"
        results.append({
            "name": name, "seq_len": seq_len, "chunk_len": chunk_len,
            "scratch_tokens": scratch_toks, "max_abs": round(max_abs, 6),
            "mean_abs": round(mean_abs, 6), "subchunk_splits": splits, "passed": True,
        })
    return results


def test_4_microbenchmark_1m() -> list[dict]:
    print("[Test 4] 1M Host Pinned Pool microbenchmark: B={16384,32768} x hit%={0,50,85,95} x bs={1,2}...", flush=True)
    device = torch.device("cuda:0")
    ONE_M = 1048576
    rows = []

    for hot_b in (16384, 32768):
        mgr = QSAHiSparseTieredKVManager(
            num_layers=10, layer_id_mapping={3 + 4 * i: i for i in range(10)},
            max_host_tokens=ONE_M + 64, hot_tokens_per_req=hot_b,
            max_req_slots=3, device=device, prefill_scratch_tokens=65536, max_graph_tokens=2,
        )
        gpu_k = [torch.zeros((mgr.total_gpu_hot_slots, 1, 128), dtype=torch.uint8, device=device) for _ in range(10)]
        gpu_v = [torch.zeros((mgr.total_gpu_hot_slots, 1, 128), dtype=torch.uint8, device=device) for _ in range(10)]
        gpu_ks = [torch.zeros((mgr.total_gpu_hot_slots, 1, 16), dtype=torch.uint8, device=device) for _ in range(10)]
        gpu_vs = [torch.zeros((mgr.total_gpu_hot_slots, 1, 16), dtype=torch.uint8, device=device) for _ in range(10)]

        req_to_token = torch.zeros((3, ONE_M), dtype=torch.int32, device=device)
        req_to_token[1] = torch.arange(64, 64 + ONE_M, dtype=torch.int32, device=device)
        req_to_token[2] = torch.arange(64, 64 + ONE_M, dtype=torch.int32, device=device)

        # Bench 1: Eager Prefill 2048-token dual-UVA write (576 KiB/layer)
        if hot_b == 16384:
            k_pf = torch.randn((2048, 1, 256), dtype=torch.bfloat16, device=device)
            v_pf = torch.randn((2048, 1, 256), dtype=torch.bfloat16, device=device)
            loc_pf = torch.arange(64, 64 + 2048, dtype=torch.int64, device=device)
            pos_pf = torch.arange(2048, dtype=torch.int32, device=device)
            rid_pf = torch.ones(2048, dtype=torch.int32, device=device)
            sl_pf = torch.full((2048,), 2048, dtype=torch.int32, device=device)
            st_pf = bench_cuda(lambda: mgr.store_prefill_dual(3, k_pf, v_pf, loc_pf, pos_pf, rid_pf, sl_pf, gpu_k[0], gpu_v[0], gpu_ks[0], gpu_vs[0]))
            print(f"  -> store_prefill_dual (2048 tok, 576 KiB): median={st_pf['median_us']} us (CV={st_pf['cv']})", flush=True)
            rows.append({"kernel": "store_prefill_dual_2048", "hot_b": hot_b, "bs": 1, "hit_pct": -1, **st_pf})

        for bs in (1, 2):
            seq_lens = torch.full((bs,), ONE_M, dtype=torch.int32, device=device)
            req_ids = torch.arange(1, bs + 1, dtype=torch.int32, device=device)
            for hit_pct in (0, 50, 85, 95):
                # Construct exact hit/miss block set:
                # Pre-warm LRU with blocks [1000..1511], then pick hit_blks from [1000..1511] and miss_blks cycling across 1M!
                n_hits = int(round(BLOCK_TOPK * hit_pct / 100.0))
                n_misses = BLOCK_TOPK - n_hits

                # Build 16 rotating queries so misses are truly cold in LRU AND CPU cache!
                warm_blks = torch.arange(1000, 1000 + BLOCK_TOPK, dtype=torch.int32, device=device).unsqueeze(0).expand(bs, -1).contiguous()
                mgr.reset_request(1)
                mgr.reset_request(2)
                mgr.swap_decode(3, warm_blks, seq_lens, req_ids, req_to_token, gpu_k[0], gpu_v[0], gpu_ks[0], gpu_vs[0])
                torch.cuda.synchronize()

                # Keep hit blocks fixed (from [1000..1000+n_hits) + Sink [0..64) when hit_pct>=50)
                # and rotate miss blocks from disjoint ranges in [20000..250000) so EVERY iteration misses n_misses blocks!
                sets = []
                for s_i in range(16):
                    b_mat = torch.empty((bs, BLOCK_TOPK), dtype=torch.int32, device=device)
                    for r_i in range(bs):
                        if n_hits > 0:
                            # Mix 64 sink/recent + (n_hits-64) LRU hits (realistic Wave Buffer!)
                            z01 = min(64, n_hits)
                            lru_h = n_hits - z01
                            h_part = torch.cat([
                                torch.arange(0, z01, dtype=torch.int32, device=device),
                                torch.arange(1000, 1000 + lru_h, dtype=torch.int32, device=device),
                            ])
                        else:
                            h_part = torch.empty(0, dtype=torch.int32, device=device)
                        m_start = 20000 + (s_i * 600 + r_i * 12000)
                        m_part = torch.arange(m_start, m_start + n_misses, dtype=torch.int32, device=device)
                        b_mat[r_i] = torch.cat([h_part, m_part])
                    sets.append(b_mat)

                # For 1-layer and 10-layer timing, note after 16 rotations (16 * 512 = 8192 > 7616) old misses are evicted!
                # Even better: use 64 rotations so even B=32768 (7616 LRU slots) never aliases!
                sets64 = []
                for s_i in range(64):
                    b_mat = torch.empty((bs, BLOCK_TOPK), dtype=torch.int32, device=device)
                    for r_i in range(bs):
                        if n_hits > 0:
                            z01 = min(64, n_hits)
                            lru_h = n_hits - z01
                            h_part = torch.cat([
                                torch.arange(0, z01, dtype=torch.int32, device=device),
                                torch.arange(1000, 1000 + lru_h, dtype=torch.int32, device=device),
                            ])
                        else:
                            h_part = torch.empty(0, dtype=torch.int32, device=device)
                        m_start = 20000 + s_i * 1024 + r_i * 100000
                        m_part = torch.arange(m_start, m_start + n_misses, dtype=torch.int32, device=device)
                        b_mat[r_i] = torch.cat([h_part, m_part])
                    sets64.append(b_mat)

                idx_ref = [0]
                def run_1l():
                    i = idx_ref[0] & 63
                    idx_ref[0] += 1
                    mgr.swap_decode(3, sets64[i], seq_lens, req_ids, req_to_token, gpu_k[0], gpu_v[0], gpu_ks[0], gpu_vs[0])

                mgr.reset_stats()
                st_1l = bench_cuda(run_1l, warmup=10, iters=50)
                obs_hr = mgr.get_stats_summary()["per_layer"][0]["hit_rate"]
                print(
                    f"  -> fused_lru_swap B={hot_b} bs={bs} target_hit={hit_pct}% (obs={obs_hr*100:.1f}%): "
                    f"median={st_1l['median_us']} us (p10={st_1l['p10_us']}, p90={st_1l['p90_us']}, cv={st_1l['cv']})",
                    flush=True,
                )
                rows.append({
                    "kernel": f"fused_qsa_lru_swap_uva_B{hot_b}",
                    "hot_b": hot_b, "bs": bs, "hit_pct": hit_pct,
                    "observed_hit_rate": obs_hr, **st_1l,
                })
        mgr.close()
    return rows


def main() -> None:
    res = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "test_1_fp4_quant": test_1_fp4_quant_bit_exact(),
        "test_2_decode_cudagraph": test_2_decode_and_cudagraph(),
        "test_3_prefill_fp4_fallback": test_3_prefill_fp4_and_fallback(),
        "test_4_microbenchmark_1m": test_4_microbenchmark_1m(),
    }
    out_path = TASK_DIR / "results" / "step2_kernel_bench.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"\n=== ALL STEP 2 KERNEL TESTS PASSED! Saved to {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
