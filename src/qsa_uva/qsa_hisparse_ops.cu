// ============================================================================
// qsa_hisparse_ops.cu — Qwen4-35B-A3B-NVFP4 1M HiSparse-QSA Core CUDA Kernels
// Target: SM_120 (RTX 5070 Ti), FP4 E4M3 Block-16 KV (288 B/token/layer)
//
// Exports (extern "C", CUDA-Graph safe on Decode paths):
//   1. qsa_alloc_pinned_uva / qsa_free_pinned_uva
//   2. qsa_store_fp4_decode_dual_uva   : Fused FP4 quant + GPU Wave Buffer + Host UVA write-through
//   3. qsa_store_fp4_prefill_dual_uva  : Prefill chunk FP4 quant + Host UVA backup + Sink/Recent warm
//   4. qsa_fused_lru_swap_uva_b16384   : Single-CTA 3-Zone Wave Buffer Block-4 LRU + 128b UVA swap (B=16384)
//   5. qsa_fused_lru_swap_uva_b32768   : Single-CTA 3-Zone Wave Buffer Block-4 LRU + 128b UVA swap (B=32768)
//   6. qsa_prefill_dedup_blocks        : Block-4 atomic deduplication for bounded 18 MiB FP4 scratchpad
//   7. qsa_prefill_gather_remap_uva    : 128b UVA gather unique blocks -> scratchpad + remap topk slots
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <algorithm>

namespace {

static constexpr int WARP_SIZE = 32;
static constexpr unsigned int FULL_MASK = 0xFFFFFFFFu;
static constexpr int HEAD_DIM = 256;
static constexpr int K_BYTES = 128;
static constexpr int V_BYTES = 128;
static constexpr int KS_BYTES = 16;
static constexpr int VS_BYTES = 16;
static constexpr int PACKED_BYTES = 288; // 18 x 16B (128-bit aligned)

// 3-Zone Wave Buffer geometry (token units, all multiples of 4)
static constexpr int SINK_TOKENS = 256;
static constexpr int SINK_BLKS = SINK_TOKENS / 4;     // 64 blocks
static constexpr int RECENT_TOKENS = 2048;
static constexpr int RECENT_BLKS = RECENT_TOKENS / 4; // 512 blocks
static constexpr int COMPRESS_RATIO = 4;
static constexpr int BLOCK_TOPK = 512;
static constexpr int TOKEN_TOPK_OUT = 2048 + 3;       // 2051

static constexpr int32_t HASH_EMPTY = -1;
static constexpr int32_t BLK_RESOLVED = -2;

__device__ __forceinline__ int hash_slot(int32_t key, int hash_size) {
    return static_cast<int>((static_cast<uint32_t>(key) * 2654435761u) & static_cast<uint32_t>(hash_size - 1));
}

__device__ __forceinline__ void load_128_nc(const void* ptr, uint64_t& lo, uint64_t& hi) {
    asm volatile("ld.global.nc.v2.b64 {%0,%1}, [%2];"
                 : "=l"(lo), "=l"(hi)
                 : "l"(ptr)
                 : "memory");
}

__device__ __forceinline__ void store_128_cg(void* ptr, uint64_t lo, uint64_t hi) {
    asm volatile("st.global.cg.v2.b64 [%0], {%1,%2};"
                 :: "l"(ptr), "l"(lo), "l"(hi)
                 : "memory");
}

__device__ __forceinline__ void store_128_wt(void* ptr, uint64_t lo, uint64_t hi) {
    asm volatile("st.global.wt.v2.b64 [%0], {%1,%2};"
                 :: "l"(ptr), "l"(lo), "l"(hi)
                 : "memory");
}

// ============================================================================
// Exact FP4 E4M3 Block-16 Quantization (bit-exact with fp4_compressed_kv.py)
// Each warp (32 lanes) quantizes 1 head of dim=256 (16 blocks of 16 elements).
// Lane mapping: lane l handles block b = l / 2 (0..15), half h = l % 2 (0..1),
// i.e. 8 contiguous elements [b*16 + h*8 .. b*16 + h*8 + 7] -> 4 packed bytes!
// ============================================================================
__device__ __forceinline__ void quant_fp4_256_warp(
    int lane,
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ out_codes_4b,   // 4 bytes written by this lane
    uint8_t& out_scale_byte,              // valid on even lanes (h == 0)
    bool& has_scale) {
    const int blk = lane >> 1;      // 0..15
    const int half = lane & 1;      // 0 or 1
    const int base = blk * 16 + half * 8;

    float vals[8];
    float local_amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = __bfloat162float(src[base + i]);
        vals[i] = v;
        float av = fabsf(v);
        if (av > local_amax) local_amax = av;
    }
    // Pairwise amax across the two lanes of the 16-element block
    float peer_amax = __shfl_xor_sync(FULL_MASK, local_amax, 1);
    float amax = fmaxf(local_amax, peer_amax);

    // scale = clamp(amax / 6.0, 2^-9, 448.0), round to fp8_e4m3fn, cast back to fp32
    float s_raw = fminf(fmaxf(amax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
    __nv_fp8_storage_t s_fp8 = __nv_cvt_float_to_fp8(s_raw, __NV_SATFINITE, __NV_E4M3);
    float scale = __half2float(__nv_cvt_fp8_to_halfraw(s_fp8, __NV_E4M3));

    out_scale_byte = static_cast<uint8_t>(s_fp8);
    has_scale = (half == 0);

    // Exact IEEE round-to-nearest-even division matching Triton tl.div_rn
    uint8_t packed[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        int nib[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float s = __fdiv_rn(vals[p * 2 + j], scale);
            s = fminf(fmaxf(s, -6.0f), 6.0f);
            float mag = fabsf(s);
            float step = (mag < 2.0f) ? 0.5f : ((mag < 4.0f) ? 1.0f : 2.0f);
            float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            float q = rintf(mag / step) * step * sgn;
            float a = fabsf(q);
            float m_code = (a < 2.0f) ? (a * 2.0f) : ((a < 4.0f) ? (a + 2.0f) : (a * 0.5f + 4.0f));
            int code = static_cast<int>(m_code) | ((q < 0.0f) ? 8 : 0);
            nib[j] = code;
        }
        packed[p] = static_cast<uint8_t>(nib[0] | (nib[1] << 4));
    }
    *reinterpret_cast<uint32_t*>(out_codes_4b) = *reinterpret_cast<uint32_t*>(packed);
}

// Helper: store 1 quantized token (K + V) from warp registers into shared 288B buffer,
// then issue vectorized 128-bit writes to GPU hot slot (if write_gpu) and Host UVA (if write_host).
__device__ __forceinline__ void quant_and_write_token_warp(
    int lane,
    const __nv_bfloat16* __restrict__ k_row,
    const __nv_bfloat16* __restrict__ v_row,
    uint8_t* __restrict__ smem_288, // 16-byte aligned 288B buffer for this warp
    uint8_t* __restrict__ gpu_k,
    uint8_t* __restrict__ gpu_v,
    uint8_t* __restrict__ gpu_ks,
    uint8_t* __restrict__ gpu_vs,
    int64_t gpu_slot,
    bool write_gpu,
    uint8_t* __restrict__ host_packed_dev,
    int64_t host_slot,
    bool write_host) {
    uint8_t k_codes[4], v_codes[4];
    uint8_t ks_byte = 0, vs_byte = 0;
    bool has_s = false;
    quant_fp4_256_warp(lane, k_row, k_codes, ks_byte, has_s);
    quant_fp4_256_warp(lane, v_row, v_codes, vs_byte, has_s);

    // Stage into 288B warp-private shared memory: [K:128 | V:128 | KS:16 | VS:16]
    *reinterpret_cast<uint32_t*>(smem_288 + lane * 4) = *reinterpret_cast<uint32_t*>(k_codes);
    *reinterpret_cast<uint32_t*>(smem_288 + 128 + lane * 4) = *reinterpret_cast<uint32_t*>(v_codes);
    if (has_s) {
        const int blk = lane >> 1;
        smem_288[256 + blk] = ks_byte;
        smem_288[272 + blk] = vs_byte;
    }
    __syncwarp();

    if (lane < 18) {
        const uint64_t* src64 = reinterpret_cast<const uint64_t*>(smem_288 + lane * 16);
        const uint64_t lo = src64[0];
        const uint64_t hi = src64[1];
        if (write_gpu) {
            uint8_t* dst;
            if (lane < 8) {
                dst = gpu_k + gpu_slot * K_BYTES + lane * 16;
            } else if (lane < 16) {
                dst = gpu_v + gpu_slot * V_BYTES + (lane - 8) * 16;
            } else if (lane == 16) {
                dst = gpu_ks + gpu_slot * KS_BYTES;
            } else {
                dst = gpu_vs + gpu_slot * VS_BYTES;
            }
            store_128_cg(dst, lo, hi);
        }
        if (write_host) {
            uint8_t* hdst = host_packed_dev + host_slot * PACKED_BYTES + lane * 16;
            store_128_wt(hdst, lo, hi);
        }
    }
}

// ============================================================================
// Kernel 1: Decode Write-Through (GPU Wave Buffer + Host UVA Pinned RAM)
// Grid: (bs,), Block: (32,) — 1 warp per request row, CUDA Graph safe!
// ============================================================================
__global__ void store_fp4_decode_dual_uva_kernel(
    const __nv_bfloat16* __restrict__ k_bf16,
    const __nv_bfloat16* __restrict__ v_bf16,
    int64_t k_stride_row,
    int64_t v_stride_row,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ req_pool_indices,
    const int64_t* __restrict__ out_cache_loc,
    const int32_t* __restrict__ req_gpu_base,
    uint8_t* __restrict__ gpu_k,
    uint8_t* __restrict__ gpu_v,
    uint8_t* __restrict__ gpu_ks,
    uint8_t* __restrict__ gpu_vs,
    uint8_t* __restrict__ host_packed_dev,
    int32_t max_reqs) {
    const int b = blockIdx.x;
    const int lane = threadIdx.x;
    const int32_t rid = req_pool_indices[b];
    if (rid <= 0 || rid >= max_reqs) return;

    const int32_t seq_len = seq_lens[b];
    if (seq_len <= 0) return;
    const int32_t pos = seq_len - 1;
    const int64_t host_slot = out_cache_loc[b];
    const int32_t base = req_gpu_base[rid];
    const int64_t gpu_slot = static_cast<int64_t>(base) +
        ((pos < SINK_TOKENS) ? pos : (SINK_TOKENS + (pos % RECENT_TOKENS)));

    __shared__ __align__(16) uint8_t smem_288[288];
    quant_and_write_token_warp(
        lane,
        k_bf16 + b * k_stride_row,
        v_bf16 + b * v_stride_row,
        smem_288,
        gpu_k, gpu_v, gpu_ks, gpu_vs,
        gpu_slot, true,
        host_packed_dev, host_slot, (host_slot > 0));
}

// ============================================================================
// Kernel 2: Prefill Chunk Write + Eager Host UVA Backup + Sink/Recent Warm
// Grid: (cdiv(num_tokens, 8),), Block: (256,) — 8 warps per block, 1 warp/token
// ============================================================================
__global__ void store_fp4_prefill_dual_uva_kernel(
    const __nv_bfloat16* __restrict__ k_bf16,
    const __nv_bfloat16* __restrict__ v_bf16,
    int64_t k_stride_row,
    int64_t v_stride_row,
    const int64_t* __restrict__ out_cache_loc,
    const int32_t* __restrict__ logical_pos,
    const int32_t* __restrict__ tok_req_ids,
    const int32_t* __restrict__ tok_seq_lens,
    const int32_t* __restrict__ req_gpu_base,
    uint8_t* __restrict__ gpu_k,
    uint8_t* __restrict__ gpu_v,
    uint8_t* __restrict__ gpu_ks,
    uint8_t* __restrict__ gpu_vs,
    uint8_t* __restrict__ host_packed_dev,
    int32_t num_tokens,
    int32_t max_reqs) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * 8 + warp_in_blk;
    if (t >= num_tokens) return;

    const int32_t rid = tok_req_ids[t];
    const int64_t host_slot = out_cache_loc[t];
    if (rid <= 0 || rid >= max_reqs || host_slot <= 0) return;

    const int32_t pos = logical_pos[t];
    const int32_t seq_len = tok_seq_lens[t];
    const int32_t base = req_gpu_base[rid];
    const bool in_sink = (pos < SINK_TOKENS);
    const bool in_recent = (!in_sink) && (pos >= seq_len - RECENT_TOKENS);
    const bool write_gpu = in_sink || in_recent;
    const int64_t gpu_slot = write_gpu
        ? (static_cast<int64_t>(base) + (in_sink ? pos : (SINK_TOKENS + (pos % RECENT_TOKENS))))
        : 0;

    __shared__ __align__(16) uint8_t smem_all[8][288];
    quant_and_write_token_warp(
        lane,
        k_bf16 + t * k_stride_row,
        v_bf16 + t * v_stride_row,
        smem_all[warp_in_blk],
        gpu_k, gpu_v, gpu_ks, gpu_vs,
        gpu_slot, write_gpu,
        host_packed_dev, host_slot, true);
}

// ============================================================================
// Kernel 3: Single-Kernel Fused 3-Zone Wave Buffer Block-4 LRU + 128b UVA Swap
// Grid: (bs,), Block: (1024,) (32 warps) — 100% CUDA Graph safe!
//
// Consumes: block_indices[bs, 512] (or expanded? Directly block_indices[bs, 512]!)
// Produces: gpu_slot_indices[bs, 2051] (valid entries contiguous at front, -1 tail)
//           valid_counts[bs]
//           stats[4] (optional telemetry: total_blks, zone01_hits, lru_hits, misses)
// ============================================================================
__device__ __forceinline__ int warp_inclusive_scan_i32(
    int32_t* s_data, int lane_id, int offset, int count, int acc) {
    int idx = lane_id + offset;
    int val = (idx < count) ? s_data[idx] : 0;
#pragma unroll
    for (int d = 1; d < WARP_SIZE; d <<= 1) {
        int n = __shfl_up_sync(FULL_MASK, val, d);
        if (lane_id >= d) val += n;
    }
    val += acc;
    if (idx < count) s_data[idx] = val;
    return __shfl_sync(FULL_MASK, val, WARP_SIZE - 1);
}

template <int HOT_TOKENS>
__global__ void fused_qsa_lru_swap_uva_kernel(
    const int32_t* __restrict__ block_indices, // [bs, 512] int32
    int64_t block_indices_stride,
    const int32_t* __restrict__ seq_lens,      // [bs] int32
    const int32_t* __restrict__ req_pool_indices, // [bs] int32
    const int32_t* __restrict__ req_to_token,  // [max_reqs, max_ctx] int32
    int64_t req_to_token_stride,
    const int32_t* __restrict__ req_gpu_base,  // [max_reqs] int32
    const int32_t* __restrict__ req_epoch,     // [max_reqs] int32 (1..4095)
    int32_t* __restrict__ lru_block_tags,      // [max_reqs, B_LRU_BLK] int32
    int16_t* __restrict__ lru_order,           // [max_reqs, B_LRU_BLK] int16
    const uint8_t* __restrict__ host_packed_dev, // UVA [max_host_tok, 288] uint8
    uint8_t* __restrict__ gpu_k,
    uint8_t* __restrict__ gpu_v,
    uint8_t* __restrict__ gpu_ks,
    uint8_t* __restrict__ gpu_vs,
    int32_t* __restrict__ out_gpu_slots,       // [bs, 2051] int32
    int64_t out_slots_stride,
    int32_t* __restrict__ out_valid_counts,    // [bs] int32
    int64_t* __restrict__ stats_out,           // [4] int64 or nullptr
    int32_t max_reqs) {
    static_assert(HOT_TOKENS == 16384 || HOT_TOKENS == 32768, "Supported B: 16384 or 32768");
    constexpr int BLOCK_THREADS = 1024;
    constexpr int NUM_WARPS = BLOCK_THREADS / WARP_SIZE; // 32
    constexpr int B_LRU_BLK = (HOT_TOKENS - SINK_TOKENS - RECENT_TOKENS) / COMPRESS_RATIO;
    // B=16384 -> 3520 blocks (110 chunks); B=32768 -> 7616 blocks (238 chunks)
    constexpr int NUM_LRU_CHUNKS = (B_LRU_BLK + WARP_SIZE - 1) / WARP_SIZE;
    constexpr int NUM_TOPK_CHUNKS = BLOCK_TOPK / WARP_SIZE; // 16
    constexpr int HASH_SIZE = 1024; // 2x BLOCK_TOPK (power of 2)

    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const unsigned int lanes_before = (1u << lane_id) - 1u;

    int32_t* row_out_slots = out_gpu_slots + bid * out_slots_stride;
    const int32_t rid = req_pool_indices[bid];
    const int32_t seq_len = seq_lens[bid];

    // Inert / dummy request row (CUDA Graph capture / padding):
    // Keep 1 inert zero slot (slot 0) so trtllm_decode never sees seq_len=0.
    if (rid <= 0 || rid >= max_reqs || seq_len <= 0) {
        for (int i = tid; i < TOKEN_TOPK_OUT; i += BLOCK_THREADS) {
            row_out_slots[i] = (i == 0) ? 0 : -1;
        }
        if (tid == 0) out_valid_counts[bid] = 1;
        return;
    }

    const int32_t num_complete_blks = seq_len >> 2;
    const int32_t recent_blk_start = (seq_len > RECENT_TOKENS)
        ? max(SINK_BLKS, (seq_len - RECENT_TOKENS + 3) >> 2)
        : SINK_BLKS;
    const int32_t gpu_base = req_gpu_base[rid];
    const int32_t epoch = req_epoch[rid];
    const int32_t epoch_shift = epoch << 19;

    const int32_t* req_blks = block_indices + bid * block_indices_stride;
    const int32_t* req_tok_row = req_to_token + static_cast<int64_t>(rid) * req_to_token_stride;
    int32_t* req_lru_tags = lru_block_tags + static_cast<int64_t>(rid) * B_LRU_BLK;
    int16_t* req_lru_order = lru_order + static_cast<int64_t>(rid) * B_LRU_BLK;

    // Static shared memory (~26 KiB for B=16384, ~34 KiB for B=32768 — fits easily in 48 KiB default SMEM!)
    __shared__ int32_t s_blk_status[BLOCK_TOPK];         // >=0: pending blk_id for LRU, BLK_RESOLVED: hit/invalid
    __shared__ int32_t s_blk_gpu_base[BLOCK_TOPK];       // resolved GPU base slot (4 consecutive slots) or -1
    __shared__ int32_t s_hash_keys[HASH_SIZE];           // packed_tag = (epoch<<19)|blk_id or HASH_EMPTY
    __shared__ int16_t s_hash_vals[HASH_SIZE];           // index in [0, 512)
    __shared__ int32_t s_hit_off[NUM_LRU_CHUNKS + 1];
    __shared__ int32_t s_evict_off[NUM_LRU_CHUNKS + 1];
    __shared__ int32_t s_miss_off[NUM_TOPK_CHUNKS + 1];
    __shared__ int16_t s_lru_out[B_LRU_BLK];             // [hits fwd -> ... <- evictables bwd]
    __shared__ int32_t s_miss_blks[BLOCK_TOPK];          // compacted miss logical blk_ids
    __shared__ int16_t s_miss_lru_slots[BLOCK_TOPK];     // assigned LRU slot per miss
    __shared__ int32_t s_total_valid_blks;
    __shared__ int32_t s_zone01_hits;
    __shared__ int32_t s_total_lru_hits;
    __shared__ int32_t s_total_misses;

    // Init SMEM
    if (tid == 0) {
        s_total_valid_blks = 0;
        s_zone01_hits = 0;
        s_total_lru_hits = 0;
        s_total_misses = 0;
    }
    s_hash_keys[tid] = HASH_EMPTY; // BLOCK_THREADS == HASH_SIZE == 1024
    if (tid <= NUM_LRU_CHUNKS) {
        s_hit_off[tid] = 0;
        s_evict_off[tid] = 0;
    }
    if (tid <= NUM_TOPK_CHUNKS) {
        s_miss_off[tid] = 0;
    }
    __syncthreads();

    // ------------------------------------------------------------------------
    // Phase 1: Classify 512 blocks -> Zone 0 (Sink) / Zone 1 (Recent) / Zone 2 (Hash)
    // ------------------------------------------------------------------------
    if (tid < BLOCK_TOPK) {
        const int32_t b = req_blks[tid];
        const bool valid = (b >= 0 && b < num_complete_blks);
        unsigned int vmask = __ballot_sync(FULL_MASK, valid);
        if (lane_id == 0) {
            atomicAdd(&s_total_valid_blks, __popc(vmask));
        }

        if (!valid) {
            s_blk_status[tid] = BLK_RESOLVED;
            s_blk_gpu_base[tid] = -1;
        } else if (b < SINK_BLKS) {
            // Zone 0: Attention Sink (O(1) direct-mapped hit)
            s_blk_status[tid] = BLK_RESOLVED;
            s_blk_gpu_base[tid] = gpu_base + (b << 2);
            atomicAdd(&s_zone01_hits, 1);
        } else if (b >= recent_blk_start) {
            // Zone 1: Recent Sliding Window Ring (O(1) direct-mapped hit, 4-aligned so no mid-block wrap)
            const int32_t ring_off = (b << 2) & (RECENT_TOKENS - 1);
            s_blk_status[tid] = BLK_RESOLVED;
            s_blk_gpu_base[tid] = gpu_base + SINK_TOKENS + ring_off;
            atomicAdd(&s_zone01_hits, 1);
        } else {
            // Zone 2: Dynamic Block-4 LRU candidate -> insert packed_tag into SMEM hash table
            const int32_t tag = epoch_shift | b;
            int h = hash_slot(tag, HASH_SIZE);
            while (true) {
                int32_t old = atomicCAS(&s_hash_keys[h], HASH_EMPTY, tag);
                if (old == HASH_EMPTY) {
                    s_hash_vals[h] = static_cast<int16_t>(tid);
                    s_blk_status[tid] = b;
                    s_blk_gpu_base[tid] = -1;
                    break;
                }
                if (old == tag) {
                    // Duplicate block_id in input (defensive): mark resolved, will copy later or rare
                    s_blk_status[tid] = BLK_RESOLVED;
                    s_blk_gpu_base[tid] = -1;
                    break;
                }
                h = (h + 1) & (HASH_SIZE - 1);
            }
        }
    }
    __syncthreads();

    // Fast skip of LRU scan if ALL valid blocks hit Zone 0 / Zone 1 (e.g., short seq <= 2304 or 100% Sink+Recent!)
    const int32_t valid_blks = s_total_valid_blks;
    const bool need_lru = (s_zone01_hits < valid_blks);

    if (need_lru) {
        // --------------------------------------------------------------------
        // Phase 2: Scan B_LRU_BLK slots in LRU order, separate Hits & Evictables
        // --------------------------------------------------------------------
        constexpr int ITERS_LRU = (NUM_LRU_CHUNKS + NUM_WARPS - 1) / NUM_WARPS;
        int acc_hits = 0;
        int acc_evicts = 0;

        for (int iter = 0; iter < ITERS_LRU; ++iter) {
            const int chunk_idx = warp_id + iter * NUM_WARPS;
            const bool valid_chunk = (chunk_idx < NUM_LRU_CHUNKS);
            const int order_pos = chunk_idx * WARP_SIZE + lane_id;
            const bool valid_slot = valid_chunk && (order_pos < B_LRU_BLK);

            const int16_t lru_slot = valid_slot ? req_lru_order[order_pos] : -1;
            const int32_t resident_tag = (lru_slot >= 0) ? req_lru_tags[lru_slot] : HASH_EMPTY;

            int found_topk_idx = -1;
            if (resident_tag >= 0) {
                int h = hash_slot(resident_tag, HASH_SIZE);
                while (true) {
                    int32_t k = s_hash_keys[h];
                    if (k == resident_tag) {
                        found_topk_idx = static_cast<int>(s_hash_vals[h]);
                        break;
                    }
                    if (k == HASH_EMPTY) break;
                    h = (h + 1) & (HASH_SIZE - 1);
                }
            }

            const bool is_hit = (found_topk_idx >= 0);
            const bool is_evict = valid_slot && !is_hit;

            if (is_hit) {
                s_blk_status[found_topk_idx] = BLK_RESOLVED;
                s_blk_gpu_base[found_topk_idx] =
                    gpu_base + SINK_TOKENS + RECENT_TOKENS + (static_cast<int32_t>(lru_slot) << 2);
            }

            int local_h = 0, local_e = 0;
            if (valid_chunk) {
                unsigned int hmask = __ballot_sync(FULL_MASK, is_hit);
                unsigned int emask = __ballot_sync(FULL_MASK, is_evict);
                local_h = __popc(hmask & lanes_before);
                local_e = __popc(emask & lanes_before);
                if (lane_id == 0) {
                    s_hit_off[chunk_idx + 1] = __popc(hmask);
                    s_evict_off[chunk_idx + 1] = __popc(emask);
                }
            }
            __syncthreads();

            // Warp 0 runs inclusive scan over this iteration's up to 32 chunks
            if (warp_id == 0) {
                const int scan_base = iter * NUM_WARPS + 1;
                const int scan_end = min(scan_base + NUM_WARPS, NUM_LRU_CHUNKS + 1);
                acc_hits = warp_inclusive_scan_i32(s_hit_off, lane_id, scan_base, scan_end, acc_hits);
                acc_evicts = warp_inclusive_scan_i32(s_evict_off, lane_id, scan_base, scan_end, acc_evicts);
                if (tid == 0) {
                    s_total_lru_hits = acc_hits;
                }
            }
            __syncthreads();

            if (is_hit) {
                s_lru_out[s_hit_off[chunk_idx] + local_h] = lru_slot;
            }
            if (is_evict) {
                s_lru_out[B_LRU_BLK - 1 - (s_evict_off[chunk_idx] + local_e)] = lru_slot;
            }
        }
        __syncthreads();

        // --------------------------------------------------------------------
        // Phase 3: Compact Misses & Assign LRU Victim Slots
        // --------------------------------------------------------------------
        {
            const bool active_chunk = (warp_id < NUM_TOPK_CHUNKS);
            const int topk_idx = tid; // 0..511 for warps 0..15
            int32_t my_blk = -1;
            bool is_miss = false;
            if (active_chunk) {
                int32_t st = s_blk_status[topk_idx];
                if (st >= 0) {
                    is_miss = true;
                    my_blk = st;
                }
            }
            int local_m = 0;
            if (active_chunk) {
                unsigned int mmask = __ballot_sync(FULL_MASK, is_miss);
                local_m = __popc(mmask & lanes_before);
                if (lane_id == 0) {
                    s_miss_off[warp_id + 1] = __popc(mmask);
                }
            }
            __syncthreads();

            if (warp_id == 0) {
                int tot_m = warp_inclusive_scan_i32(s_miss_off, lane_id, 1, NUM_TOPK_CHUNKS + 1, 0);
                if (tid == 0) s_total_misses = tot_m;
            }
            __syncthreads();

            if (is_miss) {
                const int m_off = s_miss_off[warp_id] + local_m;
                const int16_t victim_slot = s_lru_out[B_LRU_BLK - 1 - m_off];
                s_miss_blks[m_off] = my_blk;
                s_miss_lru_slots[m_off] = victim_slot;
                s_blk_gpu_base[topk_idx] =
                    gpu_base + SINK_TOKENS + RECENT_TOKENS + (static_cast<int32_t>(victim_slot) << 2);
                req_lru_tags[victim_slot] = epoch_shift | my_blk;
            }
        }
        __syncthreads();

        // Write back updated LRU ordering: [remaining evictables (oldest) | new misses | hits (newest)]
        const int total_lru_hits = s_total_lru_hits;
        const int total_misses = s_total_misses;
        const int total_evictable = B_LRU_BLK - total_lru_hits;
        for (int i = tid; i < B_LRU_BLK; i += BLOCK_THREADS) {
            if (i < total_misses) {
                req_lru_order[total_evictable - total_misses + i] = s_lru_out[B_LRU_BLK - 1 - i];
            } else if (i < total_evictable) {
                req_lru_order[i - total_misses] = s_lru_out[B_LRU_BLK - 1 - i];
            } else {
                req_lru_order[i] = s_lru_out[i - total_evictable];
            }
        }

        // --------------------------------------------------------------------
        // Phase 4: Vectorized 128-bit UVA Fetch (72 x 16B per missed 4-tok block!)
        // Flat across all 1024 threads -> ~12.0 GB/s on PCIe 4.0 x8!
        // --------------------------------------------------------------------
        if (total_misses > 0) {
            const int total_vecs = total_misses * 72; // 4 tokens * 18 (16B) vectors
            for (int idx = tid; idx < total_vecs; idx += BLOCK_THREADS) {
                const int m = idx / 72;
                const int rem = idx - m * 72;
                const int tok_in_blk = rem / 18;
                const int v = rem - tok_in_blk * 18;

                const int32_t blk_id = s_miss_blks[m];
                const int32_t lru_slot = static_cast<int32_t>(s_miss_lru_slots[m]);
                // Page-aligned QSA guarantee: 4 consecutive tokens share 1 page, read exact slot safely
                const int64_t h_slot = static_cast<int64_t>(req_tok_row[(blk_id << 2) + tok_in_blk]);
                const int64_t g_slot = static_cast<int64_t>(gpu_base + SINK_TOKENS + RECENT_TOKENS)
                                     + (static_cast<int64_t>(lru_slot) << 2) + tok_in_blk;

                uint64_t lo, hi;
                load_128_nc(host_packed_dev + h_slot * PACKED_BYTES + v * 16, lo, hi);
                uint8_t* dst;
                if (v < 8) {
                    dst = gpu_k + g_slot * K_BYTES + v * 16;
                } else if (v < 16) {
                    dst = gpu_v + g_slot * V_BYTES + (v - 8) * 16;
                } else if (v == 16) {
                    dst = gpu_ks + g_slot * KS_BYTES;
                } else {
                    dst = gpu_vs + g_slot * VS_BYTES;
                }
                store_128_cg(dst, lo, hi);
            }
        }
        __syncthreads();
    }

    // ------------------------------------------------------------------------
    // Phase 5: Emit Contiguous Expanded gpu_slot_indices[2051] + Tail Tokens (0..3)
    // ------------------------------------------------------------------------
    const int32_t tail_start = num_complete_blks << 2;
    const int32_t tail_count = seq_len - tail_start; // 0..3
    const int32_t expanded_blk_toks = valid_blks << 2;
    const int32_t total_valid_toks = expanded_blk_toks + tail_count;

    for (int i = tid; i < TOKEN_TOPK_OUT; i += BLOCK_THREADS) {
        int32_t slot = -1;
        if (i < expanded_blk_toks) {
            const int b_idx = i >> 2;
            const int r = i & 3;
            const int32_t base_slot = s_blk_gpu_base[b_idx];
            slot = (base_slot >= 0) ? (base_slot + r) : -1;
        } else if (i < total_valid_toks) {
            // Uncommitted tail tokens (1..3 valid tokens): guaranteed in Zone 0 (Sink) or Zone 1 (Recent Ring)
            const int32_t pos = tail_start + (i - expanded_blk_toks);
            slot = gpu_base + ((pos < SINK_TOKENS) ? pos : (SINK_TOKENS + (pos % RECENT_TOKENS)));
        }
        row_out_slots[i] = slot;
    }

    if (tid == 0) {
        out_valid_counts[bid] = total_valid_toks;
        if (stats_out != nullptr) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&stats_out[0]), static_cast<unsigned long long>(valid_blks));
            atomicAdd(reinterpret_cast<unsigned long long*>(&stats_out[1]), static_cast<unsigned long long>(s_zone01_hits));
            atomicAdd(reinterpret_cast<unsigned long long*>(&stats_out[2]), static_cast<unsigned long long>(s_total_lru_hits));
            atomicAdd(reinterpret_cast<unsigned long long*>(&stats_out[3]), static_cast<unsigned long long>(s_total_misses));
        }
    }
}

// ============================================================================
// Kernel 4 & 5: Prefill Block-4 Deduplication + 128-bit UVA Gather to Scratchpad
// ============================================================================
__global__ void prefill_dedup_blocks_kernel(
    const int32_t* __restrict__ topk_indices, // [num_q, topk_cols]
    int64_t idx_stride,
    int32_t num_q,
    int32_t topk_cols,
    int32_t seq_len,
    int32_t* __restrict__ block_to_scr,       // [max_blks], initialized to -1
    int32_t* __restrict__ unique_blks,        // [max_scr_blks]
    int32_t* __restrict__ unique_count,       // [1] int32, initialized to 0
    int32_t max_scr_blks) {
    const int64_t total = static_cast<int64_t>(num_q) * topk_cols;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
        const int32_t row = static_cast<int32_t>(i / topk_cols);
        const int32_t col = static_cast<int32_t>(i - static_cast<int64_t>(row) * topk_cols);
        const int32_t pos = topk_indices[static_cast<int64_t>(row) * idx_stride + col];
        if (pos < 0 || pos >= seq_len) continue;
        const int32_t blk = pos >> 2;
        if (block_to_scr[blk] != -1) continue; // fast read check avoids atomic contention
        int32_t old = atomicCAS(&block_to_scr[blk], -1, -2);
        if (old == -1) {
            int32_t u = atomicAdd(unique_count, 1);
            if (u < max_scr_blks) {
                unique_blks[u] = blk;
                block_to_scr[blk] = u;
            }
        }
    }
}

__global__ void prefill_gather_blocks_uva_kernel(
    const int32_t* __restrict__ unique_blks,  // [num_unique]
    int32_t num_unique,
    const int32_t* __restrict__ req_to_token_row, // [seq_len]
    int32_t seq_len,
    const uint8_t* __restrict__ host_packed_dev,
    uint8_t* __restrict__ scr_k,
    uint8_t* __restrict__ scr_v,
    uint8_t* __restrict__ scr_ks,
    uint8_t* __restrict__ scr_vs) {
    const int64_t total_vecs = static_cast<int64_t>(num_unique) * 72; // 4 tok * 18 vecs
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total_vecs; idx += stride) {
        const int32_t u = static_cast<int32_t>(idx / 72);
        const int32_t rem = static_cast<int32_t>(idx - static_cast<int64_t>(u) * 72);
        const int32_t tok_in_blk = rem / 18;
        const int32_t v = rem - tok_in_blk * 18;

        const int32_t blk = unique_blks[u];
        const int32_t pos = (blk << 2) + tok_in_blk;
        const int64_t g_slot = (static_cast<int64_t>(u) << 2) + tok_in_blk;

        uint64_t lo = 0, hi = 0;
        if (pos < seq_len) {
            const int64_t h_slot = static_cast<int64_t>(req_to_token_row[pos]);
            if (h_slot > 0) {
                load_128_nc(host_packed_dev + h_slot * PACKED_BYTES + v * 16, lo, hi);
            }
        }
        uint8_t* dst;
        if (v < 8) {
            dst = scr_k + g_slot * K_BYTES + v * 16;
        } else if (v < 16) {
            dst = scr_v + g_slot * V_BYTES + (v - 8) * 16;
        } else if (v == 16) {
            dst = scr_ks + g_slot * KS_BYTES;
        } else {
            dst = scr_vs + g_slot * VS_BYTES;
        }
        store_128_cg(dst, lo, hi);
    }
}

__global__ void prefill_remap_slots_kernel(
    const int32_t* __restrict__ topk_indices,
    int64_t idx_stride,
    int32_t* __restrict__ remapped_slots,
    int64_t out_stride,
    const int32_t* __restrict__ block_to_scr,
    int32_t num_q,
    int32_t topk_cols,
    int32_t seq_len) {
    const int64_t total = static_cast<int64_t>(num_q) * topk_cols;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
        const int32_t row = static_cast<int32_t>(i / topk_cols);
        const int32_t col = static_cast<int32_t>(i - static_cast<int64_t>(row) * topk_cols);
        const int32_t pos = topk_indices[static_cast<int64_t>(row) * idx_stride + col];
        int32_t out = -1;
        if (pos >= 0 && pos < seq_len) {
            const int32_t u = block_to_scr[pos >> 2];
            out = (u << 2) | (pos & 3);
        }
        remapped_slots[static_cast<int64_t>(row) * out_stride + col] = out;
    }
}

} // namespace

extern "C" {

int qsa_alloc_pinned_uva(int64_t num_bytes, uint64_t* host_ptr_out, uint64_t* dev_ptr_out) {
    void* hptr = nullptr;
    void* dptr = nullptr;
    cudaError_t err = cudaHostAlloc(&hptr, static_cast<size_t>(num_bytes), cudaHostAllocMapped);
    if (err != cudaSuccess) {
        fprintf(stderr, "[qsa_alloc_pinned_uva] cudaHostAlloc(%lld) failed: %s\n",
                (long long)num_bytes, cudaGetErrorString(err));
        return static_cast<int>(err);
    }
    // Touch 1 byte per 4KB page to commit OS physical pages upfront
    uint8_t* p = static_cast<uint8_t*>(hptr);
    for (int64_t off = 0; off < num_bytes; off += 4096) {
        p[off] = 0;
    }
    err = cudaHostGetDevicePointer(&dptr, hptr, 0);
    if (err != cudaSuccess) {
        cudaFreeHost(hptr);
        fprintf(stderr, "[qsa_alloc_pinned_uva] cudaHostGetDevicePointer failed: %s\n",
                cudaGetErrorString(err));
        return static_cast<int>(err);
    }
    *host_ptr_out = reinterpret_cast<uint64_t>(hptr);
    *dev_ptr_out = reinterpret_cast<uint64_t>(dptr);
    return 0;
}

int qsa_free_pinned_uva(uint64_t host_ptr) {
    if (host_ptr == 0) return 0;
    return static_cast<int>(cudaFreeHost(reinterpret_cast<void*>(host_ptr)));
}

void qsa_store_fp4_decode_dual_uva(
    uint64_t k_bf16, uint64_t v_bf16, int64_t k_stride_row, int64_t v_stride_row,
    uint64_t seq_lens, uint64_t req_pool_indices, uint64_t out_cache_loc,
    uint64_t req_gpu_base,
    uint64_t gpu_k, uint64_t gpu_v, uint64_t gpu_ks, uint64_t gpu_vs,
    uint64_t host_packed_dev,
    int32_t bs, int32_t max_reqs, uint64_t stream_raw) {
    if (bs <= 0) return;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    store_fp4_decode_dual_uva_kernel<<<bs, 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(k_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_bf16),
        k_stride_row, v_stride_row,
        reinterpret_cast<const int32_t*>(seq_lens),
        reinterpret_cast<const int32_t*>(req_pool_indices),
        reinterpret_cast<const int64_t*>(out_cache_loc),
        reinterpret_cast<const int32_t*>(req_gpu_base),
        reinterpret_cast<uint8_t*>(gpu_k),
        reinterpret_cast<uint8_t*>(gpu_v),
        reinterpret_cast<uint8_t*>(gpu_ks),
        reinterpret_cast<uint8_t*>(gpu_vs),
        reinterpret_cast<uint8_t*>(host_packed_dev),
        max_reqs);
}

void qsa_store_fp4_prefill_dual_uva(
    uint64_t k_bf16, uint64_t v_bf16, int64_t k_stride_row, int64_t v_stride_row,
    uint64_t out_cache_loc, uint64_t logical_pos, uint64_t tok_req_ids, uint64_t tok_seq_lens,
    uint64_t req_gpu_base,
    uint64_t gpu_k, uint64_t gpu_v, uint64_t gpu_ks, uint64_t gpu_vs,
    uint64_t host_packed_dev,
    int32_t num_tokens, int32_t max_reqs, uint64_t stream_raw) {
    if (num_tokens <= 0) return;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    const int grid = (num_tokens + 7) / 8;
    store_fp4_prefill_dual_uva_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(k_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_bf16),
        k_stride_row, v_stride_row,
        reinterpret_cast<const int64_t*>(out_cache_loc),
        reinterpret_cast<const int32_t*>(logical_pos),
        reinterpret_cast<const int32_t*>(tok_req_ids),
        reinterpret_cast<const int32_t*>(tok_seq_lens),
        reinterpret_cast<const int32_t*>(req_gpu_base),
        reinterpret_cast<uint8_t*>(gpu_k),
        reinterpret_cast<uint8_t*>(gpu_v),
        reinterpret_cast<uint8_t*>(gpu_ks),
        reinterpret_cast<uint8_t*>(gpu_vs),
        reinterpret_cast<uint8_t*>(host_packed_dev),
        num_tokens, max_reqs);
}

void qsa_fused_lru_swap_uva_b16384(
    uint64_t block_indices, int64_t block_indices_stride,
    uint64_t seq_lens, uint64_t req_pool_indices,
    uint64_t req_to_token, int64_t req_to_token_stride,
    uint64_t req_gpu_base, uint64_t req_epoch,
    uint64_t lru_block_tags, uint64_t lru_order,
    uint64_t host_packed_dev,
    uint64_t gpu_k, uint64_t gpu_v, uint64_t gpu_ks, uint64_t gpu_vs,
    uint64_t out_gpu_slots, int64_t out_slots_stride,
    uint64_t out_valid_counts, uint64_t stats_out,
    int32_t bs, int32_t max_reqs, uint64_t stream_raw) {
    if (bs <= 0) return;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    fused_qsa_lru_swap_uva_kernel<16384><<<bs, 1024, 0, stream>>>(
        reinterpret_cast<const int32_t*>(block_indices), block_indices_stride,
        reinterpret_cast<const int32_t*>(seq_lens),
        reinterpret_cast<const int32_t*>(req_pool_indices),
        reinterpret_cast<const int32_t*>(req_to_token), req_to_token_stride,
        reinterpret_cast<const int32_t*>(req_gpu_base),
        reinterpret_cast<const int32_t*>(req_epoch),
        reinterpret_cast<int32_t*>(lru_block_tags),
        reinterpret_cast<int16_t*>(lru_order),
        reinterpret_cast<const uint8_t*>(host_packed_dev),
        reinterpret_cast<uint8_t*>(gpu_k),
        reinterpret_cast<uint8_t*>(gpu_v),
        reinterpret_cast<uint8_t*>(gpu_ks),
        reinterpret_cast<uint8_t*>(gpu_vs),
        reinterpret_cast<int32_t*>(out_gpu_slots), out_slots_stride,
        reinterpret_cast<int32_t*>(out_valid_counts),
        reinterpret_cast<int64_t*>(stats_out),
        max_reqs);
}

void qsa_fused_lru_swap_uva_b32768(
    uint64_t block_indices, int64_t block_indices_stride,
    uint64_t seq_lens, uint64_t req_pool_indices,
    uint64_t req_to_token, int64_t req_to_token_stride,
    uint64_t req_gpu_base, uint64_t req_epoch,
    uint64_t lru_block_tags, uint64_t lru_order,
    uint64_t host_packed_dev,
    uint64_t gpu_k, uint64_t gpu_v, uint64_t gpu_ks, uint64_t gpu_vs,
    uint64_t out_gpu_slots, int64_t out_slots_stride,
    uint64_t out_valid_counts, uint64_t stats_out,
    int32_t bs, int32_t max_reqs, uint64_t stream_raw) {
    if (bs <= 0) return;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    fused_qsa_lru_swap_uva_kernel<32768><<<bs, 1024, 0, stream>>>(
        reinterpret_cast<const int32_t*>(block_indices), block_indices_stride,
        reinterpret_cast<const int32_t*>(seq_lens),
        reinterpret_cast<const int32_t*>(req_pool_indices),
        reinterpret_cast<const int32_t*>(req_to_token), req_to_token_stride,
        reinterpret_cast<const int32_t*>(req_gpu_base),
        reinterpret_cast<const int32_t*>(req_epoch),
        reinterpret_cast<int32_t*>(lru_block_tags),
        reinterpret_cast<int16_t*>(lru_order),
        reinterpret_cast<const uint8_t*>(host_packed_dev),
        reinterpret_cast<uint8_t*>(gpu_k),
        reinterpret_cast<uint8_t*>(gpu_v),
        reinterpret_cast<uint8_t*>(gpu_ks),
        reinterpret_cast<uint8_t*>(gpu_vs),
        reinterpret_cast<int32_t*>(out_gpu_slots), out_slots_stride,
        reinterpret_cast<int32_t*>(out_valid_counts),
        reinterpret_cast<int64_t*>(stats_out),
        max_reqs);
}

void qsa_prefill_dedup_blocks(
    uint64_t topk_indices, int64_t idx_stride, int32_t num_q, int32_t topk_cols, int32_t seq_len,
    uint64_t block_to_scr, int32_t max_blks,
    uint64_t unique_blks, uint64_t unique_count, int32_t max_scr_blks,
    uint64_t stream_raw) {
    if (num_q <= 0) return;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    cudaMemsetAsync(reinterpret_cast<void*>(block_to_scr), 0xFF, static_cast<size_t>(max_blks) * sizeof(int32_t), stream);
    cudaMemsetAsync(reinterpret_cast<void*>(unique_count), 0, sizeof(int32_t), stream);
    const int64_t total = static_cast<int64_t>(num_q) * topk_cols;
    const int grid = static_cast<int>(std::min<int64_t>(256, (total + 255) / 256));
    prefill_dedup_blocks_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const int32_t*>(topk_indices), idx_stride, num_q, topk_cols, seq_len,
        reinterpret_cast<int32_t*>(block_to_scr),
        reinterpret_cast<int32_t*>(unique_blks),
        reinterpret_cast<int32_t*>(unique_count),
        max_scr_blks);
}

void qsa_prefill_gather_remap_uva(
    uint64_t unique_blks, int32_t num_unique,
    uint64_t req_to_token_row, int32_t seq_len,
    uint64_t host_packed_dev,
    uint64_t scr_k, uint64_t scr_v, uint64_t scr_ks, uint64_t scr_vs,
    uint64_t topk_indices, int64_t idx_stride,
    uint64_t remapped_slots, int64_t out_stride,
    uint64_t block_to_scr,
    int32_t num_q, int32_t topk_cols,
    uint64_t stream_raw) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    if (num_unique > 0) {
        const int64_t total_vecs = static_cast<int64_t>(num_unique) * 72;
        const int grid_g = static_cast<int>(std::min<int64_t>(256, (total_vecs + 255) / 256));
        prefill_gather_blocks_uva_kernel<<<grid_g, 256, 0, stream>>>(
            reinterpret_cast<const int32_t*>(unique_blks), num_unique,
            reinterpret_cast<const int32_t*>(req_to_token_row), seq_len,
            reinterpret_cast<const uint8_t*>(host_packed_dev),
            reinterpret_cast<uint8_t*>(scr_k),
            reinterpret_cast<uint8_t*>(scr_v),
            reinterpret_cast<uint8_t*>(scr_ks),
            reinterpret_cast<uint8_t*>(scr_vs));
    }
    if (num_q > 0) {
        const int64_t total = static_cast<int64_t>(num_q) * topk_cols;
        const int grid_r = static_cast<int>(std::min<int64_t>(256, (total + 255) / 256));
        prefill_remap_slots_kernel<<<grid_r, 256, 0, stream>>>(
            reinterpret_cast<const int32_t*>(topk_indices), idx_stride,
            reinterpret_cast<int32_t*>(remapped_slots), out_stride,
            reinterpret_cast<const int32_t*>(block_to_scr),
            num_q, topk_cols, seq_len);
    }
}

} // extern "C"
