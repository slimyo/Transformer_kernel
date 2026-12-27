// Phase A Microbenchmark: PCIe Pinned H2D/D2H Bandwidth & UVA Zero-Copy 128-bit Random Token Read
// Target: Qwen4-35B-A3B-NVFP4 1M Context (1,048,576 tokens, 288 B/token/layer, 10 QSA layers = 2.8125 GiB/GPU)
// Compares:
//   1. Bulk cudaMemcpyAsync H2D / D2H bandwidth with cudaHostAllocMapped pinned memory (up to 2.8125 GiB)
//   2. UVA zero-copy 128-bit (ld.global.nc.v2.b64) random read of 288 B x 2048 tokens across 1M host tokens
//      at hit rates 0% (2048 misses), 50% (1024), 85% (307), 95% (102):
//      - Packed 288 B AoS host -> 4 split GPU buffers (K 128B, V 128B, KS 16B, VS 16B)
//      - Split 4-array SoA host -> 4 split GPU buffers
//      - Single-CTA (1 block, 256/512/1024 threads) vs Multi-CTA (16/32 blocks x 256 threads)
//      - 10-layer sequential sweep (simulating all 10 QSA layers in 1 decode step)
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>
#include <random>

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

static constexpr int64_t ONE_M = 1048576LL;
static constexpr int NUM_LAYERS = 10;
static constexpr int TOPK = 2048;
static constexpr int K_BYTES = 128;
static constexpr int V_BYTES = 128;
static constexpr int KS_BYTES = 16;
static constexpr int VS_BYTES = 16;
static constexpr int PACKED_BYTES = 288; // 18 x 16B
static constexpr int HOT_SLOTS = 16384;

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

// One warp (32 lanes) copies one 288B packed token (18 x 16B) from UVA host to 4 split GPU buffers.
// Lanes 0..7   -> K (128B)
// Lanes 8..15  -> V (128B)
// Lane 16      -> KS (16B)
// Lane 17      -> VS (16B)
// Single pass! All 18 128-bit PCIe loads issue in parallel in ONE warp instruction!
__device__ __forceinline__ void copy_packed_288_to_split_warp(
    int lane,
    const uint8_t* __restrict__ host_packed_base,
    int64_t host_tok,
    uint8_t* __restrict__ gpu_k,
    uint8_t* __restrict__ gpu_v,
    uint8_t* __restrict__ gpu_ks,
    uint8_t* __restrict__ gpu_vs,
    int32_t gpu_slot) {
    if (lane < 18) {
        const uint8_t* src = host_packed_base + host_tok * PACKED_BYTES + lane * 16;
        uint64_t lo, hi;
        load_128_nc(src, lo, hi);
        uint8_t* dst;
        if (lane < 8) {
            dst = gpu_k + static_cast<int64_t>(gpu_slot) * K_BYTES + lane * 16;
        } else if (lane < 16) {
            dst = gpu_v + static_cast<int64_t>(gpu_slot) * V_BYTES + (lane - 8) * 16;
        } else if (lane == 16) {
            dst = gpu_ks + static_cast<int64_t>(gpu_slot) * KS_BYTES;
        } else {
            dst = gpu_vs + static_cast<int64_t>(gpu_slot) * VS_BYTES;
        }
        store_128_cg(dst, lo, hi);
    }
}

// Same as above, but packs 18 lanes per token tightly across ALL threads in block (0 wasted lanes!).
// Each group of 18 threads handles 1 token; or 16-byte chunks = num_misses * 18 flat across all threads!
__global__ void uva_packed_flat_kernel(
    const uint8_t* __restrict__ host_packed,
    uint8_t* __restrict__ gpu_k,
    uint8_t* __restrict__ gpu_v,
    uint8_t* __restrict__ gpu_ks,
    uint8_t* __restrict__ gpu_vs,
    const int32_t* __restrict__ miss_host_idx,
    const int32_t* __restrict__ miss_gpu_slot,
    int num_misses) {
    const int total_vecs = num_misses * 18;
    const int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_vecs; idx += stride) {
        const int m = idx / 18;
        const int v = idx - m * 18;
        const int64_t h_tok = miss_host_idx[m];
        const int64_t g_slot = miss_gpu_slot[m];
        uint64_t lo, hi;
        load_128_nc(host_packed + h_tok * PACKED_BYTES + v * 16, lo, hi);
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

__global__ void uva_packed_warp_kernel(
    const uint8_t* __restrict__ host_packed,
    uint8_t* __restrict__ gpu_k,
    uint8_t* __restrict__ gpu_v,
    uint8_t* __restrict__ gpu_ks,
    uint8_t* __restrict__ gpu_vs,
    const int32_t* __restrict__ miss_host_idx,
    const int32_t* __restrict__ miss_gpu_slot,
    int num_misses) {
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_warps = (gridDim.x * blockDim.x) >> 5;
    for (int m = warp_global; m < num_misses; m += total_warps) {
        copy_packed_288_to_split_warp(
            lane, host_packed, miss_host_idx[m],
            gpu_k, gpu_v, gpu_ks, gpu_vs, miss_gpu_slot[m]);
    }
}

// Split 4-array host layout (SoA) -> 4 split GPU buffers (baseline comparison)
__global__ void uva_split_flat_kernel(
    const uint8_t* __restrict__ host_k,
    const uint8_t* __restrict__ host_v,
    const uint8_t* __restrict__ host_ks,
    const uint8_t* __restrict__ host_vs,
    uint8_t* __restrict__ gpu_k,
    uint8_t* __restrict__ gpu_v,
    uint8_t* __restrict__ gpu_ks,
    uint8_t* __restrict__ gpu_vs,
    const int32_t* __restrict__ miss_host_idx,
    const int32_t* __restrict__ miss_gpu_slot,
    int num_misses) {
    const int total_vecs = num_misses * 18;
    const int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_vecs; idx += stride) {
        const int m = idx / 18;
        const int v = idx - m * 18;
        const int64_t h_tok = miss_host_idx[m];
        const int64_t g_slot = miss_gpu_slot[m];
        uint64_t lo, hi;
        const uint8_t* src;
        uint8_t* dst;
        if (v < 8) {
            src = host_k + h_tok * K_BYTES + v * 16;
            dst = gpu_k + g_slot * K_BYTES + v * 16;
        } else if (v < 16) {
            src = host_v + h_tok * V_BYTES + (v - 8) * 16;
            dst = gpu_v + g_slot * V_BYTES + (v - 8) * 16;
        } else if (v == 16) {
            src = host_ks + h_tok * KS_BYTES;
            dst = gpu_ks + g_slot * KS_BYTES;
        } else {
            src = host_vs + h_tok * VS_BYTES;
            dst = gpu_vs + g_slot * VS_BYTES;
        }
        load_128_nc(src, lo, hi);
        store_128_cg(dst, lo, hi);
    }
}

struct Stats {
    double median_us;
    double p10_us;
    double p90_us;
    double mean_us;
    double cv;
};

static Stats compute_stats(std::vector<float>& vals_ms) {
    std::sort(vals_ms.begin(), vals_ms.end());
    int n = (int)vals_ms.size();
    double sum = 0.0;
    for (float v : vals_ms) sum += v * 1000.0;
    double mean = sum / n;
    double var = 0.0;
    for (float v : vals_ms) {
        double d = v * 1000.0 - mean;
        var += d * d;
    }
    double sd = std::sqrt(var / n);
    Stats s;
    s.median_us = vals_ms[n / 2] * 1000.0;
    s.p10_us = vals_ms[(int)(n * 0.1)] * 1000.0;
    s.p90_us = vals_ms[(int)(n * 0.9)] * 1000.0;
    s.mean_us = mean;
    s.cv = (mean > 0.0) ? (sd / mean) : 0.0;
    return s;
}

template <typename Fn>
static Stats bench_fn(Fn fn, int warmup, int iters, cudaStream_t stream) {
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    for (int i = 0; i < warmup; ++i) fn();
    CHECK_CUDA(cudaStreamSynchronize(stream));
    std::vector<float> times(iters);
    for (int i = 0; i < iters; ++i) {
        CHECK_CUDA(cudaEventRecord(start, stream));
        fn();
        CHECK_CUDA(cudaEventRecord(stop, stream));
        CHECK_CUDA(cudaEventSynchronize(stop));
        CHECK_CUDA(cudaEventElapsedTime(&times[i], start, stop));
    }
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    return compute_stats(times);
}

int main() {
    CHECK_CUDA(cudaSetDevice(0));
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));

    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));

    // 1. Test full 2.8125 GiB Pinned Host allocation (10 layers x 1M tokens x 288 B)
    const size_t full_1m_bytes = static_cast<size_t>(NUM_LAYERS) * ONE_M * PACKED_BYTES; // 3,019,898,880 B = 2.8125 GiB
    uint8_t* host_packed_all = nullptr;
    CHECK_CUDA(cudaHostAlloc(&host_packed_all, full_1m_bytes, cudaHostAllocMapped));
    // Touch pages (1 byte per 4KB page) so OS maps physical RAM
    for (size_t off = 0; off < full_1m_bytes; off += 4096) {
        host_packed_all[off] = static_cast<uint8_t>((off >> 12) & 0xFF);
    }
    // Also populate deterministic pattern in layer 0 for verification
    for (int64_t t = 0; t < ONE_M; ++t) {
        host_packed_all[t * PACKED_BYTES + 0] = static_cast<uint8_t>(t & 0xFF);
        host_packed_all[t * PACKED_BYTES + 128] = static_cast<uint8_t>((t >> 8) & 0xFF);
        host_packed_all[t * PACKED_BYTES + 256] = static_cast<uint8_t>((t >> 16) & 0xFF);
        host_packed_all[t * PACKED_BYTES + 272] = static_cast<uint8_t>((t ^ 0xA5) & 0xFF);
    }

    uint8_t* host_packed_devptr = nullptr;
    CHECK_CUDA(cudaHostGetDevicePointer(&host_packed_devptr, host_packed_all, 0));

    // Split 4-array host layout for 1 layer (288 MiB)
    const size_t layer_k_bytes = ONE_M * K_BYTES;
    const size_t layer_s_bytes = ONE_M * KS_BYTES;
    uint8_t *h_k = nullptr, *h_v = nullptr, *h_ks = nullptr, *h_vs = nullptr;
    CHECK_CUDA(cudaHostAlloc(&h_k, layer_k_bytes, cudaHostAllocMapped));
    CHECK_CUDA(cudaHostAlloc(&h_v, layer_k_bytes, cudaHostAllocMapped));
    CHECK_CUDA(cudaHostAlloc(&h_ks, layer_s_bytes, cudaHostAllocMapped));
    CHECK_CUDA(cudaHostAlloc(&h_vs, layer_s_bytes, cudaHostAllocMapped));
    for (size_t off = 0; off < layer_k_bytes; off += 4096) { h_k[off] = 1; h_v[off] = 2; }
    for (size_t off = 0; off < layer_s_bytes; off += 4096) { h_ks[off] = 3; h_vs[off] = 4; }
    uint8_t *h_k_dev, *h_v_dev, *h_ks_dev, *h_vs_dev;
    CHECK_CUDA(cudaHostGetDevicePointer(&h_k_dev, h_k, 0));
    CHECK_CUDA(cudaHostGetDevicePointer(&h_v_dev, h_v, 0));
    CHECK_CUDA(cudaHostGetDevicePointer(&h_ks_dev, h_ks, 0));
    CHECK_CUDA(cudaHostGetDevicePointer(&h_vs_dev, h_vs, 0));

    // Bulk PCIe H2D / D2H bandwidth benchmark (64 MiB and 256 MiB)
    const size_t bw_sizes[2] = {64ULL << 20, 256ULL << 20};
    double h2d_gbps[2], d2h_gbps[2];
    void* d_bulk = nullptr;
    CHECK_CUDA(cudaMalloc(&d_bulk, bw_sizes[1]));
    for (int s = 0; s < 2; ++s) {
        size_t sz = bw_sizes[s];
        auto st_h2d = bench_fn([&]() {
            CHECK_CUDA(cudaMemcpyAsync(d_bulk, host_packed_all, sz, cudaMemcpyHostToDevice, stream));
        }, 5, 20, stream);
        auto st_d2h = bench_fn([&]() {
            CHECK_CUDA(cudaMemcpyAsync(host_packed_all, d_bulk, sz, cudaMemcpyDeviceToHost, stream));
        }, 5, 20, stream);
        h2d_gbps[s] = (double)sz / (st_h2d.median_us * 1e-6) / 1e9;
        d2h_gbps[s] = (double)sz / (st_d2h.median_us * 1e-6) / 1e9;
    }
    // Re-populate layer 0 verification bytes after D2H overwrite
    for (int64_t t = 0; t < ONE_M; ++t) {
        host_packed_all[t * PACKED_BYTES + 0] = static_cast<uint8_t>(t & 0xFF);
        host_packed_all[t * PACKED_BYTES + 128] = static_cast<uint8_t>((t >> 8) & 0xFF);
        host_packed_all[t * PACKED_BYTES + 256] = static_cast<uint8_t>((t >> 16) & 0xFF);
        host_packed_all[t * PACKED_BYTES + 272] = static_cast<uint8_t>((t ^ 0xA5) & 0xFF);
    }
    CHECK_CUDA(cudaFree(d_bulk));

    // Allocate GPU hot buffers (10 layers x 16,384 slots)
    uint8_t *d_k, *d_v, *d_ks, *d_vs;
    CHECK_CUDA(cudaMalloc(&d_k, (size_t)NUM_LAYERS * HOT_SLOTS * K_BYTES));
    CHECK_CUDA(cudaMalloc(&d_v, (size_t)NUM_LAYERS * HOT_SLOTS * V_BYTES));
    CHECK_CUDA(cudaMalloc(&d_ks, (size_t)NUM_LAYERS * HOT_SLOTS * KS_BYTES));
    CHECK_CUDA(cudaMalloc(&d_vs, (size_t)NUM_LAYERS * HOT_SLOTS * VS_BYTES));

    // Prepare 16 rotating random index sets (4-token QSA blocks + pure random tokens) so CPU cache doesn't artificially warm
    constexpr int NUM_SETS = 16;
    std::mt19937 rng(42);
    // QSA selects 512 blocks of 4 consecutive tokens (compress_ratio=4)! Test BOTH block-4 (realistic QSA!) and pure-random tokens!
    int32_t *d_idx_block4[NUM_SETS], *d_idx_rand1[NUM_SETS], *d_slots;
    std::vector<int32_t> h_slots(TOPK);
    for (int i = 0; i < TOPK; ++i) h_slots[i] = i;
    CHECK_CUDA(cudaMalloc(&d_slots, TOPK * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_slots, h_slots.data(), TOPK * sizeof(int32_t), cudaMemcpyHostToDevice));

    std::uniform_int_distribution<int32_t> dist_blk(0, (int32_t)(ONE_M / 4 - 1));
    std::uniform_int_distribution<int32_t> dist_tok(0, (int32_t)(ONE_M - 1));
    std::vector<int32_t> h_idx0_blk4(TOPK);
    for (int s = 0; s < NUM_SETS; ++s) {
        std::vector<int32_t> v_blk(TOPK), v_rnd(TOPK);
        for (int b = 0; b < TOPK / 4; ++b) {
            int32_t blk = dist_blk(rng);
            for (int r = 0; r < 4; ++r) v_blk[b * 4 + r] = blk * 4 + r;
        }
        for (int i = 0; i < TOPK; ++i) v_rnd[i] = dist_tok(rng);
        if (s == 0) h_idx0_blk4 = v_blk;
        CHECK_CUDA(cudaMalloc(&d_idx_block4[s], TOPK * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_idx_rand1[s], TOPK * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(d_idx_block4[s], v_blk.data(), TOPK * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_idx_rand1[s], v_rnd.data(), TOPK * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    // Correctness check on packed_flat_kernel
    uva_packed_flat_kernel<<<16, 256, 0, stream>>>(
        host_packed_devptr, d_k, d_v, d_ks, d_vs, d_idx_block4[0], d_slots, TOPK);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    std::vector<uint8_t> ck(TOPK * K_BYTES), cv(TOPK * V_BYTES), cks(TOPK * KS_BYTES), cvs(TOPK * VS_BYTES);
    CHECK_CUDA(cudaMemcpy(ck.data(), d_k, ck.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(cv.data(), d_v, cv.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(cks.data(), d_ks, cks.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(cvs.data(), d_vs, cvs.size(), cudaMemcpyDeviceToHost));
    bool ok = true;
    for (int i = 0; i < TOPK; ++i) {
        int32_t t = h_idx0_blk4[i];
        if (ck[i * K_BYTES] != (uint8_t)(t & 0xFF) ||
            cv[i * V_BYTES] != (uint8_t)((t >> 8) & 0xFF) ||
            cks[i * KS_BYTES] != (uint8_t)((t >> 16) & 0xFF) ||
            cvs[i * VS_BYTES] != (uint8_t)((t ^ 0xA5) & 0xFF)) {
            ok = false;
            break;
        }
    }

    // Print JSON output
    printf("{\n");
    printf("  \"device\": \"%s\",\n", prop.name);
    printf("  \"sm_count\": %d,\n", prop.multiProcessorCount);
    printf("  \"l2_cache_bytes\": %d,\n", prop.l2CacheSize);
    printf("  \"uva_can_map_host_memory\": %d,\n", prop.canMapHostMemory);
    printf("  \"unified_addressing\": %d,\n", prop.unifiedAddressing);
    printf("  \"full_1m_pinned_bytes\": %zu,\n", full_1m_bytes);
    printf("  \"correctness_pass\": %s,\n", ok ? "true" : "false");
    printf("  \"bulk_pcie\": {\n");
    printf("    \"h2d_64m_gbps\": %.3f, \"d2h_64m_gbps\": %.3f,\n", h2d_gbps[0], d2h_gbps[0]);
    printf("    \"h2d_256m_gbps\": %.3f, \"d2h_256m_gbps\": %.3f\n", h2d_gbps[1], d2h_gbps[1]);
    printf("  },\n");

    const int hit_rates[4] = {0, 50, 85, 95};
    const int misses[4] = {2048, 1024, 308, 104}; // rounded to multiple of 4 (QSA compress_ratio=4)

    printf("  \"uva_benchmarks\": [\n");
    int entry_idx = 0;
    auto emit = [&](const char* name, int hit_pct, int num_miss, const char* pattern, int grid, int blk, int layers, Stats st) {
        double bytes = (double)num_miss * PACKED_BYTES * layers;
        double eff_gbps = bytes / (st.median_us * 1e-6) / 1e9;
        printf("    %s{\"name\": \"%s\", \"hit_pct\": %d, \"misses\": %d, \"pattern\": \"%s\", \"grid\": %d, \"block\": %d, \"layers\": %d, \"median_us\": %.2f, \"p10_us\": %.2f, \"p90_us\": %.2f, \"cv\": %.4f, \"eff_gbps\": %.3f}\n",
               entry_idx++ ? "," : "", name, hit_pct, num_miss, pattern, grid, blk, layers,
               st.median_us, st.p10_us, st.p90_us, st.cv, eff_gbps);
    };

    int rot = 0;
    for (int hi = 0; hi < 4; ++hi) {
        int m = misses[hi];
        int hp = hit_rates[hi];

        // 1) Packed 288B, QSA block-4 pattern, 1 CTA x 512 threads (single-kernel fused LRU+UVA style)
        auto st1 = bench_fn([&]() {
            int s = (rot++) % NUM_SETS;
            uva_packed_flat_kernel<<<1, 512, 0, stream>>>(
                host_packed_devptr, d_k, d_v, d_ks, d_vs, d_idx_block4[s], d_slots, m);
        }, 10, 60, stream);
        emit("packed_288_1cta_512t", hp, m, "qsa_block4", 1, 512, 1, st1);

        // 2) Packed 288B, QSA block-4 pattern, 1 CTA x 1024 threads (single-kernel fused max threads)
        auto st1b = bench_fn([&]() {
            int s = (rot++) % NUM_SETS;
            uva_packed_flat_kernel<<<1, 1024, 0, stream>>>(
                host_packed_devptr, d_k, d_v, d_ks, d_vs, d_idx_block4[s], d_slots, m);
        }, 10, 60, stream);
        emit("packed_288_1cta_1024t", hp, m, "qsa_block4", 1, 1024, 1, st1b);

        // 3) Packed 288B, QSA block-4 pattern, 16 CTAs x 256 threads (multi-CTA copy)
        auto st2 = bench_fn([&]() {
            int s = (rot++) % NUM_SETS;
            uva_packed_flat_kernel<<<16, 256, 0, stream>>>(
                host_packed_devptr, d_k, d_v, d_ks, d_vs, d_idx_block4[s], d_slots, m);
        }, 10, 60, stream);
        emit("packed_288_16cta_256t", hp, m, "qsa_block4", 16, 256, 1, st2);

        // 4) Packed 288B, Pure random-1 token pattern, 1 CTA x 1024 threads vs 16 CTAs x 256 threads
        auto st3 = bench_fn([&]() {
            int s = (rot++) % NUM_SETS;
            uva_packed_flat_kernel<<<1, 1024, 0, stream>>>(
                host_packed_devptr, d_k, d_v, d_ks, d_vs, d_idx_rand1[s], d_slots, m);
        }, 10, 60, stream);
        emit("packed_288_1cta_1024t", hp, m, "rand1", 1, 1024, 1, st3);

        auto st3b = bench_fn([&]() {
            int s = (rot++) % NUM_SETS;
            uva_packed_flat_kernel<<<16, 256, 0, stream>>>(
                host_packed_devptr, d_k, d_v, d_ks, d_vs, d_idx_rand1[s], d_slots, m);
        }, 10, 60, stream);
        emit("packed_288_16cta_256t", hp, m, "rand1", 16, 256, 1, st3b);

        // 5) Split 4-array host layout, QSA block-4 pattern, 16 CTAs x 256 threads (compare vs packed)
        auto st4 = bench_fn([&]() {
            int s = (rot++) % NUM_SETS;
            uva_split_flat_kernel<<<16, 256, 0, stream>>>(
                h_k_dev, h_v_dev, h_ks_dev, h_vs_dev,
                d_k, d_v, d_ks, d_vs, d_idx_block4[s], d_slots, m);
        }, 10, 60, stream);
        emit("split_4arr_16cta_256t", hp, m, "qsa_block4", 16, 256, 1, st4);

        // 6) 10-layer sequential sweep across full 2.8125 GiB host buffer (1 CTA x 1024t and 16 CTAs x 256t)
        auto st5 = bench_fn([&]() {
            int base_s = (rot++) % NUM_SETS;
            for (int l = 0; l < NUM_LAYERS; ++l) {
                int s = (base_s + l) % NUM_SETS;
                uva_packed_flat_kernel<<<1, 1024, 0, stream>>>(
                    host_packed_devptr + (size_t)l * ONE_M * PACKED_BYTES,
                    d_k + (size_t)l * HOT_SLOTS * K_BYTES,
                    d_v + (size_t)l * HOT_SLOTS * V_BYTES,
                    d_ks + (size_t)l * HOT_SLOTS * KS_BYTES,
                    d_vs + (size_t)l * HOT_SLOTS * VS_BYTES,
                    d_idx_block4[s], d_slots, m);
            }
        }, 5, 30, stream);
        emit("packed_288_1cta_1024t_10L", hp, m, "qsa_block4", 1, 1024, 10, st5);

        auto st6 = bench_fn([&]() {
            int base_s = (rot++) % NUM_SETS;
            for (int l = 0; l < NUM_LAYERS; ++l) {
                int s = (base_s + l) % NUM_SETS;
                uva_packed_flat_kernel<<<16, 256, 0, stream>>>(
                    host_packed_devptr + (size_t)l * ONE_M * PACKED_BYTES,
                    d_k + (size_t)l * HOT_SLOTS * K_BYTES,
                    d_v + (size_t)l * HOT_SLOTS * V_BYTES,
                    d_ks + (size_t)l * HOT_SLOTS * KS_BYTES,
                    d_vs + (size_t)l * HOT_SLOTS * VS_BYTES,
                    d_idx_block4[s], d_slots, m);
            }
        }, 5, 30, stream);
        emit("packed_288_16cta_256t_10L", hp, m, "qsa_block4", 16, 256, 10, st6);
    }
    printf("  ]\n}\n");

    for (int s = 0; s < NUM_SETS; ++s) {
        CHECK_CUDA(cudaFree(d_idx_block4[s]));
        CHECK_CUDA(cudaFree(d_idx_rand1[s]));
    }
    CHECK_CUDA(cudaFree(d_slots));
    CHECK_CUDA(cudaFree(d_k));
    CHECK_CUDA(cudaFree(d_v));
    CHECK_CUDA(cudaFree(d_ks));
    CHECK_CUDA(cudaFree(d_vs));
    CHECK_CUDA(cudaFreeHost(h_k));
    CHECK_CUDA(cudaFreeHost(h_v));
    CHECK_CUDA(cudaFreeHost(h_ks));
    CHECK_CUDA(cudaFreeHost(h_vs));
    CHECK_CUDA(cudaFreeHost(host_packed_all));
    CHECK_CUDA(cudaStreamDestroy(stream));
    return ok ? 0 : 1;
}
