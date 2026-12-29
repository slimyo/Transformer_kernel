#pragma once
// [M2 5070 Ti] 分组 K/V 和三次融合反向，替换运行期 Config。 B1 4K 因果 BF16 D64，v0 → v1。
// [M2 5070 Ti] 前向 103.216 → 77.456 μs，融合前反向 387.440 → 273.952 μs，耗时降幅 +29.29%。
// [M2 5070 Ti] dKV 寄存器 249 → 228，dQ long scoreboard 7.70% → 1.7%，本版 local 读写均 0。否决只把 dQ 缓冲扩到三组，等待未过门槛。 详见 ../../EVOLUTION.md。
// dQ 的传输策略。SM90+ 用 TMA 搬 BF16 [B,N,64] 的完整 64×64 tile。
// E16 的指令采样将长等待定位到 cp.async 组的 DEPBAR。这里让一个生产者发起事务，
// 保持同一套 CuTe 读布局与 MMA 计算。旧卡继续每线程 16 B。对照见 ../../EVOLUTION.md。
#include "api.cuh"
#include <cuda/ptx>
#include <cutlass/cuda_host_adapter.hpp>
#include <type_traits>

namespace fa_v1 {
struct Maps { CUtensorMap q, go, k, v; };
struct NoMaps {};
template<bool KV> using Transfer=std::conditional_t<KV,NoMaps,Maps>;

// ================= 描述符随参数进入 grid constant，不缓存 Tensor 的裸地址 =================
inline cudaError_t encode(Inputs a,Grad g,Maps& maps) {
    int device,major;
    if (auto rc=cudaGetDevice(&device)) return rc;
    if (auto rc=cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device)) return rc;
    if (major<9) return cudaSuccess;
    auto make=[&](CUtensorMap& desc,BF const* ptr,int n) {
        // TMA 维度从连续轴向外列出。stride 单位为字节，batch 独立，尾块不会读到下一批。
        cuuint64_t shape[]={64,cuuint64_t(n),cuuint64_t(a.b)};
        cuuint64_t stride[]={128,128*cuuint64_t(n)};
        cuuint32_t tile[]={64,64,1}, step[]={1,1,1};
        // 128 B swizzle 对应 CuTe Swizzle<3,3,3>，元素 bit[3:6) ^= bit[6:9)。
        return cutlass::call_cuTensorMapEncodeTiled(&desc,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
            3u,const_cast<BF*>(ptr),shape,stride,tile,step,CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    };
    if (make(maps.q,a.q,a.nq)!=CUDA_SUCCESS || make(maps.go,g.go,a.nq)!=CUDA_SUCCESS ||
        make(maps.k,a.k,a.nk)!=CUDA_SUCCESS || make(maps.v,a.v,a.nk)!=CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    return cudaSuccess;
}

#if __CUDA_ARCH__ >= 900
constexpr bool HasTma=true;
#else
constexpr bool HasTma=false;
#endif

// ================= 一个到达者、两次事务，完成计数以字节为单位 =================
struct Bulk {
    uint64_t* ready;
    BF* sm;
    __device__ __forceinline__ void initialize() const {
#if __CUDA_ARCH__ >= 900
        if (threadIdx.x==0) {
            cuda::ptx::mbarrier_init(ready,1u);
            cuda::ptx::mbarrier_init(ready+1,1u);
            cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
        }
        __syncthreads();                        // 发布两个空屏障，禁止消费者先于初始化检查相位
#endif
    }
    __device__ __forceinline__ void issue(CUtensorMap const& x, CUtensorMap const& y,
                                           int tile, int slot) const {
#if __CUDA_ARCH__ >= 900
        if (threadIdx.x!=0) return;
        int32_t origin[]={0,tile*64,int(blockIdx.y)};
        auto* dst=sm+slot*8192;
        // (1) 每个 tile 8192 B。只有两次 TMA 均完成后相位才翻转，越界行由硬件补零。
        cuda::ptx::mbarrier_arrive_expect_tx(cuda::ptx::sem_release,cuda::ptx::scope_cta,
                                              cuda::ptx::space_shared,ready+slot,16384u);
        cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_shared,cuda::ptx::space_global,
                                        dst,&x,origin,ready+slot);
        cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_shared,cuda::ptx::space_global,
                                        dst+4096,&y,origin,ready+slot);
#endif
    }
    __device__ __forceinline__ void wait(int ordinal) const {
#if __CUDA_ARCH__ >= 900
        // (2) Q/dO 是第 0 组，扫描的 K/V 从第 1 组起。低位选槽，次低位给本次等待的旧相位。
        // E18 中多数 long scoreboard 样本落在相位检查后的分支。仅由发起事务的 lane
        // 获取完成信号。调用者紧跟 CTA 屏障，将可见性传给其余消费者，避免四个 warp 重复查询。
        if (threadIdx.x!=0) return;
        uint32_t phase=(ordinal>>1)&1;
        while (!cuda::ptx::mbarrier_try_wait_parity(ready+(ordinal&1),phase)) {}
#endif
    }
};
} // namespace fa_v1
