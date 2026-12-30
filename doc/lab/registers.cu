// 只编译和反汇编即可阅读。所有实验按 <<<1,32>>> 设计，不自动启动。
// in / out 为不重叠的 FP32 数组，各至少 32×256 项。r05、r06 单独标注。
// 不对任何版本的寄存器数、局部内存指令或性能作预设。
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

// R01 数组能否被拆成标量？令四项都被结果观察到。
extern "C" __global__ void r01(const float* in, float* out) {
    int t=threadIdx.x;
    float x[4];
    #pragma unroll
    for (int i=0;i<4;++i) x[i]=in[i*32+t];
    out[t]=fmaf(x[0],x[1],x[2]*x[3]);
}

// R02 同一组输入，选取其中两项。控制变量是索引是否为编译期常量。
template<bool Dynamic>
__global__ void r02(const float* in, float* out, unsigned idx) {
    int t=threadIdx.x;
    float x[16],sum=0;
    #pragma unroll
    for (int i=0;i<16;++i) {
        x[i]=in[i*32+t];
        sum+=x[i];
    }
    int k=Dynamic ? (idx&15) : 3;
    out[t]=fmaf(x[k],x[k^8],sum);
}
template __global__ void r02<false>(const float*,float*,unsigned);
template __global__ void r02<true>(const float*,float*,unsigned);

// R03 每次只改 #pragma unroll 的值，比较指令数和资源。
extern "C" __global__ void r03(const float* in, float* out) {
    int t=threadIdx.x;
    float a=0,b=0;
    #pragma unroll 2
    for (int i=0;i<32;i+=2) {
        a+=in[i*32+t];
        b+=in[(i+1)*32+t];
    }
    out[t]=a+b;
}

// R04 相同伙伴，不同交接。out 的前后各 32 项应当逐位一致。
extern "C" __global__ void r04(const float* in, float* out) {
    __shared__ float row[32];
    int t=threadIdx.x;
    float x=in[t];
    row[t]=x;
    __syncwarp();
    out[t]=row[t^4];
    out[32+t]=__shfl_xor_sync(0xffffffffu,x,4);
}

// R05 输入仍为 FP32，输出至少 64 个 uint32。比较两种 16 位格式。
extern "C" __global__ void r05(const float* in, unsigned* out) {
    int t=threadIdx.x;
    float a=in[t],b=in[32+t];
    __half2 h=__floats2half2_rn(a,b);
    __nv_bfloat162 f=__floats2bfloat162_rn(a,b);
    out[t]=__half_as_ushort(h.x)|(unsigned(__half_as_ushort(h.y))<<16);
    out[t+32]=__bfloat16_as_ushort(f.x)|(unsigned(__bfloat16_as_ushort(f.y))<<16);
}

// R06 一个 warp。A[16,16] 和 B[16,8] 均为行主序 half，C[16,8] 为 float。
// 固定一个 m16n8k16，不经过共享内存，方便核对 PTX 操作数顺序。
extern "C" __global__ void r06(const __half* a, const __half* b, float* c) {
    int g=threadIdx.x/4,t=threadIdx.x%4;
    auto pack=[](__half lo,__half hi) {
        return unsigned(__half_as_ushort(lo))|(unsigned(__half_as_ushort(hi))<<16);
    };
    int i=g*16+2*t,j=2*t*8+g;
    unsigned a0=pack(a[i],a[i+1]), a1=pack(a[i+128],a[i+129]);
    unsigned a2=pack(a[i+8],a[i+9]), a3=pack(a[i+136],a[i+137]);
    unsigned b0=pack(b[j],b[j+8]), b1=pack(b[j+64],b[j+72]);
    float x,y,z,w;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0f00000000,0f00000000,0f00000000,0f00000000};"
                 : "=f"(x),"=f"(y),"=f"(z),"=f"(w)
                 : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
    int d=g*8+2*t;
    c[d]=x; c[d+1]=y; c[d+64]=z; c[d+65]=w;
}

// R07 16 B 自然对齐，lane t 读取隔壁线程的共享槽。
extern "C" __global__ void r07(const float4* in, float4* out) {
    __shared__ float4 slot[32];
    int t=threadIdx.x;
    unsigned addr=__cvta_generic_to_shared(&slot[t]);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 "cp.async.commit_group;\ncp.async.wait_group 0;"
                 :: "r"(addr),"l"(in+t):"memory");
    __syncwarp();
    out[t]=slot[t^1];
}

// R08 全部读取在屏障之前，之后以静态下标展开计算。比较两个 N 的编译结果。
template<int N>
__global__ void r08(const float* in, float* out) {
    float v[N];
    int t=threadIdx.x;
    #pragma unroll
    for (int j=0;j<N;++j) v[j]=static_cast<volatile const float*>(in)[j*32+t];
    __syncthreads();
    float acc=0;
    #pragma unroll
    for (int j=0;j<N;++j) acc+=v[j];
    #pragma unroll
    for (int j=0;j<N;++j) acc=fmaf(acc,0.999f,v[j]);
    out[t]=acc;
}
template __global__ void r08<32>(const float*,float*);
template __global__ void r08<256>(const float*,float*);
