// v0 构建适配层。只在封存源码的 cvt_e4m3x2_to_f16x2 函数体内包含。
// fp8x2 的 [0,8)、[8,16) 各是一份 E4M3，精确扩成两份 binary16，顺序不变。
// ================= 混合架构编译：保持原寄存器打包与 MMA 操作数 =================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(fp8x2));
#else
    // sm_80 无上述 PTX。CUDA 头提供等价转换，低、高半字分别交给 x、y。
    const auto halves = __nv_cvt_fp8x2_to_halfraw2(fp8x2, __NV_E4M3);
    f16x2 = uint32_t(halves.x) | (uint32_t(halves.y) << 16);
#endif
