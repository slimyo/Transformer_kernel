cmake_minimum_required(VERSION 3.22)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
# 先查询 PyTorch 的活动设备，跨架构构建可显式传 -DCMAKE_CUDA_ARCHITECTURES。
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
  execute_process(COMMAND "${Python3_EXECUTABLE}" -c
    "import torch; print(''.join(map(str,torch.cuda.get_device_capability())) if torch.cuda.is_available() else '80;89;90;120')"
    OUTPUT_VARIABLE CMAKE_CUDA_ARCHITECTURES OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
endif()
project(transformer_kernel LANGUAGES CXX CUDA)
message(STATUS "Transformer_kernel CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
set(CUTLASS_INC "$ENV{CUTLASS_INC}" CACHE PATH "Directory containing cute/tensor.hpp")
if(NOT EXISTS "${CUTLASS_INC}/cute/tensor.hpp")
  message(FATAL_ERROR "Set CUTLASS_INC to the CUTLASS include directory")
endif()
# 使用激活环境的 ATen、dispatcher 和 C++ ABI，兼容 wheel 内的 CUDA Toolkit。
execute_process(COMMAND "${Python3_EXECUTABLE}" -c
  "import torch, pathlib; print(pathlib.Path(torch.__file__).resolve().parent); print(int(torch._C._GLIBCXX_USE_CXX11_ABI)); print(torch.version.cuda.split('.')[0])"
  OUTPUT_VARIABLE INFO OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
string(REPLACE "\n" ";" INFO "${INFO}")
list(GET INFO 0 TORCH_DIR)
list(GET INFO 1 ABI)
list(GET INFO 2 TORCH_CUDA_MAJOR)
string(REGEX MATCH "^[0-9]+" NVCC_MAJOR "${CMAKE_CUDA_COMPILER_VERSION}")
if(NOT TORCH_CUDA_MAJOR STREQUAL NVCC_MAJOR)
  message(FATAL_ERROR "Choose a CUDA Toolkit matching PyTorch's CUDA major version (${TORCH_CUDA_MAJOR})")
endif()
# E06 的内联 FP8 转换只支持 sm_89+。构建 Ampere 时，仅在生成目录替换该指令。
# 根据 __CUDA_ARCH__ 划分 device pass，使同一 fatbin 中的 Ada 及以上保持原 PTX。
set(FD_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/src/flashdecoding/versions/v0_e06_paged_baseline/flash_decoding_cute.cu")
if(CMAKE_CUDA_ARCHITECTURES MATCHES "(^|;)(8[0-8]|native|all)")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${FD_SOURCE}")
  file(READ "${FD_SOURCE}" FD_TEXT)
  set(PTX_LINE [=[asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(fp8x2));]=])
  string(FIND "${FD_TEXT}" "${PTX_LINE}" POS)
  if(POS EQUAL -1)
    message(FATAL_ERROR "E06 conversion changed, check the Ampere adapter")
  endif()
  string(REPLACE "${PTX_LINE}" "#include \"fp8_conversion.cuh\"" FD_TEXT "${FD_TEXT}")
  set(FD_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/flash_decoding_portable.cu")
  file(CONFIGURE OUTPUT "${FD_SOURCE}" CONTENT "#include <cuda_fp8.h>\n${FD_TEXT}" @ONLY)
endif()
add_library(flash_cute SHARED
  src/flashdecoding/versions/naive_e01/decode.cu
  src/fused_ops/versions/naive_steps/steps.cu
  src/flashdecoding/paged_ops.cpp
  src/flashdecoding/versions/v1_conflict_free_bf16_tc/decode.cu
  src/flashdecoding/versions/v1_conflict_free_bf16_tc/merge.cu
  src/flashdecoding/versions/v2_sm120_fp8_tc_mtp_varlen/dispatch.cu
  src/fused_ops/versions/v1_warp_reg_zero_smem_paged_fp8/append.cu
  src/fused_ops/versions/v1_warp_reg_zero_smem_paged_fp8/ops.cpp
  src/flashattention/versions/v0_e06_baseline/forward.cu
  src/flashattention/versions/v0_e06_baseline/backward.cu
  src/flashattention/versions/v1_kv_pipe_reg_diet/forward.cu
  src/flashattention/versions/v1_kv_pipe_reg_diet/backward.cu
  src/flashattention/versions/v2_causal_sched_gqa_d256/forward.cu
  src/flashattention/versions/v2_causal_sched_gqa_d256/backward.cu
  src/flashattention/versions/v2_causal_sched_gqa_d256/prefill.cu
  "${FD_SOURCE}"
  src/flashattention/ops.cpp
  src/flashattention/version_ops.cpp
  src/fused_ops/versions/v0_block_smem_naive_fused/append.cu)
set_target_properties(flash_cute PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CUDA_RUNTIME_LIBRARY Shared
  BUILD_WITH_INSTALL_RPATH YES INSTALL_RPATH "$ORIGIN/../torch/lib")
target_compile_definitions(flash_cute PRIVATE _GLIBCXX_USE_CXX11_ABI=${ABI}
  TORCH_EXTENSION_NAME=transformer_kernel_ops)
target_include_directories(flash_cute PRIVATE src/flashdecoding "${CUTLASS_INC}" "${TORCH_DIR}/include"
  "${TORCH_DIR}/include/torch/csrc/api/include" ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_compile_options(flash_cute PRIVATE -O3
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo;--expt-relaxed-constexpr;--extended-lambda;-Xptxas=-v>)
target_link_directories(flash_cute PRIVATE "${TORCH_DIR}/lib")
target_link_libraries(flash_cute PRIVATE Python3::Module torch torch_cpu torch_cuda torch_python c10 c10_cuda)

# 可选资源复核。只改变两份冻结对照的 ptxas，保持默认与 M1–M3 历史测量一致。
# CUDA 13.0 的 -O3 在旧前向的四个实例及旧 D128 的一个实例产生 spill。
option(TK_AUDIT_SPILLS "Assemble archived CUDA kernels with the M4 resource profile" OFF)
if(TK_AUDIT_SPILLS)
  set_property(SOURCE src/flashattention/versions/v0_e06_baseline/forward.cu
               APPEND PROPERTY COMPILE_OPTIONS -Xptxas=-O2)
  set_property(SOURCE "${FD_SOURCE}" APPEND PROPERTY COMPILE_OPTIONS -Xptxas=-O1)
endif()
