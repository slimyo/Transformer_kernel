from setuptools import setup

from torch.utils.cpp_extension import BuildExtension, CUDAExtension




setup(
    name="qwen4_custom_ops",
    ext_modules=[
        CUDAExtension(
            name="qwen4_custom_ops._C",
            sources=[
                "csrc/fused_add_rmsnorm.cu",
                "csrc/partial_mrope.cu",
            ],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": [
                    "-O3",
                    "--use_fast_math",
                    "-gencode=arch=compute_120,code=sm_120",
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
