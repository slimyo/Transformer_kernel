import os
from setuptools import setup

from torch.utils.cpp_extension import BuildExtension, CUDAExtension



CUTLASS_INC = os.environ["CUTLASS_INC"]
if not os.path.isfile(os.path.join(CUTLASS_INC,"cute","tensor.hpp")):
    raise RuntimeError("CUTLASS_INC must contain cute/tensor.hpp")

setup(
    name="cute_flashdecoding_ext",
    ext_modules=[
        CUDAExtension(
            name="cute_flashdecoding_ext",
            sources=["flash_decoding_cute.cu"],
            include_dirs=[CUTLASS_INC],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++20"],
                "nvcc": [
                    "-O3",
                    "-std=c++20",
                    "-gencode=arch=compute_120,code=sm_120",
                    "--expt-relaxed-constexpr",
                    "--expt-extended-lambda",
                    "-Xptxas=-v",
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
