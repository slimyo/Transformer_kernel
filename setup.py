"""从 CMake 取统一的 torch.ops 共享库，源码模式和 wheel 共用同一构建入口。"""
import os
from pathlib import Path
import shutil
import subprocess
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class BuildOps(build_ext):
    def get_ext_filename(self, fullname):
        return str(Path(*fullname.split(".")).with_suffix(".so"))

    def build_extension(self, ext):
        root = Path(__file__).resolve().parent
        build = Path(self.build_temp).resolve()
        subprocess.run(["bash", "scripts/build.sh"], cwd=root, check=True,
                       env=dict(os.environ, PYTHON=sys.executable, TK_BUILD_DIR=str(build)))
        dst = Path(self.get_ext_fullpath(ext.name))
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(build / "libflash_cute.so", dst)


setup(name="transformer-kernel", version="0.1.0", python_requires=">=3.10",
      packages=["transformer_kernel"], install_requires=["torch"],
      ext_modules=[Extension("transformer_kernel.libflash_cute", sources=[])],
      cmdclass={"build_ext": BuildOps})
