"""单独编译 FlashDecoding 原版。每个进程只加载一个 TORCH_LIBRARY。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys
import sysconfig

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ROOT / "src/flashdecoding/versions"
HISTORY = VERSIONS / "history"
BUILD = ROOT / "build/fd_history"
ORIGINAL = ROOT / "tests/fixtures/20261227/src/flashdecoding/flash_decoding_cute.cu"
END = VERSIONS / "v0_e06_paged_baseline/flash_decoding_cute.cu"
SHA = {
    "e01": "0440d211e1264b3c93a7d4eba4bab4bef148964a3a9559b1bb4acd6e01b68d86",
    "e02": "6f24c7dce1178b325418ef12fcc024c6124016e2eab503bef7c8ca12c1171189",
    "e03": "a9d6b58b495a7e0fc224937607f735ef44d3363a5623c4fedcdf791921994283",
    "e04": "37e82db355db6b3d4f7bc21f877dcdb4d16259d9aa148bb111777792c8c47e41",
    "e05a": "a3190b2b24b1d149d572049e7366ee33b4532b4095beddd2d26f1a79e99686e5",
    "e05b1": "77ea48e64c5a9f1d97c3b0922d8d9ec025f2cb69c34381754853aa18a2b1b8eb",
    "e05b": "2f109d48dd8828234ab7f63cca0991ae70ae38e5c517183a740f4214f34d3f64",
}
SOURCES = {tag: HISTORY / (tag + ".cu") for tag in SHA}
SOURCES.update(e05b=ORIGINAL, e06=END)


def verify():
    for tag, expected in SHA.items():
        # 仅去掉本次新增的整行注释。保留历史文字、换行和空白。
        original = b"".join(line for line in SOURCES[tag].read_bytes().splitlines(True)
                            if not line.lstrip().startswith("// [导读] ".encode()))
        if sha256(original).hexdigest() != expected:
            raise ValueError(f"{tag} 与历史文件不符")
    from scripts.decode_report import recorded_kernel
    if recorded_kernel() != ORIGINAL.read_bytes() or not END.samefile(VERSIONS.parent / END.name):
        raise ValueError("E05b 与 E06 的代码对应关系变化")
    print("PASS  7 historical CUDA sources, E05b → E06 code identity")


def tile(tag, d, fp8):
    if fp8:
        if tag not in ("e05b1", "e05b", "e06"):
            raise ValueError(f"{tag} 还没有 E4M3 路径")
        return 64 if d == 128 else 32
    return 32 if tag.startswith(("e05", "e06")) and d == 128 else 16


def plan(tag, batch, kv_heads, d, length, fp8=False):
    """复原历史 bench/correctness.py 的选段策略，length 取批中的最大有效长度。"""
    if min(batch, kv_heads, length) < 1 or d not in (128, 256):
        raise ValueError("要求正长度、正批量、正 KV 头数和 D=128/256")
    step = tile(tag, d, fp8)
    n = (length + step - 1) // step
    base = batch * kv_heads
    if tag in ("e01", "e02"):
        budget = 64 if length >= 32768 else 32 if length >= 8192 else 16 if length >= 2048 else 4
        return min(budget, n)
    if tag == "e03":
        if base >= 70:
            return 1
        goal = 70 if length <= 2048 else 140 if length <= 8192 else 210 if length <= 32768 else 280
        # 若 base 整除 70，则 goal 也是 base 的整数倍，原驱动的二次取整为恒等操作。
        return min(n, (goal + base - 1) // base, 140)
    goal = 70 if length <= 2048 else 140
    if fp8 and length > 8192 and base >= 8:
        goal = 210
    if step == 32 and not fp8 and length >= 16384 and base >= 16:
        goal = 210
    return min(n, max(1, goal // base))


def library(tag):
    # 源文件变动后拒绝复用旧二进制。
    return BUILD / (tag + "-" + sha256(SOURCES[tag].read_bytes()).hexdigest()[:16] + ".so")


def build(tags, jobs):
    import torch
    torch_root = Path(torch.__file__).resolve().parent
    cutlass = os.getenv("CUTLASS_INC")
    if not cutlass:
        spec = find_spec("flashinfer")
        if spec and spec.origin:
            cutlass = Path(spec.origin).parent / "data/cutlass/include"
    if not cutlass or not (Path(cutlass) / "cute/tensor.hpp").is_file():
        raise SystemExit("请设置 CUTLASS_INC 指向含 cute/tensor.hpp 的目录")
    home = os.getenv("TORCH_CUDA_HOME") or os.getenv("CUDA_HOME")
    nvcc = str(Path(home) / "bin/nvcc") if home else "nvcc"
    flags = [nvcc, "-std=c++20", "-O3", "--shared", "--cudart=shared", "-Xcompiler=-fPIC",
             "--expt-relaxed-constexpr", "--extended-lambda", "-Xptxas=-v", "-arch=sm_120",
             f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
             f"-I{sysconfig.get_path('include')}", f"-I{cutlass}", f"-I{torch_root}/include",
             f"-I{torch_root}/include/torch/csrc/api/include"]
    libs = [f"-L{torch_root}/lib", "-ltorch", "-ltorch_cpu", "-ltorch_cuda",
            "-ltorch_python", "-lc10", "-lc10_cuda"]
    BUILD.mkdir(parents=True, exist_ok=True)

    def compile_one(tag):
        target = library(tag)
        log = BUILD / (tag + ".log")
        print(f"BUILD {tag} → {log.relative_to(ROOT)}", flush=True)
        with log.open("w") as stream:
            subprocess.run([*flags, f"-DTORCH_EXTENSION_NAME=fd_{tag}", str(SOURCES[tag]),
                            *libs, "-o", str(target)], check=True, stdout=stream, stderr=subprocess.STDOUT)
        print("PASS  built", tag, flush=True)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(compile_one, tags))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "plan", "build", "check"])
    parser.add_argument("tag", choices=["all", *SOURCES], nargs="?", default="all")
    parser.add_argument("-j", type=int, default=1, help="并行编译数，设备验证始终串行")
    args = parser.parse_args()
    verify()
    tags = list(SOURCES) if args.tag == "all" else [args.tag]
    if args.action == "plan":
        print("版本  B1 16/2 D256 32K    B4 32/4 D128 128K    同形状 FP8")
        for tag in tags:
            fp = plan(tag, 4, 4, 128, 131072, True) if tag in ("e05b1","e05b","e06") else "—"
            print(f"{tag:7} {plan(tag,1,2,256,32768):>10} {plan(tag,4,4,128,131072):>20} {fp:>14}")
    if args.action == "build":
        build(tags, args.j)
    if args.action == "check":
        for tag in tags:
            if not library(tag).is_file():
                raise SystemExit(f"请先执行 build {tag}")
            subprocess.run([sys.executable, "-B", str(ROOT / "tests/fd_history_gpu.py"), tag],
                           cwd=ROOT, check=True)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
