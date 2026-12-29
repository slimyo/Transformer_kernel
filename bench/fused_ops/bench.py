"""Qwen4 预处理 v0。计时包括一次 torch.ops 调用和 Q/Gate 分配，不含页池准备。
每个形状先用同一份输入的 FP32 参考对拍，再预热并记录 CUDA Event 原件。
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from transformer_kernel import get_ops, LIB
from bench.fused_ops.correctness import inputs, reference, verify


def measure(n,hq,fp8,profile):
    op = get_ops("v0").fused_qk_rmsnorm_mrope_paged_kv_quant_append
    args = inputs(n,hq,hq//8,256,True,True,torch.bfloat16,fp8,432,pad=False)
    ref = reference(*args)
    before = verify(args,op(*args),ref)
    for _ in range(10):
        op(*args)
    torch.cuda.synchronize()
    samples = []
    if profile:
        # 只捕获一次目标发射，参考计算、检查和预热都在采样区外。
        torch.cuda.cudart().cudaProfilerStart()
        out = op(*args)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
    else:
        start,stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        for _ in range(30):
            start.record()
            out = op(*args)
            stop.record()
            stop.synchronize()
            samples.append(start.elapsed_time(stop)*1000)
    post = verify(args,out,ref)
    return dict(tokens=n,hq=hq,hkv=hq//8,d=256,gate=True,axes=3,seed=432,
                kv="fp8_e4m3" if fp8 else "bf16",check=before,post=post,
                us=samples,median_us=median(samples) if samples else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    target = ap.add_mutually_exclusive_group(required=True)
    target.add_argument("--profile",action="store_true")
    target.add_argument("--out",type=Path)
    args = ap.parse_args()
    if args.profile:
        measure(16,16,True,True)
        print("PROFILE_PASS",file=sys.stderr)
    else:
        points = [measure(n,hq,fp8,False) for hq in (8,16) for n in (1,16,128,1024) for fp8 in (False,True)]
        sources = ["src/fused_ops/versions/v0_block_smem_naive_fused/append.cu",
                   "bench/fused_ops/bench.py","bench/fused_ops/correctness.py","CMakeLists.txt"]
        data = dict(version="v0",gpu=torch.cuda.get_device_name(),torch=torch.__version__,
                    library_sha=hashlib.sha256(LIB.read_bytes()).hexdigest(),
                    sources={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources},
                    warmup=10,repeats=30,flush=False,points=points)
        with args.out.open("x") as f:
            json.dump(data,f,indent=2,allow_nan=False)
        print("PASS append v0",len(points),"points")
