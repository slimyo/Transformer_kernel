"""A matched correctness and warm CUDA-event benchmark. Run from any working directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics as st
import subprocess
import sys
from datetime import datetime, timezone

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tests"))
from flash_check import fc, inputs, reference, evaluate, suite

MATRIX = [(1,1024,False),(1,1024,True),(4,2048,True),(1,4096,False),
          (1,4096,True),(1,8192,True),(1,16384,True),(1,32768,True)]


def backends(with_dsl):
    def torch_op(q,k,v,c):
        return sdpa(q[:,None],k[:,None],v[:,None],is_causal=c)[:,0]
    ops = {"cpp":fc.flash_attn_func, "sdpa":torch_op}
    if with_dsl:
        sys.path.insert(0,str(ROOT/"src/flashattention/dsl"))
        import flash_attn_autograd as legacy
        legacy.set_fwd_config()
        legacy.use_cute_bwd(fused=True)
        ops["dsl"] = legacy.flash_attn_func
    return ops


def step(op, xs, g, causal, train):
    if train:
        return torch.autograd.grad(op(*xs,causal),xs,g)
    return op(*xs,causal)


def paired(ops, xs, g, causal, train):
    # Same inputs, no cache scrub. Alternate launch order, keep every sample.
    data = {name:[] for name in ops}
    with torch.set_grad_enabled(train):
        for op in ops.values():
            for _ in range(10):
                step(op,xs,g,causal,train)
        torch.cuda.synchronize()
        names = list(ops)
        start,stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        stop.record()
        stop.synchronize()
        for i in range(30):
            for name in names[i%len(names):] + names[:i%len(names)]:
                start.record()
                step(ops[name],xs,g,causal,train)
                stop.record()
                stop.synchronize()
                data[name].append(start.elapsed_time(stop)*1000)
    return {name:dict(us=times,median_us=st.median(times)) for name,times in data.items()}


def profile():
    xs,g = inputs(1,4096,4096,4204)
    ref = reference(xs,g,True)
    evaluate(xs,g,True,ref)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    actual = step(fc.flash_attn_func,xs,g,True,True)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    for a,b in zip(actual,ref[2:]):
        assert float((a.float()-b).abs().amax()/(b.abs().amax()+1e-3)) < .05
    print("PROFILE_PASS",file=sys.stderr)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out",type=Path)
    ap.add_argument("--dsl",action="store_true",help="also run the legacy DSL and its fused backward")
    ap.add_argument("--fused",action="store_true",help="use fused C++ backward for checks and timing")
    ap.add_argument("--profile",action="store_true")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    fc.set_fwd_config()
    fc.use_cute_bwd(fused=args.fused)
    if args.profile:
        return profile()
    if not args.out or args.out.exists():
        ap.error("provide a fresh --out FILE")
    ops = backends(args.dsl)
    gpu = torch.cuda.get_device_properties(0)
    files = [Path(__file__),ROOT/"tests/flash_check.py",ROOT/"CMakeLists.txt"]
    impl = ROOT/"src/flashattention"
    files += [impl/p for p in ("forward.cu","backward.cu","tiles.cuh","flash_cute.py")]
    files += sorted((impl/"dsl").glob("flash_attn*.py")) if args.dsl else [impl/"dsl/flash_attn_autograd.py"]
    doc = dict(utc=datetime.now(timezone.utc).isoformat(), cc=[gpu.major,gpu.minor],
               device=gpu.name, torch=torch.__version__, cuda_runtime=torch.version.cuda,
               gpu_selection=os.getenv("CUDA_VISIBLE_DEVICES"), python=sys.version,
               nvcc=subprocess.check_output(["nvcc","--version"],text=True),
               library_sha=digest(fc.LIB), sources={str(p.relative_to(ROOT)):digest(p) for p in files},
               warmup=10, repeats=30, cpp_bwd="fused" if args.fused else "split",
               suite=suite(fused=args.fused), points=[])
    for index,(b,n,causal) in enumerate(MATRIX):
        xs,g = inputs(b,n,n,4200+index)
        ref = reference(xs,g,causal)
        checks = {name:evaluate(xs,g,causal,ref,name,op) for name,op in ops.items()}
        del ref
        row = dict(b=b,n=n,causal=causal,seed=4200+index,checks=checks)
        for phase in ("fwd","fwd_bwd"):
            row[phase] = paired(ops,xs,g,causal,phase=="fwd_bwd")
            print(b,n,causal,phase, {k:round(v["median_us"],2) for k,v in row[phase].items()},flush=True)
        doc["points"].append(row)
    with args.out.open("x") as f:
        json.dump(doc,f,indent=2,allow_nan=False)


if __name__ == "__main__":
    main()
