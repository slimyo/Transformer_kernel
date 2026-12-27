"""Focused paged decode measurement. CUDA events and NCU use separate processes."""
import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

import torch
from correctness import CuteBackend, make_paged_inputs, paged_gqa_decode_ref, check_close


@torch.no_grad()
def measure(kv, flush, profile):
    inputs = make_paged_inputs([131072]*4, 32, 4, 128, 16, torch.bfloat16, kv_dtype=kv, seed=42)
    ref = paged_gqa_decode_ref(inputs)
    runner = CuteBackend("v2")
    runner.plan(inputs)
    check = check_close(runner.run(inputs), ref, torch.bfloat16)
    if not check["passed"]:
        raise ValueError(check)
    for _ in range(10):
        flush.zero_()
        runner.run(inputs)
    torch.cuda.synchronize()
    result = dict(kv=kv, splits=runner._state["num_splits"], check=check,
                  k_scale=inputs.get("k_scale",1.), v_scale=inputs.get("v_scale",1.))
    if profile:
        flush.zero_()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        actual = runner.run(inputs)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
    else:
        us=[]
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(30):
            flush.zero_()
            start.record()
            actual=runner.run(inputs)
            end.record()
            end.synchronize()
            us.append(start.elapsed_time(end)*1000.)
        result.update(us=us, median_us=statistics.median(us))
    result["post"]=check_close(actual, ref, torch.bfloat16)
    if not result["post"]["passed"]:
        raise ValueError(result)
    return result


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out",type=Path)
    group.add_argument("--profile",action="store_true")
    args = parser.parse_args()
    if args.out and args.out.exists():
        raise FileExistsError(args.out)
    torch.backends.cuda.matmul.allow_tf32=False
    flush=torch.empty(256*1024**2,device="cuda",dtype=torch.uint8)
    data=[measure(kv,flush,args.profile) for kv in ("same","fp8_e4m3")]
    if args.profile:
        print("PROFILE_PASS", data, file=sys.stderr)
        return
    root = Path(__file__).resolve().parents[2]
    files = [Path(__file__).resolve(), Path(__file__).resolve().with_name("correctness.py"),
             root/"src/flashdecoding/flash_decoding_cute.cu",root/"src/flashdecoding/setup.py"]
    result = dict(device=torch.cuda.get_device_name(),torch=torch.__version__,
                  source_sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in files}, seed=42, q="bf16", B=4,L=131072,Hq=32,Hkv=4,
                  D=128,page_size=16,warmup=10,repeats=30,flush_bytes=flush.numel(),runs=data)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print([(row["kv"],row["median_us"]) for row in data])


if __name__=="__main__":
    main()
