"""Run the retained decode suite with both KV formats, including graph/compile checks."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"bench/flashdecoding"))
from correctness import run_correctness_suite, CuteBackend

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out",type=Path)
    args = ap.parse_args()
    data = [run_correctness_suite("cute_v2",lambda: CuteBackend("v2"),
                                  kv_dtype=dtype,check_cuda_graph=True)
            for dtype in ("same","fp8_e4m3")]
    if args.out:
        with args.out.open("x") as f:
            json.dump(data,f,indent=2)
    if not all(x["passed"] and len(x["cases"]) == 18 and x["cuda_graph_passed"]
               and x["torch_compile_passed"] for x in data):
        raise SystemExit("decode regression")
    print("PASS 36 decode checks, graph, compile and split scale")
