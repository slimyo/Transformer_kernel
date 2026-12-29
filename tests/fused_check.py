"""v0 对拍。完整矩阵检查 FP32、所有页槽、门控和舍入；额外覆盖捕获与错误输入。"""
import argparse
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformer_kernel import get_ops
from bench.fused_ops.correctness import inputs, matrix, reference, verify

op = get_ops("v0").fused_qk_rmsnorm_mrope_paged_kv_quant_append


def exercise(args):
    # 先构造参考再运行。不能用被测核写过的池作为未写位置的期望值。
    ref = reference(*args)
    return verify(args,op(*args),ref)


def suite(quick=False):
    cases = []
    for i, ((hq,hk),d,gate,axes,dtype,fp8) in enumerate(matrix()):
        if quick and i not in (0, 3, 60, 63):
            continue
        for rounding in (False,True):
            args = inputs(17,hq,hk,d,gate,axes,dtype,fp8,420+i,round_norm=rounding)
            result = exercise(args)
            cases.append(dict(hq=hq,hk=hk,d=d,gate=gate,axes=axes,dtype=str(dtype),fp8=fp8,
                              round_norm=rounding,seed=420+i,**result))
    # ================= 尾部、负槽、全 padding、三维池与 FP8 饱和 =================
    for n in (0,1,3,32):
        a = list(inputs(n,16,2,256,True,True,torch.bfloat16,True,182+n))
        a[6:8] = [x.flatten(0,1) for x in a[6:8]]
        a[-2:] = [.001,.0001]
        if n==3:
            a[5][1] = a[6].size(0)  # 正越界也不允许写池。
        exercise(a)
    if quick:
        return {"cases":cases}

    # ================= 负例：不让非法参数到达 kernel =================
    args = inputs(17,8,1,128,False,False,torch.float16,False,763)
    bad = [(0,args[0][:,1:]),(1,args[1][:-1]),(3,args[3].float()),(4,args[4].half()),
           (5,args[5][1:]),(7,args[6]),(7,args[7].float()),(8,0),(10,0.),(13,-.1),(14,float("nan"))]
    for i,value in bad:
        changed = list(args)
        changed[i] = value
        try:
            op(*changed)
        except RuntimeError:
            continue
        raise AssertionError(f"parameter {i} should be rejected")

    # ================= 图重放：改写输入并重新污染缓存，防止只对到预热结果 =================
    args = inputs(17,16,2,256,True,True,torch.bfloat16,True,777)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        exercise(args)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op(*args)
    for val in (0., .125):
        args[0].add_(val)
        for pool in args[6:8]:
            pool.view(torch.uint8).zero_()
        ref = reference(*args)
        graph.replay()
        verify(args,out,ref)

    def call(*xs):
        return op(*xs)
    compiled = torch.compile(call,fullgraph=True)
    args = inputs(17,8,1,128,True,False,torch.float16,False,814)
    ref = reference(*args)
    verify(args,compiled(*args),ref)
    return dict(cases=cases, rejected=len(bad), cuda_graph=True, torch_compile=True,
                side_stream=True, edge_tokens=[0,1,3,32])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out",type=Path)
    args = ap.parse_args()
    result = suite(args.quick)
    if args.out:
        with args.out.open("x") as f:
            json.dump(result,f,indent=2,allow_nan=False)
    print("PASS fused v0",len(result["cases"]),"matrix cases", "quick" if args.quick else "graph, compile, stream, rejects")
