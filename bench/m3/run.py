"""同输入的强基线轮换。原始样本按每层微秒保留，未通过判定的后端不参与加速比。"""
import argparse
import json
import sys
from pathlib import Path
from statistics import median
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from bench.m3 import decode, prep
from bench.flashdecoding.correctness import check_close
from bench.fused_ops.correctness import reference,verify


# ================= (1) 预热、图捕获、正确性检查和计时彼此隔离 =================
def capture(run,layers):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(layers):
            out = run()
    return graph,out


def sample(plans,buf,rounds):
    # 每轮移动一个首发位置。每个后端各自清空 L2，flush / 预热不在 Events 内。
    samples = {tag:dict(cold=[],graph=[]) for tag in plans}
    tags = list(plans)
    for window,index in (("cold",0),("graph",1)):
        events = []
        for i in range(rounds):
            r = i%len(tags)
            for tag in tags[r:]+tags[:r]:
                graph,_ = plans[tag][index]
                start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                if index==0:
                    buf.zero_()
                else:
                    graph.replay()
                start.record()
                graph.replay()
                end.record()
                events.append((tag,start,end))
        torch.cuda.synchronize()
        for tag,start,end in events:
            samples[tag][window].append(start.elapsed_time(end)*1000/(32 if index else 1))
    return samples


def profile(run):
    torch.cuda.synchronize()
    rt = torch.cuda.cudart()
    rt.cudaProfilerStart()
    try:
        result = run()
        torch.cuda.synchronize()
        return result
    finally:
        rt.cudaProfilerStop()


def point(kind,shape,buf,rounds,*,tags=None,profiling=False):
    fd = kind=="decode"
    a = (decode if fd else prep).make(*shape)
    ref = decode.reference(a) if fd else reference(*a)
    results,plans,keep = {},{},[]
    if tags is None:
        tags = ["v0","v1","v2","xqa","tc","fi","triton"] if fd else ["v0","v1","strong","native","native32"]
        if fd and shape[-1]>1:
            tags.extend(["v2loop","prefill"])
    print(kind,shape,flush=True)
    for tag in tags:
        # (2) 每个前处理后端使用独立、相同初值的 K/V 池，防止前一个结果掩盖漏写。
        data = a if fd else [*a[:6],a[6].clone(),a[7].clone(),*a[8:]]
        def check(o,data=data):
            if fd:
                x = torch.stack(o,dim=1) if isinstance(o,list) else o
                return check_close(x,ref,x.dtype)
            return verify(data,o,ref)
        try:
            run = (decode if fd else prep).bind(tag,data)
            pre = check(run())
            if not pre["passed"]:
                results[tag] = dict(status="precision",pre=pre)
                print(tag,results[tag],flush=True)
                continue
            run()
            if profiling:
                result = check(profile(run))
                assert result["passed"]
                print("PROFILE_PASS",tag,shape,file=sys.stderr,flush=True)
                continue
            plans[tag] = (capture(run,1),capture(run,32))
            keep.append((tag,run,check,data))
            results[tag] = dict(status="ok",pre=pre)
        except NotImplementedError as exc:
            results[tag] = dict(status="unsupported",reason=str(exc))
        except Exception as exc:
            # 冻结 v0 的 FP8 大批次已知有舍入边界。保留失败点，不提供计时。
            if (tag=="v0" and (fd or not isinstance(exc,AssertionError))) or profiling or tag in (
                    "v1","v2","e01","naive","v2loop"):
                raise
            # 保留算子实际错误。禁止因缺包或 JIT 失败改用另一个同名实现。
            torch.cuda.synchronize()
            status = "precision" if isinstance(exc,AssertionError) else "error"
            results[tag] = dict(status=status,reason=f"{type(exc).__name__} {exc}"[:480])
            print(tag,results[tag],flush=True)
    if profiling:
        return
    assert plans
    samples = sample(plans,buf,rounds)
    for tag,run,check,data in keep:
        # (3) 两个图都要实际覆写输出。计时已结束，先用哨兵重新污染池和输出。
        post = []
        for graph,out in plans[tag]:
            if not fd:
                for pool,src in zip(data[6:8],a[6:8]):
                    pool.copy_(src)
            for x in (out if isinstance(out,(list,tuple)) else [out]):
                x.fill_(float("nan"))
            graph.replay()
            post.append(check(out))
        assert all(x["passed"] for x in post), (tag,post)
        results[tag].update(post=post,**samples[tag])
    print(" ".join(f"{k}={median(v['cold']):.3f}/{median(v['graph']):.3f}"
                   for k,v in samples.items()),flush=True)
    return dict(shape=shape,results=results)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind",choices=("decode","prep"))
    ap.add_argument("--out",type=Path)
    ap.add_argument("--mode",choices=("matrix","smoke","learn","sweep","profile"),default="matrix")
    ap.add_argument("--profile",help="one backend")
    ap.add_argument("--fp8",action="store_true")
    ap.add_argument("--rounds",type=int,default=12)
    ap.add_argument("--start",type=int,default=0)
    ap.add_argument("--stop",type=int)
    args = ap.parse_args()
    fd = args.kind=="decode"
    tags = None
    shapes = list((decode if fd else prep).shapes())
    if args.mode=="smoke":
        shapes = ([([32768]*4,32,4,128,16,x,1) for x in (False,True)] +
                  [([32768],8,1,256,16,x,m) for x in (False,True) for m in (1,2)] if fd
                  else [(n,8,x) for n in (1,16,4096) for x in (False,True)])
    elif args.mode=="profile":
        assert args.profile
        tags = [args.profile]
        shapes = [([131072]*4,32,4,128,16,args.fp8,1) if fd else (4096,16,args.fp8)]
    elif args.mode=="learn":
        tags = ["e01","v0","v1","v2"] if fd else ["naive","v0","v1","strong"]
        shapes = ([([n],h,h//8,d,16,False,1) for n in (2048,32768) for h,d in ((32,128),(8,256))]
                  if fd else [(n,8,x) for n in (1,16,1024) for x in (False,True)])
    elif args.mode=="sweep":
        assert fd
        tags = ["v0","v1","v2","tc","triton"]
        shapes = [([n]*b,h,h//8,d,p,x,1) for h,d in ((32,128),(8,256),(16,256))
                  for n,b,p in ((32768,1,16),(131072,4,16),(32768,4,1)) for x in (False,True)]
    assert args.rounds>=1
    buf = torch.empty(256<<20,device="cuda",dtype=torch.uint8)
    shapes = shapes[args.start:args.stop]
    assert shapes
    info = dict(kind=args.kind,mode=args.mode,rounds=args.rounds,flush_mib=256,layers=32,
                gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),time=time.strftime("%FT%T%z"))
    if args.out:
        with args.out.open("x") as f:
            print(json.dumps(info),file=f)
    # 每个形状一条完整的 JSONL，窗口意外中断时能准确定位最后一个完成点。
    for shape in shapes:
        row = point(args.kind,shape,buf,args.rounds,tags=tags,profiling=args.mode=="profile")
        if args.out:
            with args.out.open("a") as f:
                print(json.dumps(row,allow_nan=False),file=f)
    print("PASS sampled",len(shapes),flush=True)


if __name__=="__main__":
    main()
