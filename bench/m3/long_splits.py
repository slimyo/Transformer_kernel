"""整波与尾波实验。不同 split 共用物理页，逐项复用 M3 的捕获和轮换窗口。"""
import argparse
import json
from itertools import product
from pathlib import Path
import sys
from statistics import median
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from bench.m3 import decode
from bench.m3.run import capture,sample,check_close


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    args = ap.parse_args()
    buf = torch.empty(256<<20,dtype=torch.uint8,device="cuda")
    # (1) H 主形状的整页特化与分段反例。
    with args.out.open("x") as f:
        for h,b,p,x in product((32,),(4,),(16,),(False,True)):
            a = decode.make([131072]*b,h,h//8,128,p,x,1)
            ref = decode.reference(a)
            base = b*(h//8)
            rows = {}
            plans,keep = {},{}
            choices = [max(1,n*70//base) for n in (8,9,10,11,12,16)]
            choices += [None]
            for s in choices:
                tag = "tc" if s is None else str(s)
                run = decode.bind("tc" if s is None else "v2",a,s)
                result = check_close(run(),ref,ref.dtype)
                assert result["passed"],(h,b,p,x,tag,result)
                keep[tag] = run
                plans[tag] = (capture(run,1),capture(run,32))
                rows[tag] = dict(status="ok",pre=result)
            # (2) 每一组经过两轮完整的起始位置旋转，两个窗口都跑完再检查缓存的输出。
            data = sample(plans,buf,2*len(plans))
            for tag,items in plans.items():
                post = []
                for graph,out in items:
                    out.fill_(float("nan"))
                    graph.replay()
                    post.append(check_close(out,ref,ref.dtype))
                assert all(v["passed"] for v in post)
                rows[tag].update(post=post,**data[tag])
            print(json.dumps(dict(h=h,b=b,p=p,fp8=x,n=131072,results=rows)),file=f,flush=True)
            print(h,b,p,x," ".join(f"{k} {median(r['cold']):.2f}/{median(r['graph']):.2f}"
                                   for k,r in rows.items()),flush=True)
            del plans,keep,run,a,graph,out


if __name__=="__main__":
    main()
