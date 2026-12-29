"""M3 复用原 FP32 参考、旧 36+134 和 128 点矩阵。学习版和失败的精度实验分栏。"""
import argparse
import json
import sys
from itertools import product
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bench.m3 import decode as fd
from bench.fused_ops.correctness import inputs, matrix, reference, verify
from bench.flashdecoding.correctness import check_close, run_correctness_suite
from transformer_kernel import get_ops, mrope_axis_mask
sys.path.insert(0,str(ROOT/"bench/flashdecoding"))
from bench.flashdecoding.bench import SUITES


def reject(fn,*a):
    try:
        fn(*a)
    except (RuntimeError,ValueError):
        return 1
    raise AssertionError(f"invalid input accepted by {fn}")


def assert_fd(tag,a,ref,s=None):
    result = check_close(fd.bind(tag,a,s)(),ref,a["q"].dtype)
    assert result["passed"],(tag,a["q"].shape,a["kv_lens_list"],s,result)
    return result


def extra_fd(quick):
    # ================= (1) 不完整页、4D 草稿、空分段、非整组 GQA 和学习版 =================
    records = []
    for d,fp8,dt in product((128,256),(False,True),(torch.bfloat16,torch.float16)):
        for ps,m,h in ((1,1,8),(16,2,8),(1,4,3),(64,8,16),(16,1,8),(64,1,1)):
            if quick and (dt==torch.float16 or m in (4,8) or h==1):
                continue
            a = fd.make([17,131],h,1,d,ps,fp8,m,dt)
            ref = fd.reference(a)
            for tag in (["v1","v2"] if m==1 else ["v2"]):
                for s in (1,7):
                    records.append(dict(tag=tag,d=d,fp8=fp8,dt=str(dt),ps=ps,m=m,h=h,s=s,
                                        **assert_fd(tag,a,ref,s)))
            if not fp8 and ps>1 and m==1:
                records.append(dict(tag="e01",d=d,dt=str(dt),ps=ps,**assert_fd("e01",a,ref,13)))
    if not quick:
        for h,fp8 in product((8,32),(False,True)):
            a = fd.make([64,1025,8192,131072],h,h//8,256 if h==8 else 128,16,fp8)
            ref = fd.reference(a)
            for tag in ("v1","v2"):
                records.append(dict(tag=tag,mixed=True,h=h,fp8=fp8,**assert_fd(tag,a,ref)))
        for h in range(1,17):
            a = fd.make([23,67],h*2,2,128,1)
            ref = fd.reference(a)
            for tag in ("v1","v2"):
                records.append(dict(tag=tag,h=h,ps=1,**assert_fd(tag,a,ref)))
    return records


def guards_fd():
    # (2) 从同一份合法参数只破坏一项。拒绝工作区差一个元素，拒绝跨设备和写别名。
    a = fd.make([17,33],8,2)
    q,k,v,bt,l = (a[name] for name in ("q","k_cache","v_cache","block_table","kv_lens"))
    po = torch.empty(q.numel()*3,device=q.device)
    z = po.new_empty(po.numel()//q.size(-1))
    args = [q,k,v,bt,l,q.clone(),po,z,a["sm_scale"],3]
    bad = [(0,q[:,:7].contiguous()),(1,k.half()),(2,v[:1]),(3,bt.long()),(3,bt[:1]),(4,l.cpu()),
           (4,l[:1]),(5,q),(5,q.half()),(6,po[:-1]),(6,po.half()),(7,z[:-1]),(7,z.long()),
           (8,0.),(9,0),(0,q[:,None].repeat(1,3,1,1)),(0,q.float())]
    count = 0
    for tag in ("v1","v2"):
        for i,x in bad:
            count += reject(get_ops(tag).paged_decode_fwd,*args[:i],x,*args[i+1:])
    return count


def graph_fd():
    # (3) 图内动态分配的依据是设备长度。互换长短请求，覆盖跨页收缩与扩张。
    a = fd.make([1027,1027],8,1,256,16,True,4)
    run = fd.bind("v2",a,11)
    run()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = run()
    for lengths in ([17,1027],[1001,7]):
        a["kv_lens_list"] = lengths
        a["kv_lens"].copy_(torch.tensor(lengths,dtype=torch.int32))
        a["q"].neg_()
        g.replay()
        assert check_close(out,fd.reference(a),out.dtype)["passed"]
    return True


def full_fd():
    results = []
    for suite in ("bf16_fp16_full","fp8_full"):
        for h,hk,d,p,dt,kv,batch,lengths in SUITES[suite]:
            for b,n in product(batch,lengths):
                a = fd.make([n]*b,h,hk,d,p,kv=="fp8_e4m3",1,torch.bfloat16 if dt=="bf16" else torch.float16)
                ref = fd.reference(a)
                row = dict(h=h,hk=hk,d=d,p=p,dt=dt,kv=kv,b=b,n=n)
                for tag in ("v1","v2"):
                    row[tag] = assert_fd(tag,a,ref)
                results.append(row)
                del a,ref
        print("PASS",suite,len(results),flush=True)
    assert len(results)==134
    return results


def ablation():
    # 不把原生 FP8 量化误差算入默认路径的通过数，保留两种方案的原始结果。
    rows = []
    for d,dt,high in product((128,256),(torch.bfloat16,torch.float16),(False,True)):
        a = fd.make([128,2048],16,2,d,16,True,1,dt,qk_scale=12. if high else 1.,v_scale_mag=6. if high else 1.)
        ref = fd.reference(a)
        for tag in ("v2","native1","native2"):
            res = check_close(fd.bind(tag,a)(),ref,dt)
            rows.append(dict(tag=tag,d=d,dt=str(dt),high_mag_qk=high,**res))
            print(tag,d,dt,high,res,flush=True)
    return rows


# ================= 前处理。额外轴映射用切片单独合成逐 token 的一维频率表 =================
def axis_ref(a,section,interleaved):
    x,_,_,pos,table = a[:5]
    rows = table[pos.long()]
    if interleaved:
        selected = rows[0].clone()
        for offset in (0,32):
            for axis,n in enumerate(section[1:],1):
                cols = slice(offset+axis,offset+min(32,3*n),3)
                selected[:,cols] = rows[axis,:,cols]
    else:
        selected = torch.cat([torch.cat([row.split(section,-1)[i] for i,row in enumerate(half)],-1)
                              for half in rows.chunk(2,-1)],-1)
    return reference(*a[:3],torch.arange(len(x),device=x.device),selected,*a[5:])


def split(a):
    d,hk = a[6].size(-1),a[6].size(-2)
    q,k,v = a[0].split((a[8]*(1+int(a[9]))*d,hk*d,hk*d),1)
    # 三个独立 storage，三种行跨度。K 走紧排，V 走未对齐向量回退。
    return q,k.clone(memory_format=torch.contiguous_format),torch.nn.functional.pad(v,(1,3))[:,1:-3]


def fused(quick):
    op = get_ops().fused_qk_rmsnorm_mrope_paged_kv_quant_append
    write = get_ops().fused_qk_rmsnorm_mrope_paged_kv_quant_append_out
    learn = torch.ops.transformer_kernel.naive_append
    rows,extra = [],[]
    for i,((h,hk),d,g,axes,dt,fp8) in enumerate(matrix()):
        if quick and i not in (0,3,60,63):
            continue
        for rnd in (False,True):
            a = inputs(17,h,hk,d,g,axes,dt,fp8,420+i,round_norm=rnd)
            ref = reference(*a)
            rows.append(dict(i=i,round_norm=rnd,**verify(a,op(*a),ref)))
    print("PASS v1 width+9",len(rows),flush=True)
    for fp8,table,inter,section in product((False,True),(torch.bfloat16,torch.float16),(False,True),
                                          ((16,8,8),(11,11,10))):
        if quick and section==(11,11,10):
            continue
        a = list(inputs(13,8,1,256,True,True,torch.bfloat16,fp8,878))
        a[4] = a[4].to(table)
        ref = axis_ref(a,section,inter)
        mask = mrope_axis_mask(section,inter)
        q,k,v = split(a)
        for tag in ("naive","split","out"):
            for pool,value in zip(a[6:8],(13.,-7.)):
                pool.fill_(value)
            args = [q,*a[1:]]
            if tag=="out":
                out = tuple(torch.empty_like(t) for t in ref[:2])
                assert write(*args[:8],*out,*args[8:],mask,k,v) is None
            else:
                out = (learn if tag=="naive" else op)(*args,mask,k,v)
            extra.append(dict(tag=tag,table=str(table),section=section,inter=inter,fp8=fp8,**verify(a,out,ref)))
    for n in (0,1,3,32):
        a = list(inputs(n,16,2,128,False,False,torch.float16,True,182+n))
        a[6:8] = [x.flatten(0,1) for x in a[6:8]]
        a[-2:] = [.001,.0001]
        if n==3:
            a[5][1] = len(a[6])
        ref = reference(*a)
        extra.append(dict(tag="edge",n=n,**verify(a,op(*a),ref)))
    # 对齐的 Qwen4 特化也要经过 sanitizer 和逐字节写池核对，包含 warp 尾块及负槽位。
    aligned = []
    for hk,fp8,n in product((1,2),(False,True),(1,19)):
        a = list(inputs(n,8*hk,hk,256,True,True,torch.bfloat16,fp8,815+n,pad=n>1))
        a[0] = a[0].clone(memory_format=torch.contiguous_format)
        a[4] = a[4].bfloat16()
        ref = axis_ref(a,(16,8,8),False)
        out = tuple(torch.empty_like(t) for t in ref[:2])
        write(*a[:8],*out,*a[8:],mrope_axis_mask((16,8,8),False))
        aligned.append(dict(hk=hk,fp8=fp8,n=n,**verify(a,out,ref)))
    if quick:
        return dict(rows=rows,extra=extra,aligned=aligned)
    a = inputs(17,16,2,256,True,True,torch.bfloat16,True,777)
    out = op(*a)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        write(*a[:8],*out,*a[8:])
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        write(*a[:8],*out,*a[8:])
    for val in (0.,.125):
        a[0].add_(val)
        for pool in a[6:8]:
            pool.view(torch.uint8).zero_()
        ref = reference(*a)
        graph.replay()
        verify(a,out,ref)
    def fn(*xs):
        return op(*xs)
    ref = reference(*a)
    verify(a,torch.compile(fn,fullgraph=True)(*a),ref)
    bad = [(0,a[0][:,1:]),(1,a[1][:-1]),(3,a[3].float()),(4,a[4].int()),(5,a[5][1:]),
           (7,a[6]),(7,a[7].float()),(8,0),(10,0.),(13,-.1),(14,float("nan"))]
    count = sum(reject(op,*a[:i],x,*a[i+1:]) for i,x in bad)
    count += reject(write,*a[:8],out[0],out[0],*a[8:])+reject(op,*a,3)+reject(op,*a,None,a[0])
    count += reject(mrope_axis_mask,(11,11,11))
    return dict(rows=rows,extra=extra,aligned=aligned,rejected=count,graph=True,compiled=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode",choices=("quick","decode","fused","full","ablation","extra"))
    ap.add_argument("--out",type=Path)
    args = ap.parse_args()
    report = {}
    if args.mode in ("quick","decode","extra"):
        report["extra_fd"] = extra_fd(args.mode=="quick")
        print("PASS extra decode",len(report["extra_fd"]),flush=True)
    if args.mode in ("decode","extra"):
        report.update(rejected=guards_fd(),graph=graph_fd())
    if args.mode=="decode":
        report["retained"] = [run_correctness_suite(tag,lambda:fd.Paged(tag),kv_dtype=kv,check_cuda_graph=True)
                              for tag in ("v1","v2") for kv in ("same","fp8_e4m3")]
    if args.mode in ("decode","full"):
        report["full"] = full_fd()
    if args.mode in ("quick","fused"):
        report["fused"] = fused(args.mode=="quick")
    if args.mode=="ablation":
        report["ablation"] = ablation()
    if args.out:
        with args.out.open("x") as out:
            json.dump(report,out,indent=1,allow_nan=False)
    assert all(row["passed"] and row["cuda_graph_passed"] and row["torch_compile_passed"]
               and len(row["cases"])==18 for row in report.get("retained",[]))
    print("PASS M3",args.mode)


if __name__=="__main__":
    main()
