"""FA M2 数值验收。v0..v2 复用原训练 oracle，另以完整 FP32 行独立验证 GQA。

不读核内的分段或布局。参考按 [Hkv, Q行×组内头, D] 做 bmm，FP32 logits 保留
完整合法前缀，只分块 query。所有版本的速度和失败项见 src/flashattention/EVOLUTION.md。
"""
# [M2 5070 Ti] B1 4K 因果 BF16 D64，v0 → v1 → v2 融合前反向 387.440 → 273.952 → 205.344 μs。
# dQ 长等待 7.70% → 1.70% → 0.86%。TMA 单线程等待降低此比例，但核时间略升，详见 EVOLUTION.md。
import argparse
import itertools
import json
import math
from pathlib import Path

import torch
import flash_api
from flash_check import fc, inputs, reference, evaluate, suite
from transformer_kernel import get_ops


# ================= GQA FP32 oracle。相同头组物理上只读一份 K/V =================
@torch.no_grad()
def oracle(q,k,v,causal=True,right=True):
    """单样本 [N,H,D]。右下对齐的第 i 行可见 j<=i+Nk-Nq，空行定义为 (0,-inf)。"""
    nq,h,d=q.shape
    nk,hk,_=k.shape
    group=h//hk
    out=torch.zeros_like(q,dtype=torch.float32,memory_format=torch.contiguous_format)
    l2=torch.full((nq,h),-torch.inf,device=q.device)
    if not nk or not nq:
        return out,l2
    k,v=(x.transpose(0,1).float().contiguous() for x in (k,v))
    # 让 32K×32 头也只持有约 32M 个 logit。BMM 的归约维始终为 D 或完整前缀。
    chunk=max(1,min(512,2**25//(h*nk)))
    cols=torch.arange(nk,device=q.device)
    shift=nk-nq if right else 0
    start=max(0,-shift) if causal else 0
    for i in range(start,nq,chunk):
        j=min(i+chunk,nq)
        end=min(nk,j+shift) if causal else nk
        # (1) query 的行号与组内头号合并到 GEMM 的 M，KV 头号作为 batch。
        a=q[i:j].float().reshape(j-i,hk,group,d).transpose(0,1).reshape(hk,-1,d)
        s=torch.bmm(a,k[:,:end].transpose(1,2)).mul_(d**-.5).view(hk,j-i,group,end)
        if causal:
            diag=torch.arange(i,j,device=q.device)+shift
            s.masked_fill_(cols[:end]>diag[:,None,None],-torch.inf)
        # (2) 独立用自然底 softmax 和 logsumexp，最后将 LSE 换底。
        l2[i:j]=s.logsumexp(-1).transpose(0,1).reshape(j-i,h)*math.log2(math.e)
        o=torch.bmm(s.flatten(1,2).softmax(-1),v[:,:end])
        out[i:j]=o.view(hk,j-i,group,d).transpose(0,1).reshape(j-i,h,d)
    return out,l2


def verify(o,l,ref,dtype):
    """保留 E06 BF16 和 L2 上界，FP16 收紧至 0.002。检查空行符号及有限性。"""
    assert o.dtype==dtype and o.shape==ref[0].shape
    err=float((o.float()-ref[0]).abs().max())
    assert err<=(.02 if dtype==torch.bfloat16 else .002),err
    zerr=None
    if l is not None:
        assert l.shape==ref[1].shape and l.dtype==torch.float
        mask=ref[1].isneginf()
        assert torch.equal(l.isneginf(),mask)
        zerr=float((l-ref[1]).abs().masked_fill(mask,0).amax())
        assert zerr<=.005,zerr
    return dict(o_abs=err,lse2_abs=zerr,passed=True)


def prefix(lengths):
    return torch.tensor([0,*itertools.accumulate(lengths)],device="cuda",dtype=torch.int32)


def packed_ref(xs,qs,ks):
    pieces=zip(xs[0].split(qs),xs[1].split(ks),xs[2].split(ks))
    return tuple(torch.cat(parts) for parts in zip(*(oracle(*ts) for ts in pieces)))


# ================= 三版交错调用。forward 创建的图在换版后仍按原版求导 =================
def routes(quick):
    stats=[]
    assert get_ops() is get_ops("v2")
    for n in ([197,448] if quick else [384,448,512,4096]):
        xs,go=inputs(1,n,n,n+35)
        ref=reference(xs,go,True)
        outputs=[]
        for version in (("v1","v2") if quick else ("v0","v1","v2")):
            fc.set_version(version)
            fc.set_fwd_config()
            for fused in (False,True):
                fc.use_cute_bwd(fused)
                stats.append(dict(n=n,version=version,fused=fused,**evaluate(xs,go,True,ref)))
                outputs.append(fc.flash_attn_func(*xs,True))
        fc.set_version("v1")
        for o in reversed(outputs):
            for got,want in zip(torch.autograd.grad(o,xs,go),ref[2:]):
                assert float((got.float()-want).abs().amax()/(want.abs().amax()+1e-3))<.05
    fc.set_version("v2")
    return stats


@torch.no_grad()
def gqa(quick):
    # (1) batch、行和头 stride 不同，前后保护区填 NaN，保证内核没有把空隙当作输入。
    gen=torch.Generator(device="cuda").manual_seed(2951)
    def view(b,n,h,d,dt,layout):
        if layout==0:
            x=torch.full((b,h,n+2,d+8),torch.nan,device="cuda",dtype=dt)[:,:,1:-1,:d].transpose(1,2)
        else:
            x=torch.full((b,n,2*h,d),torch.nan,device="cuda",dtype=dt)[:,:,::2]
        return x.normal_(generator=gen)
    tests=[]
    for d,dt in itertools.product((64,128,256),(torch.bfloat16,torch.half)):
        shapes=[(65,91,True,True),(75,33,True,True),(65,91,True,False),(67,129,False,True)]
        for nq,nk,causal,right in (shapes[:1] if quick else shapes):
            xs=[view(2,n,h,d,dt,j%2) for j,(n,h) in enumerate(((nq,8),(nk,2),(nk,2)))]
            ref=tuple(torch.stack(z) for z in zip(*(oracle(*r,causal,right) for r in zip(*xs))))
            o,l=fc.flash_prefill(*xs,causal,bottom_right=right)
            tests.append(dict(d=d,dtype=str(dt),nq=nq,nk=nk,causal=causal,right=right,
                              **verify(o,l,ref,dt)))
        # (2) 重复前缀表示零长度样本，两个连续样本不共享可见区间。
        qs,ks=[7,0,129,68],[35,17,0,41]
        xs=[view(1,n,h,d,dt,j%2)[0] for j,(n,h) in enumerate(((sum(qs),8),(sum(ks),1),(sum(ks),1)))]
        ref=packed_ref(xs,qs,ks)
        o,l=fc.flash_prefill(*xs,True,cu_seqlens_q=prefix(qs),cu_seqlens_k=prefix(ks),
                             max_seqlen_q=max(qs),max_seqlen_k=max(ks))
        tests.append(dict(d=d,dtype=str(dt),qs=qs,ks=ks,**verify(o,l,ref,dt)))
        if not quick:
            # (3) 3D 扩展也按旧的左上约定解释矩形。warm runner 复用新版本的输出张量。
            y=[view(1,n,1,d,dt,0).squeeze(2).contiguous() for n in (71,91,91)]
            ref=oracle(*(u[0,:,None,:] for u in y),True,False)
            o,l=get_ops().flash_fwd(*y,True)
            tests.append(dict(d=d,dtype=str(dt),flat=True,**verify(o[0,:,None],l[0,:,None],ref,dt)))
    # (4) 输入元数据错误由 dispatcher 拒绝。前缀和值的合法性由构造方保证。
    invalid=[(*xs,True,prefix(qs),None,129,41),(*xs,True,prefix(qs).long(),prefix(ks),129,41),
             (*xs,True,prefix(qs),prefix(ks),0,0),(xs[0],xs[1],xs[2].float()),
             (xs[0].unsqueeze(0),xs[1],xs[2])]
    for args in invalid:
        try:
            get_ops().flash_fwd(*args)
        except RuntimeError:
            continue
        raise AssertionError("invalid input accepted")
    return tests


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--quick",action="store_true")
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False
    data={}
    if not args.quick:
        for version in ("v0","v1","v2"):
            fc.set_version(version)
            fc.set_fwd_config()
            data[version]=[suite(fused=f) for f in (False,True)]
            flash_api.suite()
            print("PASS",version,"2x32 shapes and DSL API",flush=True)
    data["routes"]=routes(args.quick)
    data["gqa"]=gqa(args.quick)
    if args.out:
        with args.out.open("x") as f:
            json.dump(data,f,indent=2,allow_nan=False)
    print("PASS FA M2",len(data["routes"]),"routes,",len(data["gqa"]),"GQA cases",flush=True)


if __name__=="__main__":
    main()
