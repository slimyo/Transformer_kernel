"""M2。相同输入与同一 CUDA 流，先做严格 FP32 参考，再轮换发射，留存所有样本。

D64 沿用 E06 的八点、种子、误差和 autograd 计时窗口。宽头只计前向，
FlashInfer 先 plan，变长 SDPA 按样本发射。RTX 5070 Ti 实测与反例见 doc/M2.md。
"""
# [M2 5070 Ti] B1 4K 因果 BF16 D64，v0 → v1 → v2 融合前反向 387.440 → 273.952 → 205.344 μs。
# dQ 长等待 7.70% → 1.70% → 0.86%。TMA 单线程等待降低此比例，但核时间略升，详见 EVOLUTION.md。
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"tests"),str(ROOT)]
from attention_m2 import get_ops, oracle, packed_ref, prefix, verify
from flash_check import inputs, reference, evaluate, fc
from bench.flashattention import MATRIX, backends, step, paired

# ================= 1. 计量口径。一次 FMA 计 2 FLOP，只计有效位置，反向不重复记重算 =================
PEAK=87.9  # dense BF16/FP16 Tensor Core、FP32 accumulate，参考频率，来源见 doc/M2.md
DTYPES={"bf16":torch.bfloat16,"fp16":torch.float16}
PREFILL=[(h,h//8,d,dt,[n])
         for h,d,dt in ((8,256,"bf16"),(8,256,"fp16"),(16,256,"bf16"),(32,128,"bf16"))
         for n in (512,1024,4096,16384,32768) if d==256 or n>=1024]
PREFILL += [(8,1,256,dt,[512,1536,4096]) for dt in DTYPES]


def rates(data,flops):
    for entry in data.values():
        entry["tflops"]=flops/entry["median_us"]/1e6
        entry["mfu_pct"]=entry["tflops"]/PEAK*100
    return data


def capture(op):
    # 只包住一次实际发射。探针前后均同步，避免把参考或输入生成核计入发射数。
    torch.cuda.synchronize()
    rt=torch.cuda.cudart()
    rt.cudaProfilerStart()
    try:
        out=op()
        torch.cuda.synchronize()
        return out
    finally:
        rt.cudaProfilerStop()


def native(tag,fused):
    # 三版共用一层 autograd 包装，绑定函数对象，计时内不调用 set_version。
    ops=get_ops(tag)
    class Attention(torch.autograd.Function):
        @staticmethod
        def forward(ctx,q,k,v,causal):
            o,l=ops.flash_fwd(q,k,v,causal)
            ctx.save_for_backward(q,k,v,o,l)
            ctx.causal=causal
            return o

        @staticmethod
        def backward(ctx,go):
            return (*ops.flash_bwd(*ctx.saved_tensors,go,ctx.causal,fused),None)
    return Attention.apply


def train(index,mode,trial):
    b,n,causal=MATRIX[index]
    seed=4200+index
    xs,go=inputs(b,n,n,seed)
    ref=reference(xs,go,causal)
    # (1) 六条 C++ 路线与 DSL、SDPA 逐一使用同一组 BF16 引用，检查 L2 和全部梯度。
    ops={f"{tag}_{route}":native(tag,route=="fused")
         for tag in ("v0","v1","v2") for route in ("split","fused")}
    if mode.startswith("v"):
        ops={mode:ops[mode]}
    elif mode=="train":
        others=backends(True)
        ops.update(dsl=others["dsl"],sdpa=others["sdpa"])
    else:
        ops["sdpa"]=backends(False)["sdpa"]
    keys=list(ops)
    ops={k:ops[k] for k in keys[trial:]+keys[:trial]}
    checks={}
    for name,op in ops.items():
        stats=evaluate(xs,go,causal,ref,name,op)
        if name.startswith("v"):
            with torch.no_grad():
                _,l=get_ops(name[:2]).flash_fwd(*xs,causal)
                stats["lse2_abs"]=float((l-ref[1]).abs().amax())
                assert stats["lse2_abs"]<=.005,stats
        checks[name]=stats
    if mode.startswith("v"):
        grads=capture(lambda:step(ops[mode],xs,go,causal,True))
        for actual,want in zip(grads,ref[2:]):
            assert float((actual.float()-want).abs().amax()/(want.abs().amax()+1e-3))<.05
        print("PROFILE_PASS",mode,file=sys.stderr)
        return
    # (2) 沿用 v0 的事件函数。训练按 QKᵀ、PV、dV、dP、dQ、dK 六次有效 GEMM 计。
    pairs=n*(n+1)//2 if causal else n*n
    r=dict(b=b,n=n,causal=causal,seed=seed,checks=checks,order=list(ops))
    for label in ("fwd","fwd_bwd"):
        full=label=="fwd_bwd"
        r[label]=rates(paired(ops,xs,go,causal,full),b*64*pairs*(12 if full else 4))
        print(index,b,n,causal,label,{k:round(v["median_us"],3) for k,v in r[label].items()},flush=True)
    return r


# ================= 2. 宽头前向。形状变换仅创建视图，所有后端共用原始 Q/K/V =================
def torch_gqa(xs,lengths):
    # SDPA 接受 [B,H,N,D]。混批没有做 padding，分别发射再拼成 [T,H,D]。
    chunks=tuple(zip(*(x.split(lengths) for x in xs)))
    def call():
        out=[sdpa(*(x.transpose(0,1)[None] for x in batch),is_causal=True,enable_gqa=True)
             [0].transpose(0,1) for batch in chunks]
        return out[0] if len(out)==1 else torch.cat(out)
    return call


def fi_gqa(xs,cu,h,hk,d,dt):
    import flashinfer
    scratch=torch.empty(128*1024**2,dtype=torch.uint8,device="cuda")
    wrapper=flashinfer.BatchPrefillWithRaggedKVCacheWrapper(scratch,kv_layout="NHD")
    wrapper.plan(cu,cu,h,hk,d,causal=True,q_data_type=dt,kv_data_type=dt)
    return lambda:wrapper.run(*xs),str(getattr(wrapper,"_backend","auto"))


@torch.no_grad()
def prefill(index,mode,trial):
    h,hk,d,name,lengths=PREFILL[index]
    dt=DTYPES[name]
    gen=torch.Generator(device="cuda").manual_seed(5500+index)
    xs=tuple(torch.randn(sum(lengths),heads,d,device="cuda",dtype=dt,generator=gen) for heads in (h,hk,hk))
    cu=prefix(lengths)
    ref=packed_ref(xs,lengths,lengths)
    op=get_ops().flash_fwd
    def cpp():
        if len(lengths)>1:
            return op(*xs,True,cu,cu,max(lengths),max(lengths))
        o,l=op(*(x[None] for x in xs),True)
        return o[0],l[0]
    if mode=="gqa":
        verify(*cpp(),ref,dt)
        verify(*capture(cpp),ref,dt)
        print("PROFILE_PASS gqa",file=sys.stderr)
        return
    # (1) 所有后端用相同的完整 FP32 前缀。禁用 TF32，不以任意一条待测路径充当参考。
    fi,backend=fi_gqa(xs,cu,h,hk,d,dt)
    ops=dict(v2=cpp,sdpa=torch_gqa(xs,lengths),flashinfer=fi)
    keys=list(ops)
    keys=keys[trial:]+keys[:trial]
    def check():
        return {k:verify(*(ops[k]() if k=="v2" else (ops[k](),None)),ref,dt) for k in keys}
    before=check()
    # (2) 轮换首发，保留每个事件样本。准备阶段和 plan 在计时外，输出分配在窗口内。
    warmup,repeats=10,30
    for i in range(warmup):
        for key in keys[i%3:]+keys[:i%3]:
            ops[key]()
    data={k:dict(us=[]) for k in keys}
    start,stop=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    stop.record()
    torch.cuda.synchronize()
    for i in range(repeats):
        for key in keys[i%3:]+keys[:i%3]:
            start.record()
            ops[key]()
            stop.record()
            stop.synchronize()
            data[key]["us"].append(start.elapsed_time(stop)*1000)
    for t in data.values():
        t["median_us"]=statistics.median(t["us"])
    flops=4*h*d*sum(n*(n+1)//2 for n in lengths)
    print(index,h,hk,d,name,lengths,backend,{k:round(v["median_us"],3) for k,v in data.items()},flush=True)
    return dict(hq=h,hkv=hk,d=d,dtype=name,lengths=lengths,seed=5500+index,
                order=keys,flashinfer_backend=backend,checks=before,post=check(),fwd=rates(data,flops))


# ================= 3. 每个进程只产出一份不可覆盖的 JSON，缺点或对拍失败即不发布 =================
def main():
    p=argparse.ArgumentParser()
    modes=["train","prefill","quick","gqa"]+[f"v{v}_{r}" for v in (1,2) for r in ("split","fused")]
    p.add_argument("mode",choices=modes)
    p.add_argument("--trial",type=int,choices=(0,1,2),default=0)
    p.add_argument("--out",type=Path)
    p.add_argument("--index",type=int)
    args=p.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False
    if args.mode.startswith("v"):
        return train(4,args.mode,0)
    if args.mode=="gqa":
        return prefill(PREFILL.index((16,2,256,"bf16",[4096])),"gqa",0)
    if not args.out or args.out.exists():
        p.error("a fresh --out is required")
    prop=torch.cuda.get_device_properties(0)
    doc=dict(mode=args.mode,trial=args.trial,warmup=10,repeats=30,peak=PEAK,
             start=time.time(),torch=str(torch.__version__),cuda=torch.version.cuda,
             gpu=prop.name,device=os.environ.get("CUDA_VISIBLE_DEVICES"),sm_count=prop.multi_processor_count,
             lib_sha256=hashlib.sha256(fc.LIB.read_bytes()).hexdigest(),points=[])
    if args.mode=="prefill":
        import flashinfer
        doc["flashinfer"]=str(flashinfer.__version__)
        fn,indices=prefill,range(len(PREFILL))
    else:
        fn,indices=train,([4] if args.mode=="quick" else range(len(MATRIX)))
    if args.index is not None:
        indices=[args.index]
    for idx in indices:
        doc["points"].append(fn(idx,args.mode,args.trial))
    doc["end"]=time.time()
    with args.out.open("x") as f:
        json.dump(doc,f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
