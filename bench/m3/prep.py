"""Qwen4 前处理同输入对照。两条 SGLang 路径调用同一个向量化 C++ 页池写入核。"""
from itertools import product
import torch
from transformer_kernel import get_ops
from bench.fused_ops.correctness import inputs


def shapes():
    for n,h,fp8 in product((1,2,4,8,16,32,128,1024,4096),(8,16),(False,True)):
        yield n,h,fp8


def make(n,h,fp8):
    a = list(inputs(n,h,h//8,256,True,True,torch.bfloat16,fp8,42,pad=False))
    a[0] = a[0].clone(memory_format=torch.contiguous_format)
    a[4] = a[4].bfloat16()
    return a


def bind(tag,a):
    x,wq,wk,pos,table,loc,k,v,hq,gate,eps,shift,rnd,ks,vs = a
    n,hk,d = len(x),k.size(-2),k.size(-1)
    # ================= (1) 输出调用方分配。v0 只接受 FP32 表，提前无损扩展 BF16 表值 =================
    if tag=="v0":
        op = get_ops("v0").fused_qk_rmsnorm_mrope_paged_kv_quant_append
        args = (*a[:4],table.float(),*a[5:])
        return lambda: op(*args)
    if tag=="naive":
        return lambda: torch.ops.transformer_kernel.naive_append(*a)
    if tag=="v1":
        out = x.new_empty(n,hq,d),x.new_empty(n,hq if gate else 0,d)
        op = get_ops("v1").fused_qk_rmsnorm_mrope_paged_kv_quant_append_out
        def call():
            op(*a[:8],*out,*a[8:])
            return out
        return call

    # ================= (2) 使用原生 Triton 算子，保留 Q/Gate 交错、K/V 行跨度和物理 slot =================
    assert gate and shift==1. and rnd and pos.ndim==2 and d==256
    qg,ki,vi = x.split((2*hq*d,hk*d,hk*d),dim=1)
    axis = torch.arange(32,device=x.device,dtype=torch.int32)%3
    def append(ko):
        torch.ops.transformer_kernel.append_cache(ko,vi,loc,k,v,ks,vs)
    if tag=="strong":
        from sglang.kernels.ops.attention.fused_qk_rmsnorm_rope_gate import fused_qk_gemma_rmsnorm_rope_gate
        def strong():
            qo,ko,g = fused_qk_gemma_rmsnorm_rope_gate(qg,ki,wq,wk,table,pos,eps,hq,hk,d,64,True,axis)
            append(ko)
            return qo.view(n,hq,d),g
        return strong
    # (3) 分离算子遵循 MRotaryEmbedding.forward_triton 的参数顺序。拆头、连续化留在窗口内。
    assert tag in ("native","native32")
    # 固定同一批 BF16 角度值，只在 plan 时扩展存储。官方旋转核以表类型计算乘积。
    # 原生 BF16 必须原样保留，单独列出扩展表能否满足 FP8 写回逐字节判定。
    trig = table if tag=="native" else table.float()
    from sgl_kernel import gemma_rmsnorm
    from sglang.kernels.ops.attention.rotary_triton import triton_mrope_fused
    # E50。两个完整进程都在 T4、8/1 的 BF16 分离链遇到图捕获失效。
    # 固定 RMSNorm 的目标地址，输入连续化、Gate 拷贝、量化和写页仍完整计入窗口。
    qo = x.new_empty(n*hq,d)
    ko = x.new_empty(n*hk,d)
    def native():
        qi,g = qg.view(n,hq,2*d).chunk(2,dim=-1)
        gemma_rmsnorm(qi.contiguous().view(-1,d),wq,eps,out=qo)
        gemma_rmsnorm(ki.contiguous().view(-1,d),wk,eps,out=ko)
        triton_mrope_fused(qo.view(n,-1),ko.view(n,-1),trig,pos,[11,11,10],d,64,True,False,True,axis)
        append(ko.view(n,-1))
        return qo.view(n,hq,d),g.contiguous()
    return native
