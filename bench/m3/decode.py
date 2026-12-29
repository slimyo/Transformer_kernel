"""同页同输入的 Split-KV 版本、外部解码器和多查询验证。计时前单独 plan。"""
from itertools import product
import torch
from transformer_kernel import get_ops
from bench.flashdecoding.correctness import (
    make_paged_inputs, paged_gqa_decode_ref, CuteBackend, FlashInferBackend, TritonBackend,
)

# ================= 1. 在相同物理页上生成多步 Q 与逐步截断的索引 =================
def make(lens, hq=8, hk=1, d=256, ps=16, fp8=False, m=1, dt=torch.bfloat16, seed=42, **kw):
    a = make_paged_inputs(lens,hq,hk,d,ps,dt,"fp8_e4m3" if fp8 else "same",seed=seed,**kw)
    if m>1:
        gen = torch.Generator(device="cuda").manual_seed(seed+1)
        a["q"] = torch.randn(len(lens),m,hq,d,generator=gen,device="cuda").to(dt)
    return a


def steps(a):
    if a["q"].ndim==3:
        return [a]
    results = []
    for i,q in enumerate(a["q"].unbind(1)):
        # 不能只改 kv_lens。FlashInfer 和 Triton 分别消费页 CSR 和 token CSR。
        lengths = [n-a["q"].size(1)+i+1 for n in a["kv_lens_list"]]
        assert min(lengths)>0
        ps = a["page_size"]
        np = [(n+ps-1)//ps for n in lengths]
        def vec(v):
            return torch.tensor(v,device="cuda",dtype=torch.int32)
        def ptr(v):
            return vec([0]+v).cumsum(0,dtype=torch.int32)
        pages = [bt[:p] for bt,p in zip(a["block_table"],np)]
        token = torch.arange(ps,device="cuda",dtype=torch.int32)
        ids = [(x[:,None]*ps+token).flatten()[:n] for x,n in zip(pages,lengths)]
        results.append(dict(a,q=q.contiguous(),kv_lens_list=lengths,kv_lens=vec(lengths),
            fi_indptr=ptr(np),fi_indices=torch.cat(pages),fi_last_page_len=vec([(n-1)%ps+1 for n in lengths]),
            triton_indptr=ptr(lengths),triton_indices=torch.cat(ids)))
    return results


def reference(a):
    outs = [paged_gqa_decode_ref(x) for x in steps(a)]
    return outs[0] if a["q"].ndim==3 else torch.stack(outs,dim=1)


class Paged(CuteBackend):
    """继承历史 split 选择器。工作区大小取决于 B*M*H*S，与 3D 入口兼容。"""
    def __init__(self, tag="v2", splits=None, policy=0):
        self.tag,self.split_mode,self.force = tag,"v2",splits
        ops = get_ops(tag if tag!="e01" else "v0")
        self.op = ops.paged_decode_fwd if tag!="e01" else torch.ops.cute_flashdecoding.naive_e01
        self.fp8_op = ops.paged_decode_fp8_fwd if tag!="e01" else None
        if policy:
            assert tag=="v2"
            self.fp8_op = lambda *x: torch.ops.cute_flashdecoding.v2_fp8_experiment(*x,policy)

    def plan(self,a):
        q = a["q"]
        b,d,hk = len(q),q.size(-1),a["h_kv"]
        fp8 = a["k_cache"].dtype==torch.float8_e4m3fn
        n = max(a["kv_lens_list"])
        s = self.force or self._choose_splits(b,hk,d,n,fp8)
        if self.force is None and self.tag in ("v1","v2") and d==128 and q.numel()//(b*hk*d)<=8:
            # 一个 warp 一段，沿历史轴扩大四倍任务数，维持原来分给每个 warp 的 token 数。
            s = min(4*s, (n+15)//16)
        if self.force is None and self.tag=="v2" and q.ndim==3:
            # E47 的六档扫描在 12 CTA/SM 附近出现尾波。长历史上的单 warp CTA 取 16 CTA/SM。
            # 70 是当前目标卡的 SM 数。按 16 个 tile 设下限，避免短段过多、合并时间挤占主核。
            if d==128 and q.size(-2)//hk<=8 and n>=32768:
                s=max(1,min(1024,16*70//(b*hk),n//256))
            # E37 的 16/2、B4 下 P1 与 P16 对照。四 warp 组成一个 CTA，两波预算即可。
            if d==256 and fp8 and n>8192:
                s=max(1,min(140//(b*hk),(n+63)//64))
        if self.tag=="e01" and fp8:
            raise ValueError("E01 takes BF16 / FP16 pages")
        work = torch.empty(q.numel()*s,device=q.device,dtype=torch.float32)
        self._state = dict(out=torch.empty_like(q),partial_o=work,partial_lse=work.new_empty(work.numel()//d),
                           num_splits=s,is_fp8=fp8)


# ================= 2. 逐 token 循环、完整草稿 XQA、因果 paged prefill =================
def loop(tag,a):
    def plan(x):
        op = (FlashInferBackend(tag=="tc") if tag in ("tc","fi") else
              TritonBackend() if tag=="triton" else Paged(tag))
        op.plan(x)
        return op,x
    calls = [plan(x) for x in steps(a)]
    def run():
        # 在计时窗外堆叠输出。逐 token 基线不用为布局转换付费。
        results = [op.run(x) for op,x in calls]
        return results[0] if a["q"].ndim==3 else results
    return run


def xqa(a):
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache
    # FlashInfer 0.7.4 jit/xqa.py 显式限制 TOKENS_PER_PAGE。禁止通过换页长来美化覆盖率。
    if a["page_size"] not in (16,32,64,128):
        raise NotImplementedError("FlashInfer XQA requires page size 16, 32, 64 or 128")
    q = a["q"]
    out = torch.empty_like(q)
    buf = torch.zeros(128<<20,dtype=torch.uint8,device=q.device)
    m = q.shape[1] if q.ndim==4 else 1
    # 草稿下三角按行打包为 32-bit，低半字是 bit 0..15。历史 KV 永远可见。
    mask = None if m==1 else torch.tensor([[(2<<i)-1,0] for i in range(m)],
                dtype=torch.uint16,device=q.device).repeat(len(q),1,1)
    def run():
        trtllm_batch_decode_with_kv_cache(q.reshape(-1,*q.shape[-2:]),(a["k_cache"],a["v_cache"]),buf,
            a["block_table"],a["kv_lens"],max(a["kv_lens_list"]),a["sm_scale"]*a["k_scale"],a["v_scale"],
            out=out,kv_layout="NHD",backend="xqa",q_len_per_req=m,mask=mask)
        return out
    return run


def prefill(a):
    import flashinfer
    q = a["q"].flatten(0,1)
    out = torch.empty_like(q)
    buf = torch.empty(128<<20,dtype=torch.uint8,device=q.device)
    op = flashinfer.BatchPrefillWithPagedKVCacheWrapper(buf,kv_layout="NHD",backend="fa2")
    qo = torch.arange(len(a["q"])+1,device=q.device,dtype=torch.int32)*a["q"].size(1)
    op.plan(qo,a["fi_indptr"],a["fi_indices"],a["fi_last_page_len"],a["h_q"],a["h_kv"],
            a["head_dim"],a["page_size"],causal=True,sm_scale=a["sm_scale"],q_data_type=q.dtype,
            kv_data_type=a["k_cache"].dtype)
    def run():
        op.run(q,(a["k_cache"],a["v_cache"]),out=out,k_scale=a["k_scale"],v_scale=a["v_scale"])
        return out.view_as(a["q"])
    return run


def bind(tag,a,splits=None):
    if tag in ("v0","e01") and a["page_size"]==1:
        raise NotImplementedError("requires page size 16 or 64")
    if tag=="xqa":
        return xqa(a)
    if tag=="prefill":
        return prefill(a)
    if tag in ("fi","tc","triton") or (a["q"].ndim==4 and tag in ("v0","v1","v2loop")):
        return loop(tag.removesuffix("loop"),a)
    op = Paged("v2" if tag.startswith("native") else tag,splits,{"native1":1,"native2":2}.get(tag,0))
    op.plan(a)
    return lambda: op.run(a)


def shapes():
    # (3) M=1 对照已属于 Qwen4 矩阵，复用同一次采样。
    for b,n,fp8 in product((1,4),(2048,32768,131072),(False,True)):
        yield ([n]*b,32,4,128,16,fp8,1)
    for b,h,n,p,fp8 in product((1,4),(8,16),(4096,32768,131072),(1,16,64),(False,True)):
        yield ([n]*b,h,h//8,256,p,fp8,1)
    for b,h,m,fp8 in product((1,4),(8,16),(2,4),(False,True)):
        yield ([32768]*b,h,h//8,256,16,fp8,m)
    for h,fp8 in product((8,32),(False,True)):
        yield ([64,1025,8192,131072],h,h//8,256 if h==8 else 128,16,fp8,1)
