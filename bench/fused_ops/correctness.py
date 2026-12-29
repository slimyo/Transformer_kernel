"""Qwen4 前处理 v0 的独立 FP32 参考与数据构造。

X[T,W] 的相邻两行之间可有间隙，Q/Gate 每头交错。输出 Q/Gate[T,Hq,D]，
K/V 直接追加到 [P,S,Hkv,D]。用完整页池比较，包含未写槽和边界哨兵。
FP8 比较实际字节，普通浮点沿用项目的 BF16/FP16 旋转容差。
"""
from itertools import product
import torch


# ================= 输入：独立生成物理槽、三条位置轴和 QKV 跨行视图 =================
def inputs(n, hq, hk, d, gate, axes, dtype, fp8, seed, *, device="cuda", pad=True, round_norm=True):
    rng = torch.Generator(device=device).manual_seed(seed)
    def rand(*shape):
        return torch.randn(*shape, generator=rng, device=device)
    width = (hq*(1+int(gate))+2*hk)*d
    # 前后哨兵列让起始地址不对齐。整行拷贝或按紧排 W 算下一行都会出错。
    x = rand(n,width+9).to(dtype)[:, 1:1+width]
    weight_type = dtype if gate else torch.float32
    wq, wk = [(rand(d)*.25).to(weight_type) for _ in range(2)]
    pos = torch.randint(0, 4096, (3,n) if axes else (n,), device=device, generator=rng,
                        dtype=torch.int64 if axes else torch.int32)
    f = torch.arange(32, device=device, dtype=torch.float32)
    phase = torch.outer(torch.arange(4096, device=device), 1 / (10_000_000 ** (f/32)))
    table = torch.cat((phase.cos(),phase.sin()), -1)
    pages = (n+15)//16 + 2
    slots = torch.randperm(pages*16, device=device, generator=rng)[:n].to(torch.int32 if axes else torch.int64)
    if pad and n:
        slots[::5] = -1
        if n > 2:
            slots[2] = -9
    cache_type = torch.float8_e4m3fn if fp8 else dtype
    pools = [torch.full((pages,16,hk,d), value, device=device).to(cache_type) for value in (13.,-7.)]
    return (x,wq,wk,pos,table,slots,*pools,hq,gate,1e-6,1.0 if gate else 0.,round_norm,.017,.009)


# ================= FP32 oracle：显式拆头、归一化、NeoX 旋转和写页 =================
def reference(x,wq,wk,pos,table,slots,k_pool,v_pool,hq,gate,eps,shift,round_norm,ks,vs):
    n, hk, d = x.size(0), k_pool.size(-2), k_pool.size(-1)
    qg,k,v = x.split((hq*(1+int(gate))*d,hk*d,hk*d), dim=-1)
    qg = qg.reshape(n,hq,(1+int(gate))*d)
    q, g = qg[...,:d], qg[...,d:] if gate else x.new_empty(n,0,d)

    # (1) FP32 参考使用框架的 mean，独立于 CTA 的共享内存归约树。
    def norm(a, w):
        y = a.float()
        z = y * torch.rsqrt(y.square().mean(-1,keepdim=True)+eps) * (w.float()+shift)
        return z.to(x.dtype).float() if round_norm else z

    # (2) 用三个独立的切片表达 [11,11,10]，避免重复 CUDA 的取余实现。
    cos,sin = table[pos.long()].chunk(2,dim=-1)
    def select(a):
        if pos.ndim == 1:
            return a[:,None,:]
        r = a[0].clone()
        r[:,1:33:3] = a[1,:,1:33:3]
        r[:,2:30:3] = a[2,:,2:30:3]
        return r[:,None,:]
    c,s = select(cos),select(sin)
    def rotate(a):
        lo,hi = a[...,:32], a[...,32:64]
        return torch.cat((lo*c-hi*s, hi*c+lo*s, a[...,64:]),dim=-1).to(x.dtype)
    qo = rotate(norm(q,wq))
    ko = rotate(norm(k.reshape(n,hk,d),wk))

    # (3) KV 分别量化。用 uint8 做索引写回，使 FP8 的符号位与饱和值也参与核对。
    def scatter(pool, a, scale):
        result = pool.clone()
        view = result.view(-1,hk,d)
        mask = (slots>=0) & (slots<view.size(0))
        values = a[mask]
        if pool.dtype == torch.float8_e4m3fn:
            values = (values.float()/scale).clamp(-448,448).to(pool.dtype).view(torch.uint8)
            view = view.view(torch.uint8)
        view[slots[mask].long()] = values
        return result
    return qo,g.clone(),scatter(k_pool,ko,ks),scatter(v_pool,v.reshape(n,hk,d),vs)


def verify(args, outputs, ref):
    q,gate = outputs
    k,v = args[6:8]
    tol = .02 if q.dtype == torch.bfloat16 else .002
    errors = []
    for i, (got,want) in enumerate(zip((q,gate,k,v),ref)):
        assert got.dtype == want.dtype and got.shape == want.shape
        if i in (1,3) or got.dtype == torch.float8_e4m3fn:
            torch.testing.assert_close(got.view(torch.uint8),want.view(torch.uint8),atol=0,rtol=0)
        else:
            torch.testing.assert_close(got,want,atol=tol,rtol=tol)
        errors.append(float((got.float()-want.float()).abs().max()) if got.numel() else 0.)
    # 浮点容差只用于数学输出。未命中的 K 槽连一个 bit 都不能变化。
    if k.dtype != torch.float8_e4m3fn:
        flat = k.flatten(0,-3)
        untouched = torch.ones(len(flat), device=k.device, dtype=torch.bool)
        slots = args[5].long()
        untouched[slots[(slots>=0) & (slots<len(flat))]] = False
        assert torch.equal(flat[untouched].view(torch.uint8),ref[2].flatten(0,-3)[untouched].view(torch.uint8))
    return dict(passed=True, max_abs=errors, tol=tol)


def matrix():
    return product(((16,2),(8,1)), (256,128), (True,False), (True,False),
                   (torch.bfloat16,torch.float16), (False,True))
