"""FP32 chunked oracle, negative tests and full BF16 input / output checks."""
import argparse
import json
from math import log2, e
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.flashattention import flash_cute as fc


def inputs(b, nq, nk, seed, gain=1.):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    def alloc(n, scale=1.):
        buf = torch.full((b*n*64 + 8192,), float("nan"), dtype=torch.bfloat16, device="cuda")
        view = buf[:b*n*64].view(b,n,64)
        view.copy_(torch.randn(view.shape, generator=rng, device="cuda") * scale)
        return view.requires_grad_()
    return (alloc(nq, gain), alloc(nk), alloc(nk)), alloc(nq).detach()


@torch.no_grad()
def reference(xs, go, causal):
    """Chunk queries only. Each FP32 row sees the full allowed key range."""
    q,k,v = [x.float() for x in xs]
    go = go.float()
    out,dq,dk,dv = [torch.zeros_like(t) for t in (q,q,k,v)]
    lse = torch.empty(q.shape[:2], device=q.device)
    key = torch.arange(k.size(1), device=q.device)
    for i in range(0, q.size(1), 512):
        rows = slice(i, i+512)
        qi, g = q[:,rows], go[:,rows]
        score = (qi @ k.mT) * 0.125
        if causal:
            idx = torch.arange(i,i+qi.size(1), device=q.device)
            score.masked_fill_(key[None,:] > idx[:,None], -torch.inf)
        p = score.softmax(-1)
        out[:,rows] = p @ v
        lse[:,rows] = score.logsumexp(-1) * log2(e)
        dp = g @ v.mT
        ds = p * (dp - (dp*p).sum(-1, keepdim=True)) * 0.125
        dq[:,rows] = ds @ k
        dk += ds.mT @ qi
        dv += p.mT @ g
    return out,lse,dq,dk,dv


def evaluate(xs, g, causal, ref, name="cpp", ops=None, gain=1.):
    if name == "cpp":
        actual, logs = fc.flash_fwd_cute(*xs, causal)
        out = fc.flash_attn_func(*xs, causal)
        assert torch.equal(out, actual)
    else:
        out = ops(*xs, causal)
        logs = None
    grads = torch.autograd.grad(out, xs, g)
    assert out.shape == ref[0].shape and out.dtype == torch.bfloat16
    assert all(a.dtype == x.dtype and a.shape == x.shape for a,x in zip(grads,xs))
    if logs is not None:
        assert logs.shape == ref[1].shape and logs.dtype == torch.float32
    def err(a,b):
        return float((a.detach().float()-b).abs().amax())
    stats = dict(o_abs=err(out,ref[0]), lse2_abs=None if logs is None else err(logs,ref[1]),
                 grad_rel=[err(a,b)/(float(b.abs().amax()) + 1e-3) for a,b in zip(grads,ref[2:])])
    lim = .1 if gain > 1 else .05
    if not (stats["o_abs"] <= .02 and (logs is None or stats["lse2_abs"] <= .005)
            and all(x < lim for x in stats["grad_rel"])):
        raise AssertionError((name, xs[0].shape, xs[1].shape, causal, stats))
    stats["pass"] = True
    return stats


def suite(*, fused=False):
    fc.use_cute_bwd(fused=fused)
    torch.backends.cuda.matmul.allow_tf32 = False
    shapes = [(1,1,1),(1,1,128),(1,64,1),(1,17,5),(1,63,65),(1,64,64),
              (2,64,128),(2,129,130),(2,130,257),(1,200,80),(1,70,300),
              (1,512,512),(3,64,1000),(1,2049,2047)]
    records = []
    for c in (False,True):
        for b,n,m,gain in [(*s,1.) for s in shapes] + [(1,64,200,0.),(1,100,300,8.)]:
            seed = 1700 + len(records)
            xs,g = inputs(b,n,m,seed,gain)
            ref = reference(xs,g,c)
            stats = evaluate(xs,g,c,ref,gain=gain)
            records.append(dict(shape=[b,n,m], causal=c, gain=gain, seed=seed, **stats))
    xs,g = inputs(1,65,67,302)
    q,k,v = xs
    bad = (q.float(), q[...,:32], q[:,:0], q.transpose(0,1),
           q[0])
    for t in bad:
        try:
            fc.flash_fwd_cute(t,k,v)
        except ValueError:
            continue
        raise AssertionError("expected input rejection")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.default_stream())
    with torch.cuda.stream(stream):
        xs_side,g_side = inputs(1,65,67,303)
        evaluate(xs_side,g_side,True,reference(xs_side,g_side,True))
    stream.synchronize()
    # A separate autograd oracle protects against copying the same derivative bug.
    z = [t.detach().float().requires_grad_() for t in xs]
    s = z[0] @ z[1].mT / 8
    o = s.masked_fill(torch.ones_like(s,dtype=torch.bool).triu(1),-torch.inf).softmax(-1) @ z[2]
    for a,b in zip(torch.autograd.grad(o,z,g.float()), reference(xs,g,True)[2:]):
        torch.testing.assert_close(a,b,rtol=1e-4,atol=2e-5)
    return {"cases":records, "bad_inputs_rejected":len(bad), "side_stream":True, "oracle_autograd":True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    doc = suite()
    if args.out:
        with args.out.open("x") as f:
            json.dump(doc,f,indent=2,allow_nan=False)
    print("PASS",len(doc["cases"]),"shapes/masks, 5 rejections, side stream and FP32 autograd")
