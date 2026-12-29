"""DSL-compatible signatures, compiled tile choices, reusable runner and gradient routing."""
import argparse
import inspect
import sys
import itertools
import torch
from flash_check import fc, inputs, reference, evaluate
from src.flashattention.dsl import flash_attn_autograd as dsl


def suite():
    for name in ("make_fwd_runner", "flash_fwd_cute", "flash_attn_func", "set_fwd_config",
                 "set_backward_impl", "use_cute_bwd", "use_torch_bwd", "use_reference_bwd"):
        assert inspect.signature(getattr(fc,name)) == inspect.signature(getattr(dsl,name)), name
    torch.backends.cuda.matmul.allow_tf32 = False
    xs, g = inputs(2,197,259,116)
    q,k,v = xs
    fc.set_fwd_config()
    cases = [dict(bq=bq,bk=bk,stages=s) for bq,bk,s in (
        (32,32,2), (64,32,2), (64,64,2), (128,64,2), (128,128,2),
        (64,64,1), (64,64,3), (128,64,3))]
    cases += [dict(use_swizzle=False), dict(reverse_blocks=False),
              dict(ilp_reduce=True,lazy_rescale=True,alias_q=True,smem_slack=0)]
    for causal in (False, True):
        ref = reference(xs,g,causal)
        for opts in cases:
            fc.set_fwd_config(**opts)
            run, o, z = fc.make_fwd_runner(*xs,is_causal=causal)
            fc.set_fwd_config()
            for _ in range(2):
                o.fill_(float("nan"))
                z.fill_(float("nan"))
                run()
                torch.testing.assert_close(o.float(),ref[0],atol=.02,rtol=0)
                torch.testing.assert_close(z,ref[1],atol=.005,rtol=0)

    # 不连续 Q、错位 K 和不连续 dO。保留真实梯度路径，确保整理视图没有断开 autograd。
    q = q.transpose(1,2).contiguous().transpose(1,2).detach().requires_grad_()
    buf = k.new_empty(k.numel()+1)
    k = buf[1:].view_as(k).copy_(k.detach()).requires_grad_()
    g = g.transpose(1,2).contiguous().transpose(1,2)
    assert not q.is_contiguous() and not g.is_contiguous() and k.data_ptr()%16
    xs = q,k,v
    o,z = fc.flash_fwd_cute(*xs,is_causal=True)
    ref = reference(xs,g,True)
    for fused, backward in enumerate((fc.flash_bwd_cute,fc.flash_bwd_cute_fused)):
        fc.use_cute_bwd(fused=bool(fused))
        evaluate(xs,g,True,ref)
        for need in itertools.product((False,True), repeat=3):
            direct = backward(*xs,o,z,g,is_causal=True,need=need)
            assert tuple(t is not None for t in direct) == need
            selected = [x.detach().requires_grad_(n) for x,n in zip(xs,need)]
            y = fc.flash_attn_func(*selected, causal=True)
            assert y.requires_grad == any(need)
            if any(need):
                y.backward(g)
            for t,actual,want in zip(selected,direct,ref[2:]):
                if actual is None:
                    assert t.grad is None
                else:
                    for grad in (actual, t.grad):
                        assert (grad.float()-want).abs().max()/(want.abs().max()+.001) < .05

    fc.use_torch_bwd()
    evaluate(xs,g,True,ref)
    fc.use_cute_bwd(fused=True)
    for causal in (True,False):
        x,go = inputs(1,70,300,927)
        evaluate(x,go,causal,reference(x,go,causal))
    fc.use_cute_bwd()
    print("PASS DSL API, 22 tile/mask combinations, view copies, runner reuse, 16 need/route cases")


def compare_dsl():
    # DSL 内部使用同目录的绝对导入，只有显式要求 JIT 对拍才将该目录加入搜索路径。
    sys.path.insert(0, str(fc.ROOT/"src/flashattention/dsl"))
    dsl.set_fwd_config()
    fc.set_fwd_config()
    xs,go = inputs(2,197,259,578)
    for causal in (True,False):
        ref = reference(xs,go,causal)
        o,z = fc.flash_fwd_cute(*xs,causal)
        other,l = dsl.flash_fwd_cute(*xs,causal)
        torch.testing.assert_close(o,other,atol=.02,rtol=0)
        torch.testing.assert_close(z,l,atol=.005,rtol=0)
        for fused in (False,True):
            fc.use_cute_bwd(fused)
            dsl.use_cute_bwd(fused)
            evaluate(xs,go,causal,ref)
            evaluate(xs,go,causal,ref,"dsl",dsl.flash_attn_func)
            a,b = [torch.autograd.grad(op(*xs,causal),xs,go)
                   for op in (fc.flash_attn_func,dsl.flash_attn_func)]
            diff = [float((x.float()-y.float()).abs().max()) for x,y in zip(a,b)]
            assert all(d/(float(r.abs().max())+.001) < .05 for d,r in zip(diff,ref[2:]))
            print("PASS DSL",dict(causal=causal, fused=fused, grad_max_abs=diff))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dsl",action="store_true",help="also JIT and compare the DSL kernels")
    args = parser.parse_args()
    suite()
    if args.dsl:
        compare_dsl()
