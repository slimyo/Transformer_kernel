"""直接验证 torch.ops 的手动梯度和 paged decode，兼作小规模 sanitizer 输入。"""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from transformer_kernel import get_ops
from flash_check import inputs, reference
from bench.flashdecoding.correctness import make_paged_inputs, paged_gqa_decode_ref, CuteBackend, check_close


@torch.no_grad()
def flash():
    ops = get_ops()
    for causal in (True,False):
        xs,go = inputs(2,97,131,920)
        # 既检查尾块，又检查不满足 16 B 对齐要求的第一列。
        xs = [torch.nn.functional.pad(x,(1,0))[...,1:] for x in xs]
        ref = reference(xs,go,causal)
        out,l2 = ops.flash_fwd(*xs,causal)
        torch.testing.assert_close(out.float(),ref[0],atol=.02,rtol=0)
        torch.testing.assert_close(l2,ref[1],atol=.005,rtol=0)
        for fused in (False,True):
            grads = ops.flash_bwd(*xs,out,l2,go,causal,fused)
            for g,r in zip(grads,ref[2:]):
                assert float((g.float()-r).abs().max()/(r.abs().max()+.001)) < .05
    print("PASS torch.ops flash_fwd + flash_bwd, both masks and gradient routes")


def decode():
    for d in (128,256):
        for kv in ("same","fp8_e4m3"):
            args = make_paged_inputs([137,23],8,1,d,16,torch.bfloat16,kv_dtype=kv)
            be = CuteBackend("v2")
            assert be.op is get_ops("v0").paged_decode_fwd and be.fp8_op is get_ops("v0").paged_decode_fp8_fwd
            be.plan(args)
            assert check_close(be.run(args),paged_gqa_decode_ref(args),torch.bfloat16)["passed"]
    print("PASS torch.ops paged_decode D128/D256, same and E4M3")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("op",choices=("flash","decode"))
    which = ap.parse_args().op
    torch.backends.cuda.matmul.allow_tf32 = False
    assert get_ops() is get_ops("v2")
    try:
        get_ops("unavailable")
    except ValueError:
        pass
    else:
        raise AssertionError("unrecognized version accepted")
    (flash if which=="flash" else decode)()
