"""短前缀仍走完整 10+1 层。无模型时只允许显式合成权重做结构检查。"""
import argparse
from pathlib import Path
import sys

import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.qwen4.weights import load
from bench.qwen4.tier1 import run_family
from bench.qwen4.chain import Case


def verify_split(full, shard):
    for a, b in zip(full, shard):
        q, k, v = a.qkv.split([8192, 512, 512])
        expected = torch.cat([q[:4096], k[:256], v[:256]])
        assert torch.equal(expected, b.qkv)
        assert torch.equal(a.out[:, :2048], b.out)
        assert torch.equal(a.norm, b.norm)


def verify_causality(weights):
    # 第一行不允许读到第二行的 K/V。改变后一个草稿的所有输入，检查首行逐位不变。
    for fp8 in (False, True):
        prefix = Case(weights, 2, 32, fp8)
        prefix.run("v2", prefix.executor("v2"))
        target = Case(weights, 2, 2, fp8, batch=4, prefix=prefix)
        plan = target.executor("v2")
        before = target.run("v2", plan)
        target.hidden = target.hidden.contiguous()
        target.hidden[1::2].neg_()
        after = target.run("v2", plan)
        assert torch.equal(before[::2], after[::2])
        assert not torch.equal(before[1::2], after[1::2])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic-weights", action="store_true")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    # 三栈共用 BF16 投影，禁止 GEMM 在中间归约处提前截到 BF16。
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.cuda.set_stream(torch.cuda.Stream())
    rows = []
    for tp in (1, 2):
        weights, info = load(tp, args.synthetic_weights)
        assert info["synthetic"] == args.synthetic_weights
        if tp == 1:
            full, first = weights, info
        else:
            assert first == info
            verify_split(full, weights)
            verify_causality(weights)
        run_family(tp, 128, tp == 2, weights, rows.append, check_only=True)
    assert len(rows) == 18
    assert {row["stage"] for row in rows} == {"A", "B", "C"}
    print("QWEN4 PASS", len(rows), "synthetic" if args.synthetic_weights else "real")


if __name__ == "__main__":
    main()
