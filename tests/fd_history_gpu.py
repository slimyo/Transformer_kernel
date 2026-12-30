"""由 scripts/fd_history.py check 启动。本进程只加载一个旧注册表。"""
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.flashdecoding.correctness import CuteBackend, make_paged_inputs, run_correctness_suite
from scripts.fd_history import library, plan, tile


class Historical(CuteBackend):
    def __init__(self, tag):
        # 不调用父类的构造器，它会先加载当前仓库的 libflash_cute.so。
        self.tag = tag
        ops = torch.ops.cute_flashdecoding
        self.op = ops.paged_decode_fwd
        self.fp8_op = getattr(ops, "paged_decode_fp8_fwd", None)
        if (self.fp8_op is not None) != (tag in ("e05b1", "e05b", "e06")):
            raise RuntimeError(f"{tag} 的注册项和版本不一致")

    def _choose_splits(self, B, H_kv, D, max_L, is_fp8=False):
        return plan(self.tag, B, H_kv, D, max_L, is_fp8)


@torch.no_grad()
def inspect_parts(backend, d, fp8, splits):
    """构造能手算每一段 O 和 LSE 的输入，验证两核之间的接口。"""
    step = tile(backend.tag, d, fp8)
    lens = [step + 1, 9 * step + 3]
    # 一组四个头，额外检查八个 warp 没有全部参与有效头计算的情况。
    a = make_paged_inputs(lens, 8, 2, d, 16, torch.bfloat16,
                          kv_dtype="fp8_e4m3" if fp8 else "same")
    a["q"].zero_()
    values = torch.full_like(a["v_cache"], float("nan"), dtype=torch.float32)
    for b, length in enumerate(lens):
        # 同一 tile 的 V 为 1,2,...,10，无效尾部保留 NaN。Q=0 使所有有效分数相等。
        i = torch.arange(length, device="cuda")
        pages = a["block_table"][b, i // 16].long()
        values[pages, i % 16] = (i // step + 1).float()[:, None, None]
    a["v_cache"] = values.to(a["v_cache"].dtype)
    scale = a["v_scale"] = 0.25 if fp8 else 1.0
    po = torch.full((2, 8, splits, d), math.nan, device="cuda", dtype=torch.float32)
    z = torch.full_like(po[..., 0].contiguous(), math.nan)
    backend._state = dict(num_splits=splits, is_fp8=fp8, partial_o=po, partial_lse=z,
                          out=torch.full_like(a["q"], math.nan))
    out = backend.run(a)
    logarithm = math.log if backend.tag in ("e01", "e02") else math.log2
    for b, length in enumerate(lens):
        vals = [i // step + 1 for i in range(length)]
        expected = torch.full_like(out[b], sum(vals) / length * scale)
        torch.testing.assert_close(out[b], expected, rtol=0, atol=0)
        if splits == 1 and backend.tag not in ("e01", "e02"):
            continue  # E03 起，单段直接写最终 O，无需经过工作区。
        width = math.ceil(math.ceil(length / step) / splits) * step
        for s in range(splits):
            part = vals[s*width:(s+1)*width]
            if not part:
                if not torch.isneginf(z[b, :, s]).all().item():
                    raise AssertionError("空段需要 -inf 标记")
                continue
            for actual, value in ((z[b, :, s], logarithm(len(part))),
                                  (po[b, :, s], sum(part) / len(part))):
                torch.testing.assert_close(actual, torch.full_like(actual, value), rtol=1e-5, atol=1e-5)


def main(tag):
    if torch.cuda.get_device_capability() != (12, 0):
        raise SystemExit("本次原版构建目标为 sm_120")
    torch.ops.load_library(str(library(tag)))
    backend = Historical(tag)
    formats = ["same"] if backend.fp8_op is None else ["same", "fp8_e4m3"]
    for fmt in formats:
        results = run_correctness_suite(tag, lambda: backend, kv_dtype=fmt, check_cuda_graph=True)
        if not results["passed"]:
            raise AssertionError((tag, fmt, [c for c in results["cases"] if not c["passed"]]))
        for d in (128, 256):
            for splits in (1, 5):
                inspect_parts(backend, d, fmt == "fp8_e4m3", splits)
        print(f"PASS  {tag} {fmt} {len(results['cases'])} reference, graph, compile, 4 analytic cases",
              flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
