"""Prove the low-peak paged-input generator preserves the archived benchmark bytes."""
from pathlib import Path
import runpy
import torch

root = Path(__file__).resolve().parents[1]
generator = "bench/flashdecoding/correctness.py"
old = runpy.run_path(str(root / "tests/fixtures/20261227" / generator))["make_paged_inputs"]
new = runpy.run_path(str(root / generator))["make_paged_inputs"]
count = 0
for dtype in (torch.bfloat16, torch.float16):
    for kv in ("same", "fp8_e4m3"):
        for page, dim, gain in ((16, 128, 1.), (64, 256, 0.), (16, 256, 8.)):
            args = ([1, 17, 130, 2053], 32, 4, dim, page, dtype, kv)
            before, after = [fn(*args, qk_scale=gain, v_scale_mag=gain) for fn in (old, new)]
            assert before.keys() == after.keys()
            for name, x in before.items():
                y = after[name]
                if isinstance(x, torch.Tensor):
                    assert (x.shape, x.dtype, x.stride()) == (y.shape, y.dtype, y.stride()), name
                    assert torch.equal(x.view(torch.uint8), y.view(torch.uint8)), name
                else:
                    assert x == y, name
            count += 1
print(f"PASS {count} byte-identical paged inputs including cache bytes, scales and page tables")
