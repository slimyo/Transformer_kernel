"""Small sanitizer target. Reuse each tile buffer, including the Q and dS aliases."""
from flash_check import fc, inputs, reference, evaluate
import torch

torch.backends.cuda.matmul.allow_tf32 = False
for fused in (False, True):
    fc.use_cute_bwd(fused=fused)
    for opts in ({}, dict(alias_q=True), dict(stages=1), dict(stages=3)):
        fc.set_fwd_config(**opts)
        for causal in (False, True):
            xs,g = inputs(1,197,259,817)
            evaluate(xs,g,causal,reference(xs,g,causal))
print("PASS shared-memory reuse and tails")
