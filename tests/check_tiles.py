"""Small racecheck target. Each tile buffer is reused at least twice."""
from flash_check import inputs, reference, evaluate
import torch

torch.backends.cuda.matmul.allow_tf32 = False
for causal in (False, True):
    xs,g = inputs(1,197,259,817)
    evaluate(xs,g,causal,reference(xs,g,causal))
print("PASS shared-memory reuse and tails")
