"""只打开 110 个 BF16 张量。权重清单包含完整张量摘要，先验形再沿头切片。"""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import torch

LAYERS = tuple(range(3, 40, 4)) + ("mtp",)
SHAPES = {"hc_norm": (8192,), "input_mix_weight_down": (256, 8192),
          "input_mix_weight_up": (8192, 256), "block_inject_weight": (4, 8192),
          "q_proj": (8192, 2048),
          "k_proj": (512, 2048), "v_proj": (512, 2048),
          "q_norm": (256,), "k_norm": (256,), "o_proj": (2048, 4096)}


@dataclass
class Layer:
    norm: torch.Tensor
    down: torch.Tensor
    up: torch.Tensor
    inject: torch.Tensor
    qkv: torch.Tensor
    wq: torch.Tensor
    wk: torch.Tensor
    out: torch.Tensor


def load(tp=2, synthetic=False, device="cuda"):
    if tp not in (1, 2):
        raise ValueError("tp must be 1 or 2")
    if not synthetic:
        from safetensors import safe_open
        root = Path(os.environ["QWEN4_MODEL_PATH"])
        index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    gen = torch.Generator().manual_seed(427)
    layers, hashes = [], {}
    for layer in LAYERS:
        prefix = "mtp.layers.0" if layer == "mtp" else f"model.language_model.layers.{layer}"
        items = {}
        for name, shape in SHAPES.items():
            branch = "self_attn" if name.endswith(("_proj", "_norm")) and name != "hc_norm" else "attn_hyper_connection"
            path = f"{branch}.{name}"
            key = f"{prefix}.{path}.weight"
            if synthetic:
                tensor = torch.randn(shape, generator=gen).mul_(.02).bfloat16()
            else:
                with safe_open(root / index[key], framework="pt", device="cpu") as f:
                    tensor = f.get_tensor(key)
            assert tensor.shape == shape and tensor.dtype == torch.bfloat16, (key, tensor.shape, tensor.dtype)
            hashes[key] = hashlib.sha256(tensor.view(torch.uint8).numpy()).hexdigest()
            # Q 的最小分片单位是相邻 512 行，不能把前 4096 行当成所有头的 Q。
            if name == "o_proj":
                tensor = tensor[:, :shape[1] // tp]
            elif name.endswith("_proj"):
                tensor = tensor[:shape[0] // tp]
            items[name] = tensor.contiguous().to(device)
        qkv = torch.cat([items[key + "_proj"] for key in "qkv"])
        layers.append(Layer(items["hc_norm"], items["input_mix_weight_down"],
                            items["input_mix_weight_up"], items["block_inject_weight"],
                            qkv, items["q_norm"],
                            items["k_norm"], items["o_proj"]))
    assert len(hashes) == 110
    return layers, dict(synthetic=synthetic, sha256=hashes)
