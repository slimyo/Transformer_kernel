"""10 层注意力子系统 + 独立 MTP 草稿层。TP2 只取 rank 0，不模拟另一个 rank 的归约。"""
from dataclasses import replace

import torch
import torch.nn.functional as F
from transformer_kernel import get_ops
from bench.qwen4 import paged, prefill

BF, FP8 = torch.bfloat16, torch.float8_e4m3fn


def norm(x, weight):
    f = x.float()
    return (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + 1e-6)
            * (weight.float() + 1)).to(x.dtype)


def read_streams(hidden, layer):
    # (1) 该检查点用四路 HC 取代了普通 input_layernorm。每路独立在 2048 维上归一化。
    # 对极长输入分行块处理，避免同时保留整个 [128K,8192] 的多个 FP32 临时张量。
    def block(x):
        y = norm(x, layer.norm.view(4, 2048)).flatten(1)
        low = F.silu(F.linear(y, layer.down.to(x.dtype)) / 4)
        mix = F.linear(low, layer.up.to(x.dtype)).sigmoid()
        a = (mix * y).view(-1, 4, 2048).mean(1)
        inject = 2 * torch.sigmoid(F.linear(y, layer.inject.to(x.dtype)) / 4)
        return a, inject
    if len(hidden) <= 8192:
        return block(hidden)
    parts = [block(part) for part in hidden.split(8192)]
    return tuple(torch.cat(group) for group in zip(*parts))


def write_streams(hidden, o, inject):
    if len(o) <= 8192:
        return hidden + o[:, None] * inject[:, :, None]
    out = o.new_empty(len(o), 4, 2048)
    for i in range(0, len(o), 8192):
        r = slice(i, i + 8192)
        torch.addcmul(hidden[r], o[r, None], inject[r, :, None], out=out[r])
    return out


def separated(x, layer, h, pos, table):
    """未融合公式，同时支持逐层 FP32 和分离 BF16。保留 NeoX 旋转前舍入。"""
    qg, k, v = x.split((512 * h, 32 * h, 32 * h), -1)
    q, gate = qg.view(len(x), h, 512).chunk(2, -1)
    angles = table[pos.long()].float()
    if pos.ndim == 2:
        # 32 对频率在 T/H/W 之间交错分配。cos 和 sin 分别应用同样的选择。
        angles = angles.view(3, len(x), 2, 32)
        chosen = angles[0].clone()
        chosen[..., 1::3] = angles[1, ..., 1::3]
        chosen[..., 2::3] = angles[2, ..., 2::3]
        angles = chosen.flatten(1)
    c, s = angles[:, None].chunk(2, -1)

    def rope(t, w):
        y = norm(t, w).float()
        a, b = y[..., :32], y[..., 32:64]
        return torch.cat((a*c-b*s, b*c+a*s, y[..., 64:]), -1).to(x.dtype)
    return rope(q, layer.wq), rope(k.view(len(x), -1, 256), layer.wk), v.view(len(x), -1, 256), gate


class Case:
    def __init__(self, weights, tp, rows, fp8=False, grid=False, batch=1, page=16,
                 prefix=None, seed=229):
        self.weights, self.rows, self.batch, self.page = weights, rows, batch, page
        self.h, self.hk = 16 // tp, 2 // tp
        self.history = prefix.rows if prefix else 0
        self.fp8 = fp8
        n, length = batch * rows, self.history + rows
        self.pitch = (length + page - 1) // page * page
        rng = torch.Generator(device="cuda").manual_seed(seed + length)
        x = torch.randn(n, 2048, device="cuda", dtype=BF, generator=rng)
        self.hidden = x[:, None].expand(-1, 4, -1)
        # FP8 Prefill 中，BF16 投影会把接近 E4M3 中点的值提前舍入到中点。
        # 输入和矩阵仍是 BF16。保留投影的 FP32 累加结果，再一次转成 FP16 交给三个栈。
        self.wide_projection = fp8 and not self.history
        if self.wide_projection:
            self.weights = [replace(w, wq=w.wq.float(), wk=w.wk.float()) for w in weights]
        self.q = x.new_empty(n, self.h, 256, dtype=torch.float16 if self.wide_projection else BF)
        self.gate = torch.empty_like(self.q)
        self.axis = torch.arange(32, device=x.device, dtype=torch.int32) % 3
        freq = 1e7 ** (-torch.arange(32, device=x.device).float() / 32)
        phase = torch.outer(torch.arange(length, device=x.device).float(), freq)
        self.table = torch.cat((phase.cos(), phase.sin()), -1).to(BF)
        self.pos = torch.arange(self.history, length, device=x.device).repeat(batch)
        if grid:
            idx = self.pos
            self.pos = torch.stack((idx // 1024, idx // 32 % 32, idx % 32))
        self.slots = (torch.arange(batch, device=x.device)[:, None] * self.pitch +
                      torch.arange(self.history, length, device=x.device)).flatten()
        self.pools = []
        for i in range(len(weights)):
            pool = tuple(torch.empty(batch * self.pitch // page, page, self.hk, 256,
                                     device=x.device, dtype=FP8 if fp8 else BF) for _ in range(2))
            if prefix:
                assert self.hk == prefix.hk and prefix.fp8 == fp8 and prefix.batch == 1
                for dest, src in zip(pool, prefix.pools[i]):
                    # 同一个已完成的真实 prompt 分配给 B 个请求，每个请求有独立的新槽。
                    dest.view(batch, self.pitch, self.hk, 256)[:, :self.history].copy_(
                        src.flatten(0, 1)[:self.history])
            self.pools.append(pool)

    def executor(self, tag):
        if tag == "fp32":
            return None
        if self.history:
            return paged.plan(self, tag)
        return prefill.plan(tag, self.rows, self.h, self.hk, 256, BF)

    def prepare(self, tag, layer, x, pools):
        k, v = pools
        if tag == "v2":
            get_ops().fused_qk_rmsnorm_mrope_paged_kv_quant_append_out(
                x, layer.wq, layer.wk, self.pos, self.table, self.slots, k, v,
                self.q, self.gate, self.h, True, 1e-6, 1., True)
            return self.q, self.gate
        if tag in ("sdpa", "triton"):
            q, ko, vo, gate = separated(x, layer, self.h, self.pos, self.table)
            for buf, data in zip(pools, (ko, vo)):
                if self.fp8:
                    data = data.float().clamp(-448, 448).to(FP8)
                buf.flatten(0, 1).view(torch.uint8).index_copy_(
                    0, self.slots, data.contiguous().view(torch.uint8))
            return q, gate
        from sglang.kernels.ops.attention.fused_qk_rmsnorm_rope_gate import fused_qk_gemma_rmsnorm_rope_gate
        qg, ki, vi = x.split((self.h*512, self.hk*256, self.hk*256), dim=-1)
        q, ko, gate = fused_qk_gemma_rmsnorm_rope_gate(
            qg, ki, layer.wq, layer.wk, self.table, self.pos, 1e-6, self.h, self.hk, 256,
            64, True, self.axis if self.pos.ndim == 2 else None)
        torch.ops.transformer_kernel.append_cache(ko, vi, self.slots, k, v, 1., 1.)
        return q.view_as(self.q), gate.view_as(self.q)

    def oracle(self, layer, x, pools):
        # 对选定的历史条件作独立 FP32 递推。重算新增 K/V，不能读取上一条路径的新增槽。
        q, k, v, gate = separated(x, layer, self.h, self.pos, self.table)
        if self.fp8:
            k, v = [a.clamp(-448, 448).to(FP8).float() for a in (k, v)]
        outputs = []
        for b in range(self.batch):
            r = slice(b * self.rows, (b + 1) * self.rows)
            kv = [a[r] for a in (k, v)]
            if self.history:
                kv = [torch.cat([pool.view(self.batch, self.pitch, self.hk, 256)
                                 [b, :self.history].float(), cur]) for pool, cur in zip(pools, kv)]
            outputs.append(prefill.oracle(q[r], *kv)[0])
        return torch.cat(outputs), gate

    def layer(self, x, i, tag, attention, mark=None):
        """同一时间轴中标记 Gate + HC、两次投影、准备与 Attention。总时间另测。"""
        w, pools = self.weights[i], self.pools[i]
        a, inject = read_streams(x, w)
        if mark:
            mark("hc_gate")
        if self.wide_projection and tag != "fp32":
            packed = torch.mm(a, w.qkv.T, out_dtype=torch.float32).half()
        else:
            packed = F.linear(a, w.qkv.to(x.dtype))
        if mark:
            mark("qkv")
        if tag == "fp32":
            out, gate = self.oracle(w, packed, pools)
        else:
            q, gate = self.prepare(tag, w, packed, pools)
            del packed
            # 预填充仍用 BF16 Attention 和输出投影，显式转换也计入前处理时间。
            if self.wide_projection:
                q, gate = q.to(BF), gate.to(BF)
            if mark:
                mark("prep")
            if self.history:
                out = attention(q, *pools)
            else:
                # FA 接受密集 BF16。首次顺序填页是零拷贝视图。FP8 路线计入回读转换。
                kv = [buf.flatten(0, 1)[:self.rows].to(BF) for buf in pools]
                out = attention(q, *kv)
            if mark:
                mark("attention")
        gated = (out * gate.sigmoid()).flatten(1)
        if mark:
            mark("hc_gate")
        o = F.linear(gated, w.out.to(x.dtype))
        if mark:
            mark("o")
        y = write_streams(x, o, inject)
        if mark:
            mark("hc_gate")
        return y

    def run(self, tag, attention, mark=None):
        x = self.hidden.float() if tag == "fp32" else self.hidden
        for i in range(10):
            x = self.layer(x, i, tag, attention, mark)
        return x
