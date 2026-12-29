"""Qwen4 全注意力替换。每次进程仅选择一种路线，原有 GDN、MoE、归约和调度器原样运行。"""
import json
import os
from pathlib import Path


def install(module, route):
    # (1) 配置解析同时影响后端、页池和 indexer 构造。只关层上的布尔位会留下压缩池。
    if module.__name__.endswith(".config"):
        if route != "qsa":
            module.parse_qsa_profile = lambda config: None
        return

    import torch
    layer = module.Qwen4ExpAttentionDecoderLayer
    init, native = layer.__init__, layer.self_attention
    if route == "tk":
        from transformer_kernel import get_ops
        ops = get_ops()
    seen = set()

    def record(**row):
        key = tuple(row.items())
        if key in seen:
            return
        seen.add(key)
        log = Path(os.environ["TK_Q4_TRACE"]) / f"{os.getpid()}.jsonl"
        with log.open("a") as stream:
            print(json.dumps(dict(row, rank=torch.cuda.current_device())), file=stream)

    def construct(self, *args, **kwargs):
        init(self, *args, **kwargs)
        assert self.is_qsa == (route == "qsa")
        if route != "qsa":
            self.kv_fp4_quant = False
        assert (self.num_heads, self.num_kv_heads, self.head_dim) == (8, 1, 256)
        self._tk_work = {}

    def attention(self, positions, hidden_states, forward_batch):
        batch = forward_batch
        decode = batch.forward_mode.is_decode()
        n = hidden_states.shape[0]
        capture = torch.cuda.is_current_stream_capturing()
        # (2) 576 行是专用三轴探针。保留前后文本，中间 16×16 格复用同一时间坐标。
        # 四个进程采用完全相同的坐标。这个用例不含视觉编码器。
        grid = not decode and n == 576
        if grid:
            positions = positions.reshape(-1, n)[:1].expand(3, n).clone()
            t = torch.arange(256, device=positions.device)
            positions[0, 128:384] = 128
            positions[1, 128:384] = 128 + t // 16
            positions[2, 128:384] = 128 + t % 16
        pool = module.get_token_to_kv_pool()
        record(layer=self.layer_id, n=n, decode=decode, graph=capture, grid=grid,
               qsa=self.is_qsa, fp4_round_trip=self.kv_fp4_quant, axes=positions.ndim,
               pool=type(pool).__name__)
        if route != "tk":
            return native(self, positions, hidden_states, batch)

        # (3) 直接访问运行时按全局层号路由的 K/V。页号等于物理 token slot。
        k, v = pool.get_kv_buffer(self.layer_id)
        assert k.dtype == v.dtype == torch.bfloat16 and k.shape[1:] == (1, 256)
        x, _ = self.qkv_proj(hidden_states)
        loc = batch.out_cache_loc.contiguous()
        q = x.new_empty(n, 8, 256)
        gate = torch.empty_like(q)
        ops.fused_qk_rmsnorm_mrope_paged_kv_quant_append_out(
            x, self.q_norm.weight, self.k_norm.weight, positions.contiguous(),
            self.rotary_emb.cos_sin_cache, loc, k, v, q, gate, 8, True,
            self.q_norm.variance_epsilon, 1., True)
        if decode:
            # (4) 图重放时请求行与有效长度变化，禁止 .item() 固化它们。
            # 固定 S 后每个任务有 8×256 个 FP32 分子和 8 个 FP32 LSE。
            splits = 64
            if n not in self._tk_work:
                partial = x.new_empty(n * 8 * splits * 256, dtype=torch.float32)
                self._tk_work[n] = (torch.empty_like(q), partial,
                                    partial.new_empty(partial.numel() // 256))
            out, po, pl = self._tk_work[n]
            requests = module.get_req_to_token_pool().req_to_token
            table = requests.index_select(0, batch.req_pool_indices).int()
            ops.paged_decode_fwd(q, k.unsqueeze(1), v.unsqueeze(1), table,
                                 batch.seq_lens.int(), out, po, pl, 1 / 16, splits)
        else:
            # (5) 只接收单请求无前缀整段 Prefill。物理槽可能有洞，回读按逻辑顺序。
            if batch.batch_size != 1 or batch.extend_prefix_lens_cpu[0] != 0:
                raise ValueError("expected one fresh unchunked prompt")
            ks, vs = (buf.index_select(0, loc) for buf in (k, v))
            out = ops.flash_fwd(q[None], ks[None], vs[None], True)[0][0]
        gated = module.fused_sigmoid_mul(out.reshape(n, -1), gate.view(n, -1), inplace=True)
        return self.o_proj(gated)[0]

    layer.__init__ = construct
    layer.self_attention = attention
    # 观察实际 replay，不能仅用 capture 打印替代。每个进程只写第一次。
    replay = torch.cuda.CUDAGraph.replay

    def audited_replay(self):
        result = replay(self)
        record(replay=True)
        return result

    torch.cuda.CUDAGraph.replay = audited_replay
