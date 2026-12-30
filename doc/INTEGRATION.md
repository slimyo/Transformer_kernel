# 从三算子走到 Qwen4 · 注意力替换了哪一段

[全书](START.md) · [M4 原表](M4.md) · [权重清单](../records/qwen4/weights.json)

![十层子系统中的一次注意力更新](images/model.svg)

## 先跟一层，再决定能否乘十

[chain.py · L154–166](../bench/qwen4/chain.py#L154-L166)

```python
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
```

read_streams 从四路状态产生投影输入和回注信息。投影产生交错的 Q/Gate 及 K/V。wide_projection 分支的转换也影响误差路径。进入 prepare 后，Q 和 Gate 作为后续张量留下，K/V 写到本层独立的池。

[chain.py · L172–188](../bench/qwen4/chain.py#L172-L188)

```python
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
```

有历史时，查询从页池读取。首次连续填页时可以从前 rows 个槽取 KV；FP8 回读转换计入窗口。注意力之后还有 sigmoid 门控、输出投影与状态更新。后一层消费前一层的结果。计时区间变长，误差也能传播。

## 十层加独立草稿层

| 任务 | L 的含义与调用 | 对各点最快工业栈的观测 |
|---|---|---|
| A | 首次因果 Prefill，融合写入后走 FA | 用时较短 0/16 |
| B | 历史 L 后追加一行，走 FD | Graph 较短 12/16 |
| C | 历史 L 后验证两行，第二行可多看一项 | Graph 较短 2/4 |

[十层原表](M4.md#十层注意力子系统) 的 TP2 是单卡 rank 0 分片。第十一层另用十层输出做对拍，时间没有混入十层。不要把图内的十次层更新与 M3 重复 32 次同一算子的平均时间比较。若差异只出现在 FP8，先按预处理写页、回读、注意力、投影逐层保留第一个偏差。

## 真正双卡时多了什么

[routes.py · L60–72](../bench/qwen4/routes.py#L60-L72)

```python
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
```

运行期在独立进程中安装适配，直接取引擎的物理缓存。这里是 BF16、P1、每 rank 8/1 头 D256。与 M3 的 H 例子有不同的页长、头数和切分。

[routes.py · L79–92](../bench/qwen4/routes.py#L79-L92)

```python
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

```

Decode 用实时请求行和长度，图捕获时不能把数值提前固化。Prefill 仅支持单请求、零前缀、完整 prompt，可能有洞的物理槽按 loc 回收。这里仍要执行引擎其余层、投影与跨卡通信。

## 把结论停在测量支持的地方

[整模原表](M4.md#35b-tp2-整模) 两路稠密对照各自首 ID 一致 12/12，整串一致 0/12。样本间首次分歧之后的输入已经不同，后续 TTFT/TPOT 只能描述各自观测。576 行是三轴位置探针，不含图像编码。QSA 路线只作短文本对照，上游潜在竞争警告尚未定性。

**面试追问**　若目标是解释某层退化，先固定输入序列与权重分片，记录首个发生差异的 Q、页池或输出，再对单层做同输入对照。只有在相同工作量下才解释时延差异。
