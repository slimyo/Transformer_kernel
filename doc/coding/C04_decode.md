# 第 4 章 一个新 token 如何读遍分页 KV（源码走读）

[学习目录](../START.md)　·　[本章概念](../study/S04_decode.md)　·　[下一章](../study/S05_d128.md)

[课程地图](README.md) · [版本路线](../ROADMAP.md) · [FD12 · v0 · 从公开入口追到三个主核](flashdecoding/FD12.md)

这篇保留按问题查找的代码实验。先读版本差异，再按原始例子复算坐标。

## 版本推演 · 从单头串行到按请求分配历史

[E01](../../src/flashdecoding/versions/naive_e01/decode.cu) 的线程协作用两处屏障划界，观察谁在等谁。

[decode.cu 第 75–86 行](../../src/flashdecoding/versions/naive_e01/decode.cu#L75-L86)

```cpp
__syncthreads();                        // 四个 warp 已发布打分，允许 tid 0 覆盖成概率
// (4) 只让一个线程做在线更新。自然指数与自然对数成对使用。
if (!tid) {
    float next=peak;
    for (int r=0;r<valid;++r) next=fmaxf(next,prob[r]);
    alpha=expf(peak-next);
    float sum=0.f;
    for (int r=0;r<valid;++r) { prob[r]=expf(prob[r]-next); sum+=prob[r]; }
    peak=next;
    den=den*alpha+sum;
}
__syncthreads();                        // 概率和旧分子乘子属于同一轮，禁止混读
```

回看前面 E06 的 blockIdx，再读 v1 的任务映射。先分配段，再对完整 tile 做整数切分，最后加 warp 在段内的偏移。

[scan.cuh 第 21–28 行](../../src/flashdecoding/versions/v1_conflict_free_bf16_tc/scan.cuh#L21-L28)

```cpp
int task=blockIdx.x, head=blockIdx.y, first=blockIdx.z*16;
auto part=schedule<false>(p,task,Block);
int tid=threadIdx.x,lane=tid%32,warp=tid/32;
if (task>=part.first+part.count) return;
int b=part.b,len=max(0,min(p.lens[b],p.cols*p.ps));
int tiles=(len+Block-1)/Block, id=task-part.first;
int begin=int(int64_t(tiles)*id/part.count)*Block+warp*Step;
int end=min(len,int(int64_t(tiles)*(id+1)/part.count)*Block);
```

合并时同一条指令可以写连续的 32 个 float。若把分量放在最内层，读取固定分量的步长会变为 2，lane 0 与 16 同 bank。这个转置与第一阶段 sWarpO 的异或解法服务不同的访问模式。

[merge.cu 第 27–34 行](../../src/flashdecoding/versions/v1_conflict_free_bf16_tc/merge.cu#L27-L34)

```cpp
// [分量,warp,lane]。归并者按分量读，不能让相邻 lane 跨两个 float。
// E37 的 [warp,lane,分量] 在单分量读取时跨步为 2，三轮 × 两个分量 × 256 CTA。
__shared__ float pairs[2][4][32];
__shared__ float den[4];
pairs[0][warp][lane]=x;
pairs[1][warp][lane]=y;
if (lane==0) den[warp]=sum;
__syncthreads();                             // 发布四个局部分母、分子，禁止任何 warp 提前退出
```

v2 的 `schedule<false>` 用 ballot 和 ffs 反查请求。`schedule<true>` 直接按请求号广播相同的 begin 与 count。验证反函数时记得跳过预算中闲置的 CTA。

[schedule.cuh 第 28–39 行](../../src/flashdecoding/versions/v2_sm120_fp8_tc_mtp_varlen/schedule.cuh#L28-L39)

```cpp
int total=__shfl_sync(full,sum,31);
// (2) 对累积量取整，差分后不会重复分段。下标总数不超过 B*S。
int spare=min(total,p.b*(p.splits-1));
int end=lane+1+int(int64_t(spare)*sum/max(1,total));
int prev=__shfl_up_sync(full,end,1);
int begin=lane?prev:0;
if constexpr (!Inverse) {
    unsigned mask=__ballot_sync(full,lane<p.b && task<end);
    if (!mask) return {0,0,0};
    b=__ffs(mask)-1;
}
// (3) Stage 1 从任务号定位 b，Stage 2 从 b 恢复同一段区间，不读无效临时槽。
```

沿 [M3 同轮 NCU](../M3.md#共享冲突与显存流量) 分开查主核与归并核的共享读、写列。对 H 的 FP8，v0 主核写冲突 27,883 次，v1 和 v2 都为零。再找 E37 归并核的 1,536 次读取冲突，最终同样归零。BF16 主核从 v0 到 v1 的读取冲突下降 98.75%，仍有 1,428 次。归并核两列归零不能推广成所有第一阶段共享读均无冲突。

先用 [优化推演](../DECODE_OPT.md) 写下目标并行度、每段上界和工作区。源码沿相反顺序验证这些数。每看见一个字段，标明它的单位是页、tile、token、元素还是字节。

## 1 生成这次 launch 的地图

本篇沿 `CuteBackend.plan → run → Stage 1 → Stage 2` 走。第一次先用 CPU 跟踪逻辑地址，再看 CUDA。重点是能自己解释每一个网格维度和哪一段内存由哪次调用写入。

```bash
python3 -B - <<'PY'
from scripts.lab import plan, trace, address, page_test
print(plan())
print(trace())
print(address(10119, page_test(131072,16), 16))
print("短请求", plan(B=1,L=17))
PY
```

第一行应是 `(32,13,208,316)`，依次代表每 tile 位置数、段数、Stage 1 CTA 总数、每段最多 tile 数。最后一行的 17 个位置只有一个 tile，就算目标 CTA 很多也只能分一段。这里的 [plan](../../scripts/lab.py#L6-L20) 是独立的整数计算。离线测试会和真实适配器的分段函数核对，计时不使用这个教学函数。

## 2 先确定参考答案的语义

[bench/flashdecoding/correctness.py · 145–155](../../bench/flashdecoding/correctness.py#L145-L155)

```python
for b, L in enumerate(kv_lens):
    nb = (L + page_size - 1) // page_size
    pages = block_table[b, :nb].long()
    k = k_cache[pages].reshape(nb * page_size, H_kv, D)[:L].float() * k_scale
    v = v_cache[pages].reshape(nb * page_size, H_kv, D)[:L].float() * v_scale
    qb = q[b].float()
    for hq in range(H_q):
        hkv = hq // group
        scores = torch.matmul(k[:, hkv, :], qb[hq]) * sm_scale
        probs = torch.softmax(scores, dim=0)
        out[b, hq] = torch.matmul(probs, v[:, hkv, :])
```

先用页表恢复逻辑顺序，截到 L，再选相应 KV 头。注意 `[:L]`，即使最后一页物理上还有 15 个元素也不能进入分母。上层已经定义了这一轮哪些 KV 可见，传入的所有有效位置都应参与计算。参考路径可以先展开，正式核在搬入 tile 时即时查页，省下全量重排和临时张量。

## 3 plan 和 run 为什么分开

[bench/flashdecoding/correctness.py · 306–318](../../bench/flashdecoding/correctness.py#L306-L318)

```python
def plan(self, inp: dict[str, Any]) -> None:
    B = inp["q"].shape[0]
    H_q, H_kv, D = inp["h_q"], inp["h_kv"], inp["head_dim"]
    max_L = max(inp["kv_lens_list"])
    is_fp8 = inp["k_cache"].dtype == torch.float8_e4m3fn
    splits = self._choose_splits(B, H_kv, D, max_L, is_fp8=is_fp8)
    self._state = dict(
        num_splits=splits,
        is_fp8=is_fp8,
        out=torch.empty_like(inp["q"]),
        partial_o=torch.empty((B, H_q, splits, D), dtype=torch.float32, device="cuda"),
        partial_lse=torch.empty((B, H_q, splits), dtype=torch.float32, device="cuda"),
    )
```

这里实例化 `CuteBackend("v2")`，参数选择旧版的 split 策略，底层仍为 v0。对照 [Paged("v2")](../../bench/m3/decode.py) 才能找到 M3 的版本绑定与长历史特化。[分段策略](../../bench/flashdecoding/correctness.py#L268-L304) 用批内最长值和 KV 头数估算并行度。plan 按这次选择准备工作区，run 按 KV 类型调用已注册的操作，原位写入这些缓冲区。再次 run 会复用同一个 out。如果想比较相邻两次输出，要先克隆结果，否则可能拿同一地址和自己比。

读 [CUDA 入口](../../src/flashdecoding/flash_decoding_cute.cu#L1405-L1445) 时看三件事。当前 CUDA 流来自 PyTorch，D=128 走专用核，传入的分数缩放乘过 log₂e。页表有效性、形状与工作区容量由调用者保证，切勿直接把未检查的下标交给底层原位接口。

## 4 Stage 1 如何处理不同长度

[src/flashdecoding/flash_decoding_cute.cu · 622–635](../../src/flashdecoding/flash_decoding_cute.cu#L622-L635)

```cpp
const int kv_len = kv_lens[b];
const int total_tiles = (kv_len + BLOCK_N - 1) / BLOCK_N;
const int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
const int tile_start = split_idx * tiles_per_split;
const int tile_end = min(tile_start + tiles_per_split, total_tiles);

// 多段时，一个请求可能只有首段非空。退出条件对整个 CTA 一致，不会漏掉后面的屏障。
if (tile_start >= tile_end) {
    if (warp_active && lane_id == 0 && num_splits > 1) {
        const int64_t lse_offset =
            (static_cast<int64_t>(b) * H_q + hq) * num_splits + split_idx;
        partial_lse[lse_offset] = -INFINITY;
    }
    return;
```

与 plan 的最长值对照，这里读的是 `kv_lens[b]`。假如本请求只有 17 个位置，批内另一个请求迫使网格分成 13 段，只有第 0 段非空。其余段的写者将 `partial_lse` 写为负无穷，局部向量可以没有新值。调试时看到某行中间结果是旧值，先核对那一行的 LSE。

[src/flashdecoding/flash_decoding_cute.cu · 700–705](../../src/flashdecoding/flash_decoding_cute.cu#L700-L705)

```cpp
const int page_logical_0 = tok_start / page_size;
const int page_offset_0 = tok_start % page_size;
const int phys_page_0 = block_table[b * max_blocks + page_logical_0];
const int64_t base_kv_0 = static_cast<int64_t>(phys_page_0) * page_stride
                        + static_cast<int64_t>(page_offset_0) * tok_stride
                        + static_cast<int64_t>(hkv) * HEAD_DIM;
```

`tok_start` 对应一个 tile 的开头。上一章的 10119 落在起点 10112 的块里，先算第一行，再按行步长偏移 7。第二个 16 行子块从 10128 开始，只在跨页时重新查表。请看[第二次查页](../../src/flashdecoding/flash_decoding_cute.cu#L714-L722) 中复用物理页编号的条件。

## 5 Stage 2 怎样避开脏行

[src/flashdecoding/flash_decoding_cute.cu · 1314–1324](../../src/flashdecoding/flash_decoding_cute.cu#L1314-L1324)

```cpp
constexpr int CHUNK_D = 64;
constexpr int NUM_CHUNKS = HEAD_DIM / CHUNK_D;

const int hq = blockIdx.x / NUM_CHUNKS;
const int chunk = blockIdx.x % NUM_CHUNKS;
const int b = blockIdx.y;
const int tid = threadIdx.x; // 0..63
const int d = chunk * CHUNK_D + tid;

const int64_t lse_base = (static_cast<int64_t>(b) * H_q + hq) * num_splits;
const int64_t out_base = (static_cast<int64_t>(b) * H_q + hq) * HEAD_DIM;
```

把 `blockIdx=(42,1)` 代入，得到请求 1、查询头 21、输出列 0–63。线程 24 负责最终第 24 列，需从所有段读取同一列。每个 CTA 的 64 个线程先共同找出 13 个对数分母的最大值，再把对数换回权重。

[src/flashdecoding/flash_decoding_cute.cu · 1352–1359](../../src/flashdecoding/flash_decoding_cute.cu#L1352-L1359)

```cpp
const float m_max = sM;
float local_sum = 0.0f;
for (int s = tid; s < num_splits; s += CHUNK_D) {
    float lse = sLse[s];
    float w = (lse > -INFINITY) ? exp2f(lse - m_max) : 0.0f;
    sLse[s] = w;
    local_sum += w;
}
```

空段得到零权重。接着看[每次合并四段的循环](../../src/flashdecoding/flash_decoding_cute.cu#L1376-L1391) 在读局部向量前就有条件判断。13 除以 4 余 1，剩下的一段由末尾循环处理。

[src/flashdecoding/flash_decoding_cute.cu · 1392–1398](../../src/flashdecoding/flash_decoding_cute.cu#L1392-L1398)

```cpp
for (; s < num_splits; ++s) {
    const float w = sLse[s];
    if (w > 0.0f) {
        acc = fmaf(w, po_base[static_cast<int64_t>(s) * HEAD_DIM], acc);
    }
}
out_ptr[out_base + d] = from_float<T>(acc * (sInvL * out_scale));
```

`sInvL` 是总权重的倒数，`out_scale` 对普通 KV 为 1。FP8 时要在这里考虑 V 的比例。下一章只放大 Stage 1，解释为什么这份局部结果由另一个线程写出。

## 6 如果改 split 策略，先找退化点

设两个请求的长度是 17 和 131072。长请求决定的 S 会让短请求出现大量空段。多测一个全长 batch 和一个长短混合 batch，固定 KV 格式、总有效长度与页长时也要记录最长值。用总网格数减去实际非空段数，估计有多少 CTA 只写了负无穷。单看 grid 大小不能证明有效并行度提高。

## 7 对照自测

- `num_splits=1` 时在 profiler 里找不到第二个核，先去看[条件发射](../../src/flashdecoding/flash_decoding_cute.cu#L1465-L1477)。
- 能否将相同头、相同请求的相邻两个 split 沿内存连续读出？LSE 连续，局部向量的同一列跨段步长为 D。相邻线程在同一个 split 内读相邻列。

---

[学习目录](../START.md)　·　[本章概念](../study/S04_decode.md)　·　[下一章](../study/S05_d128.md)

## 多切一段的边际成本

主例 H 每增加一段，额外容量为 4×32×129×4=66048 B。再加上第二阶段读取和重复的 Q，问需要多少额外并行才能抵消它。

对照源码　[FD12 · v0 · 从公开入口追到三个主核](flashdecoding/FD12.md)
