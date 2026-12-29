# 第 7 章 从融合到换页，怎样少搬一次数据（源码走读）

[学习目录](../START.md)　·　[本章概念](../study/S07_fusion.md)　·　[下一章](../study/S08_bench.md)

## 1 带着两个输出和一份未改区读代码

本篇先读两个可独立构建的算子，最后检查稀疏换页的异步依赖。完成[融合算子构建](../BUILD.md)后执行。

```bash
python3 -B bench/rms/correctness.py --impl custom
python3 -B bench/rope/correctness.py --impl custom
```

RMS 的每行日志有 `out_err` 和 `res_err`。旋转核还会输出 `pass_untouched`。可以先看历史实卡的 [7 个归一化结果](../../records/fused_ops/check_rms.log) 和 [8 个旋转结果](../../records/fused_ops/check_rope.log)，再解释这些检查为什么要拆开。

## 2 读 RMS 快路径

[src/fused_ops/csrc/fused_add_rmsnorm.cu · 62–70](../../src/fused_ops/csrc/fused_add_rmsnorm.cu#L62-L70)

```cpp
// Fast path for K == 2048 with THREADS == 256 (1 uint4 = 8 elems/thread) + packed bf16x2
if (num_vec == THREADS) {
    uint4 xv = x_vec[tid];
    uint4 rv = r_vec[tid];
    uint4 wv = __ldg(w_vec + tid);

    Pair* xp = reinterpret_cast<Pair*>(&xv);
    Pair* rp = reinterpret_cast<Pair*>(&rv);
    const Pair* wp = reinterpret_cast<const Pair*>(&wv);
```

一个 uint4 有 16 字节，容纳 8 个 BF16 或 FP16。`num_vec==THREADS` 对应每人恰好一组。x 和残差都会原位改变，权重只读。往下看循环。

[src/fused_ops/csrc/fused_add_rmsnorm.cu · 72–82](../../src/fused_ops/csrc/fused_add_rmsnorm.cu#L72-L82)

```cpp
        float2 r_f[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 xf = VecTraits<T>::to_float2(xp[p]);
            float2 rf = VecTraits<T>::to_float2(rp[p]);
            float2 sf{xf.x + rf.x, xf.y + rf.y};
            r_f[p] = sf;
            rp[p] = VecTraits<T>::from_float2(sf);
            sum_sq += sf.x * sf.x + sf.y * sf.y;
        }
        r_vec[tid] = rv;
```

跟踪一个元素，`sf` 是 FP32 的加法结果。它一份保存在 `r_f`，一份转回输入类型用于残差写回，平方和仍取 FP32 值。若改成从残差缓存重新读，可能提前引入舍入。随后每个 warp 派一人写共享数组，第一组再归约，[广播系数并写入 x](../../src/fused_ops/csrc/fused_add_rmsnorm.cu#L84-L110)。

可以在笔试的 [04 骨架](../../practice/tasks/p04_rms.cu) 先写单输出简版，再补上这里的第二个输出。生产代码中的向量化分支需要满足宽度和对齐约束，不能直接照搬到练习的任意尾长。

## 3 跟踪旋转核里 lane 13 的通信

[src/fused_ops/csrc/partial_mrope.cu · 109–115](../../src/fused_ops/csrc/partial_mrope.cu#L109-L115)

```cpp
const int warp_id = threadIdx.x >> 5;
const int lane = threadIdx.x & 31;
const int token_idx = blockIdx.x * WARPS_PER_CTA + warp_id;
if (token_idx >= num_tokens) return;

const int h_slot = lane >> 2;  // 0..7
const int c = lane & 3;        // 0..3 -> 8 elements (16B uint4)
```

选 8 个 Q 头、1 个 K 头的分支。lane 13 算出 `h_slot=3,c=1`，取第 3 个 Q 头的 8–15 与 40–47 列。K 只让 `h_slot=0` 的组写，避免多个头一起更新它。

[src/fused_ops/csrc/partial_mrope.cu · 132–139](../../src/fused_ops/csrc/partial_mrope.cu#L132-L139)

```cpp
int64_t pos;
if constexpr (IS_2D) {
    int64_t p_reg = 0;
    if (lane < 3) {
        p_reg = static_cast<int64_t>(__ldg(positions + lane * pos_stride0 + token_idx * pos_stride1));
    }
    const int ax = static_cast<int>((axis_mask >> (lane * 2)) & 3ULL);
    pos = __shfl_sync(0xffffffff, p_reg, ax);
```

二维位置张量的首维存三个轴。前 3 个 lane 分别读一个位置，每个 lane 用 axis_mask 的两位找到广播源。此时 lane 13 只保管频率 13 的角度，还需要从其他线程凑齐整组。

[src/fused_ops/csrc/partial_mrope.cu · 151–160](../../src/fused_ops/csrc/partial_mrope.cu#L151-L160)

```cpp
        float c_vals[8], s_vals[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            c_vals[i] = __shfl_sync(0xffffffff, my_cos, c * 8 + i);
            s_vals[i] = __shfl_sync(0xffffffff, my_sin, c * 8 + i);
        }

        rotate_uint4_inplace<T>(q1, q2, c_vals, s_vals);
        *reinterpret_cast<uint4*>(q_head + c * 8) = q1;
        *reinterpret_cast<uint4*>(q_head + 32 + c * 8) = q2;
```

循环按 `8+i` 依次找 lane 8 到 15 取值。对照[参考代码](../../bench/rope/correctness.py#L38)，检查频率分配。最后两个 16 字节写入只覆盖旋转的两段，原位后缀不用另存。

## 4 换页管理器里有两种等待

这里只做代码和记录走读。先从 [store_prefill_dual](../../src/qsa_uva/qsa_hisparse_runtime.py#L503-L518) 开始，备份流等待当前流提供输入。发起拷贝后发生下面两件事。

[src/qsa_uva/qsa_hisparse_runtime.py · 515–518](../../src/qsa_uva/qsa_hisparse_runtime.py#L515-L518)

```python
    for t in (k2, v2, loc64, pos32, req32, seq32):
        t.record_stream(self.backup_stream)
    self.backup_events[l].record(self.backup_stream)
self.has_pending_backup[l] = True
```

`record_stream` 让分配器知道输入仍被另一个流使用，减少缓冲区被过早复用的风险。下一行记录事件，供消费者建立执行顺序。两者解决的问题不同。

[src/qsa_uva/qsa_hisparse_runtime.py · 530–535](../../src/qsa_uva/qsa_hisparse_runtime.py#L530-L535)

```python
def wait_backup(self, layer_id: int) -> None:
    """Enforce D2H prior visibility fence (Invariant #1) before reading Host UVA."""
    l = self.local_layer(layer_id)
    if self.has_pending_backup[l]:
        torch.cuda.current_stream(self.device).wait_event(self.backup_events[l])
        self.has_pending_backup[l] = False
```

[前向调用点](../../src/qsa_uva/qsa_hisparse_runtime.py#L591) 在读取主存前建立等待。[swap_decode](../../src/qsa_uva/qsa_hisparse_runtime.py#L553-L578) 则把槽位、标签、层指针和当前流直接传给库函数。该函数体内没有自动调用 wait_backup，集成时必须核对外层依赖。

## 5 用一次失败检查“命中”的含义

打开[回绕反例](../../records/qsa_uva/fix1/s1_2_repro_before.json)，先找 `cpu_address_model`。第 0 行需要位置 2048 开始的块，观察到的第一个位置已经是 4096。再读[另一份修复验证](../../records/qsa_uva/fix1/s1_2_diff.json)，对比其二进制摘要和延迟注入对照。后者对应外部修订的集成版本，当前目录里的旧 CUDA/Python 组合不能沿用该通过结论。

**自测**　若所有等待都正确，环形旧槽还能错吗？可以。等待只解决先后顺序，不能恢复已覆盖的数据。还要证明每个槽仍然代表所需的逻辑记录。

---

[学习目录](../START.md)　·　[本章概念](../study/S07_fusion.md)　·　[下一章](../study/S08_bench.md)
