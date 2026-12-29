# FlashDecoding 演进

## v0_e06_paged_baseline · M1 封存

[源码](versions/v0_e06_paged_baseline/) · [事件](../../records/flashdecoding/v0_e06_paged_baseline/bench.json) · [NCU](../../records/flashdecoding/v0_e06_paged_baseline/ncu.csv) · [ptxas](../../records/flashdecoding/v0_e06_paged_baseline/ptxas.log) · [同型矩阵](../../records/flashdecoding/v0_e06_paged_baseline/bf16_fp16_full.json) · [FP8 矩阵](../../records/flashdecoding/v0_e06_paged_baseline/fp8_full.json)

**起点与代价**　E06 的 CTA 持有一组共享 KV 的头及一段历史。同型 D128 用半 warp 点积，FP8 在循环中读取 Q、把缓存解成 FP16，使用 m16n8k16，每个 warp 持有部分历史，需在 sWarpO 合并。主核和分段策略未优化。运行时 `CuteBackend("v2")` 仍表示 E06 的分段规则。

**瓶颈与边界**　同型 Stage 1 对共享内存的读冲突和 FP8 Stage 1 的写冲突都有实测记录。计数属于整条发射，不能凭总数把冲突逐一归给某条 SASS 指令。静态共享见下表，动态共享为 0，spill 为读 / 写字节，local 为扇区。主形状 B=4、32/4、D128、L=131072、页长 16、13 段。FP8 逻辑字节减半，核映射也改变，不能只归因于格式。[历史短序列反例](../../doc/DECODE_OPT.md) 仍保留。

**兼容性修正**　首次跨架构编译在 sm_80 拒绝 E06 的 E4M3 转换 PTX。现在由 CMake 在生成目录插入[转换适配](fp8_conversion.cuh)，sm_89 及以上仍走原指令。四架构编译和 sm_120 实卡通过，未在 Ampere 实卡对拍。v0 无上一版收益比较。

### 实测 · [统一报告](../../doc/M1.md)

| KV | 主形状 μs | 计时前 / 后最大绝对差 |
|---|---:|---:|
| same | 1380.352 | 3.05176e-05 / 3.05176e-05 |
| fp8_e4m3 | 686.080 | 6.10352e-05 / 6.10352e-05 |

| 入口 | CTA | 寄存器 | 共享 B | spill | local | bank | 等待 % | DRAM B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 第一阶段 | 208 | 80 | 32768 | 0 / 0 | 0 / 0 | 114878 / 0 | 15.74 | 1077477120 |
| 合并 | 256 | 40 | 1048 | 0 / 0 | 0 / 0 | 0 / 0 | 66.82 | 874496 |
| FP8 第一阶段 | 208 | 128 | 32768 | 0 / 0 | 0 / 0 | 697 / 27160 | 48.09 | 539758848 |
| 合并 | 256 | 40 | 1048 | 0 / 0 | 0 / 0 | 0 / 0 | 60.42 | 874240 |
