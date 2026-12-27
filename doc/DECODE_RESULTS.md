# 可复算的历史测量

RTX 5070 Ti · 单层 decode · plan 在窗口外 · warmup 10，事件计时 30 次，每次前清 256 MiB。CV 为标准差/均值。n 是同次正确性套件通过例数，未提供每个 timing 点的逐元素检查或全部原始事件。R 依协议补 KV=Q。所有时间单位 μs，带宽为十进制 GB/s。

## 单算子

### H · 4 × 32/4 × 128，L=131072，ps=16，Q/O BF16

| 原件 | backend | KV | n | p10 / 中位 / p90 | CV | 有效 B | GB/s | copy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [F/E00_v1_d128_regression](../records/flashdecoding/F/results/E00_v1_d128_regression.json) | cute_v1 | bf16 | 18 | 1969.05 / 1972.224 / 1974.272 | 0.0011 | 1073807360 | 544.47 | 761.54 |
| [F/E05a_d128_spec](../records/flashdecoding/F/results/E05a_d128_spec.json) | cute_v2 | bf16 | 18 | 1368.064 / 1374.208 / 1380.352 | 0.0032 | 1073807360 | 781.4 | 762.2 |
| [F/E05b_fp8_cute](../records/flashdecoding/F/results/E05b_fp8_cute.json) | cute_v2 | fp8_e4m3 | 18 | 683.827 / 686.08 / 694.477 | 0.0082 | 536936448 | 782.61 | 763.16 |
| [F/E00_v1_d128_regression](../records/flashdecoding/F/results/E00_v1_d128_regression.json) | triton | bf16 | 18 | 1353.728 / 1355.776 / 1360.282 | 0.0032 | 1073807360 | 792.02 | 761.54 |
| [F/E00_v1_d128_regression](../records/flashdecoding/F/results/E00_v1_d128_regression.json) | flashinfer | bf16 | 18 | 1325.056 / 1328.128 / 1335.296 | 0.0031 | 1073807360 | 808.51 | 761.54 |
| [F/E00_v1_d128_regression](../records/flashdecoding/F/results/E00_v1_d128_regression.json) | flashinfer_tc | bf16 | 18 | 1335.296 / 1337.344 / 1343.693 | 0.003 | 1073807360 | 802.94 | 761.54 |
| [F/E00_fp8_baselines](../records/flashdecoding/F/results/E00_fp8_baselines.json) | flashinfer | fp8_e4m3 | 18 | 1118.208 / 1120.256 / 1122.304 | 0.0017 | 536936448 | 479.3 | 762.79 |
| [F/E00_fp8_baselines](../records/flashdecoding/F/results/E00_fp8_baselines.json) | flashinfer_tc | fp8_e4m3 | 18 | 692.019 / 695.296 / 702.435 | 0.0059 | 536936448 | 772.24 | 762.79 |

### P · 1 × 16/2 × 256，L=32768，ps=16，Q/O BF16

| 原件 | backend | KV | n | p10 / 中位 / p90 | CV | 有效 B | GB/s | copy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [R/E01_cute_v1](../records/flashdecoding/R/results/E01_cute_v1.json) | cute | bf16 | 16 | 309.248 / 311.296 / 311.501 | 0.0038 | 67125248 | 215.63 | 760.72 |
| [R/E02_cute_gqa_cpasync](../records/flashdecoding/R/results/E02_cute_gqa_cpasync.json) | cute | bf16 | 16 | 120.832 / 120.832 / 121.037 | 0.0052 | 67125248 | 555.53 | 761.7 |
| [R/E03_cute_ilp_wave70](../records/flashdecoding/R/results/E03_cute_ilp_wave70.json) | cute_wave70 | bf16 | 16 | 130.87 / 133.12 / 135.373 | 0.0188 | 67125248 | 504.25 | 762.08 |
| [R/E04_cute_zerospill](../records/flashdecoding/R/results/E04_cute_zerospill.json) | cute_wave70 | bf16 | 16 | 102.4 / 102.432 / 104.48 | 0.0168 | 67125248 | 655.32 | 761.77 |
| [R/E00_baselines](../records/flashdecoding/R/results/E00_baselines.json) | triton | bf16 | 16 | 108.544 / 110.592 / 110.592 | 0.0169 | 67125248 | 606.96 | 761.46 |
| [R/E00_baselines](../records/flashdecoding/R/results/E00_baselines.json) | flashinfer | bf16 | 16 | 100.352 / 102.4 / 104.448 | 0.017 | 67125248 | 655.52 | 761.46 |
| [R/E00_baselines](../records/flashdecoding/R/results/E00_baselines.json) | flashinfer_tc | bf16 | 16 | 102.4 / 102.4 / 104.448 | 0.0156 | 67125248 | 655.52 | 761.46 |

### 短例 · 同 P，L=2048，ps=16，Q/O BF16

| 原件 | backend | KV | n | p10 / 中位 / p90 | CV | 有效 B | GB/s | copy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [F/E05a_d128_spec](../records/flashdecoding/F/results/E05a_d128_spec.json) | cute_v2 | bf16 | 18 | 18.432 / 18.432 / 20.48 | 0.0384 | 4210688 | 228.44 | 762.2 |
| [F/E05b_fp8_cute](../records/flashdecoding/F/results/E05b_fp8_cute.json) | cute_v2 | fp8_e4m3 | 18 | 22.528 / 24.576 / 24.576 | 0.0409 | 2113536 | 86.0 | 763.16 |

H 中位数比 1.43517、2.00299、2.87463（通用/特化、特化/FP8、通用/FP8）。

F/E00_fp8_baselines 的 Triton 标记 speed_ref_only 且未过严格参考，排除正式比值。FlashInfer TC 表示请求 use_tensor_cores=True，未逐点证明内部实际指令路径。没有 fallback 记录不保证库内部从未换路。

### 短例随 L 改变 · 沿用上表两份原件

| L | BF16 | E4M3 |
| --- | --- | --- |
| 2048 | 18.432 | 24.576 |
| 8192 | 36.864 | 32.768 |
| 32768 | 104.48 | 65.536 |
| 65536 | 188.416 | 108.544 |
| 131072 | 358.4 | 192.512 |

## 单次 Stage-1 NCU · B=1，F 其余同 H，R 同 P

| CSV | grid | regs/thread | DRAM B | bank LD | bank ST | local LD | local ST | short % | SM % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [F/P1_v1_d128_L128k](../records/flashdecoding/F/profile/ncu_P1_v1_d128_L128k.csv) | 140 | 80 | 271549184 | 0 | 82393 | — | — | 40.76 | 75.62 |
| [F/E05a_d128_L128k](../records/flashdecoding/F/profile/ncu_E05a_d128_L128k.csv) | 140 | 80 | 271517952 | 22076 | 0 | — | — | 26.10 | 63.74 |
| [F/E05b1_fp8_d128_L128k](../records/flashdecoding/F/profile/ncu_E05b1_fp8_d128_L128k.csv) | 140 | 168 | 138129664 | 209 | 18089 | 1315200 | 24640 | 3.25 | 15.83 |
| [F/E05b_fp8_d128_L128k](../records/flashdecoding/F/profile/ncu_E05b_fp8_d128_L128k.csv) | 140 | 128 | 137091584 | 3 | 17947 | 0 | 0 | 5.14 | 21.86 |
| [R/E02_L32768](../records/flashdecoding/R/profile/ncu_E02_L32768.csv) | 128 | 92 | 69670912 | — | — | — | — | — | — |
| [R/E04_L32768](../records/flashdecoding/R/profile/ncu_E04_L32768.csv) | 140 | 80 | 69705728 | — | — | — | — | 30.25 | — |

按 Kernel Name 选 Stage-1 唯一 launch，排除 Stage-2。bank 为 shared conflict 总数，local 为 sector，short 为 short scoreboard stall 占 active warp 百分比，SM 为 sustained elapsed 峰值百分比。— 表示未采集。完整 metric 名及单位见 CSV。不能据此拆分 H 的逐项收益。

## 构造元数据的 32 次 AttentionBackend 图循环

[原件](../records/flashdecoding/F/results/E05c_sglang_32l_cg.json) · 同 H 改 L=32768，FP8。表内为整段循环，结果与误差均取同一行。

| 字段 | 值 |
| --- | --- |
| sglang_triton_32l_us | 6102.5 |
| sglang_flashinfer_32l_us | 9241.1 |
| sglang_flashinfer_tc_32l_us | 5536.8 |
| sglang_cute_v2_32l_us | 5535.7 |
| max_err_vs_fi | 0.000244 |
| max_err_vs_fi_tc | 0.000244 |
| max_err_vs_triton | 0.001282 |
| passed | True |

## 公开测量文件 SHA-256

- records/flashdecoding/F/results/E00_fp8_baselines.json  
  18435866626182a77f4c92cb69909141da296d74e9c707f81bcf2ac0d0fee59d

- records/flashdecoding/F/results/E00_v1_d128_regression.json  
  5326d053a236ec7cdc3c620a167e454c205a4df63cc8e9cc89b8b00c6ae00c78

- records/flashdecoding/F/results/E05a_d128_spec.json  
  6bffdb6a8b056ec006eb76a210564a469dd55c88d8d221982af9924c3c8de829

- records/flashdecoding/F/results/E05b1_fp8_mma_v1.json  
  2589b2033516dcb6a07ce38408511cb41c08657f7420890559733245be24407c

- records/flashdecoding/F/results/E05b_fp8_cute.json  
  b1cb8af248cc5d91e3fe4732ad22f9c00245589ba7839c66870f97131c5c1e48

- records/flashdecoding/F/results/E05c_sglang_32l_cg.json  
  6095762e3ac461c75a2319d28453391cb47575beec755ebd7a25367f2fc01125

- records/flashdecoding/R/results/E00_baselines.json  
  3021f0067b87586bf0ada630c27db7a9ff1e2a663f2e81406dcb78752d98efb5

- records/flashdecoding/R/results/E01_cute_v1.json  
  22a009f3ee4f66a841f5f8ac7e72163db4b246760d92e71ec6f102687eb8230d

- records/flashdecoding/R/results/E02_cute_gqa_cpasync.json  
  2e5b672212c5fc30bef64a1532495856a76dd1ba3630edbd11576be851a3a815

- records/flashdecoding/R/results/E03_cute_ilp_wave70.json  
  0bdfb9d850c06a5612022c5f5e7cbecb006e7726086a95956c093699c547f700

- records/flashdecoding/R/results/E04_cute_zerospill.json  
  95cf10c56ed4d5573e91987615386beab3b2964617ce916c7992f13a0373145d

- records/flashdecoding/F/profile/ncu_E05a_d128_L128k.csv  
  63f9aeaf08001424803f79e0bb51bf0f004c23dd8d3fb3307760aac1be108773

- records/flashdecoding/F/profile/ncu_E05b1_fp8_d128_L128k.csv  
  b8b3e643709b0f926d1a131c9dbf8406e17afb1fc7acd7305de5c3b4ef6c7f91

- records/flashdecoding/F/profile/ncu_E05b_fp8_d128_L128k.csv  
  06b6147176550a86becb1bee2caa8ad10e282c8eb7990d17070951f1bf7786b4

- records/flashdecoding/F/profile/ncu_P1_v1_d128_L128k.csv  
  aedcf6958aa39da4b9b5a330adf87f899f48ca102ddb29ed41f0352b2ba2f66a

- records/flashdecoding/R/profile/ncu_E02_L32768.csv  
  129c1122af3f0aba3841d5b3a6ceaff3fc3d1a2fc7eb90aff89bbc438c3b2e63

- records/flashdecoding/R/profile/ncu_E04_L32768.csv  
  ba1a28234bb499d9d1148936e1006528573d8ff3a19825693cd2599ffe4e4d54

## 独立任务 · 不合并到 Decode 排名

融合算子 W5，BF16，预热 20 次，计时 100 次，flush_l2=true。每行 correct=true。RMS 形状 [4096,2048]，RoPE [4096,2,8,1]。原件见 [融合结果](../records/fused_ops/)。

| 算子 | 实现 | 中位 μs |
| --- | --- | --- |
| rms | eager | 583.68 |
| rms | sgl_kernel | 88.096 |
| rms | custom | 88.064 |
| rope | sgl_mrope | 18.432 |
| rope | sgl_triton | 18.432 |
| rope | custom | 18.432 |

QSA [搬运](../records/qsa_uva/phase_a_uva_pcie.json) 1 CTA × 1024 线程，2048 miss token，12.008 GB/s。[换页核](../records/qsa_uva/step2_kernel_bench.json) hot=16384、bs=1、0% 命中，71.26 μs。[系统摘要](../records/qsa_uva/step3b_nsys_opt.json) 1260 次，中位 14.27 μs，仅供定位。修复前后另见 [反例](../records/qsa_uva/fix1/s1_2_repro_before.json) 和 [差分](../records/qsa_uva/fix1/s1_2_diff.json)。各文件摘要见 [manifest](../records/manifest.json)。
