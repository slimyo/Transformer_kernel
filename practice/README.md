# CUDA 笔试工作区

给自己 45 分钟，先写 02，再写 05。两题共用同一段行归约，第二次可以直接复用自己的函数。只有 15 分钟就做 01，要求尾块也通过。

## 第一次运行

从项目根目录执行。只用 C++17、CUDA Toolkit 和 NVIDIA GPU，无需 PyTorch 或 CUTLASS。有 CMake 3.22+ 时只构建选中的目标，缺少 CMake 时脚本会直接调用 nvcc。若自动识别到的第一张卡不对，可加 `ARCH=120` 或 `ARCH=75` 指定目标。

```bash
bash practice/run.sh 00
bash practice/run.sh 05 --reference
# 编辑 practice/tasks/p05_softmax.cu，将 READY 改成 1，填写 solve 与 launch
bash practice/run.sh 05
```

先运行 [00 示例](tasks/p00_add.cu)，看懂 `Args x` 如何把只读指针、输出指针和尺寸交给核。`--reference` 编译后只跑 CPU，显示每种形状的输出长度和首元素。可以先把 `READY` 设为 1 运行空核，看到首个未写位置报错，然后边写边测。所有题都可以修改启动几何、加辅助核和共享内存，保留 `void launch(Args x)`。输入输出为连续行主序 float，页表为 int。

## 题单

| 文件 | 建议限时 | 交付要求 | 写完后的追问 |
|---|---:|---|---|
| [00 加法](tasks/p00_add.cu) | 3 分钟 | 现成示例，改成 grid-stride loop | 每个线程恰好写几次？ |
| [01 残差加 ReLU](tasks/p01_relu.cu) | 6 分钟 | `out=max(a+b,0)`，形状 M×N | 一次读四个 float 时尾部谁写？ |
| [02 行和](tasks/p02_reduce.cu) | 12 分钟 | 每行输出一个和，N 可大于块大小 | 1031 列能否由 256 个线程完成？ |
| [03 矩形转置](tasks/p03_transpose.cu) | 15 分钟 | M×N 变 N×M | 若加一列 padding，哪次访问受益？ |
| [04 残差 RMSNorm](tasks/p04_rms.cu) | 18 分钟 | `r=a+b`，输出 `r*c[j]/sqrt(mean(r²)+1e-5)` | 两次读输入和保留 r，各花什么？ |
| [05 稳定 Softmax](tasks/p05_softmax.cu) | 18 分钟 | 逐行归一化，偏置 ±1000 | 尾部元素参加 max 和 sum 的中性值相同吗？ |
| [06 矩形 GEMM](tasks/p06_gemm.cu) | 25 分钟 | `a[M,K] @ b[K,N]`，含非整块 K | 装载越界时能让线程提前退出吗？ |
| [07 因果注意力](tasks/p07_attention.cu) | 35 分钟 | Q=a[M,64]，K=b[N,64]，V=c[N,64]，分数乘 1/8，j≤i | 只保留一行状态，最大值改变怎么办？ |
| [08 Paged GQA Decode](tasks/p08_decode.cu) | 45 分钟 | Q=a[8,64]，K/V=b/c[pages,16,2,64]，每 4 头共享，查 page，读全部 N，分数乘 1/8 | 2053 个位置的最后一页能读几行？ |

05 最容易写错的地方在块内同步。先给每个线程一串相隔 `blockDim.x` 的列，在寄存器做局部最大值，再做全块最大值。等所有线程读到它之后才能复用归约缓冲区。最后两遍分别求指数和、写概率。先写出三遍，再想能不能少读一次。需要推导时看[在线归一化](../doc/study/S01_online.md)。

08 先手算 N=17 的第 16 个位置。按零基编号，逻辑页 1 映到物理页 0，页内偏移 0，Q 头 6 对应 KV 头 1。把 `(0,0,1,0)` 展开就是 64。若你的地址以 `16*2*64` 开头，检查页表有没有被用到。项目主实现的分组比为 8，迁移时请改成练习的 4。见[分页与切分](../doc/study/S04_decode.md)。

## 如何自测

[判题器](judge.cuh) 生成固定输入，用独立 CPU 计算作参考。输出预填 NaN，前后各留 32 个哨兵，逐元素要求有限且绝对误差 ≤ `2e-4 + 2e-4*abs(ref)`。0 表示通过，1 为数值或哨兵失败，2 为 CUDA 错误，77 为未作答。哨兵只覆盖邻近写越界，不检查所有越界读。完成 05 后可运行下面的命令。

```bash
compute-sanitizer --tool memcheck --error-exitcode 1 practice/build/p05_softmax
compute-sanitizer --tool racecheck --error-exitcode 1 practice/build/p05_softmax
```

一次检查全部题目时显式选择架构。CTest 会将 77 记为 Skipped，统计完成度请看逐题状态。

```bash
cmake -S practice -B practice/build -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build practice/build -j2
ctest --test-dir practice/build --output-on-failure
```
