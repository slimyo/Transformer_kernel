# 只靠编译器读寄存器 · R01–R08

[寄存器课程](../study/S12.md) · [独立源码](registers.cu) · [返回目录](../START.md)

在仓库根目录执行。只产生临时 PTX、cubin 与日志，不启动 kernel。R06、R07 需要支持对应指令的目标架构，示例与项目主卡一致。

```bash
set -eu
work=$(mktemp -d)
src=doc/lab/registers.cu
nvcc -std=c++17 -arch=sm_120 -lineinfo -ptx "$src" -o "$work/r.ptx"
nvcc -std=c++17 -arch=sm_120 -lineinfo -Xptxas=-v -cubin "$src" -o "$work/r.cubin" 2>"$work/build.log"
cuobjdump --dump-sass "$work/r.cubin" > "$work/r.sass"
cat "$work/build.log" | cu++filt
grep -E 'Function :|LDL|STL|HMMA|LDGSTS|SHFL' "$work/r.sass"
```

| 入口 | 先猜，再查反汇编 | 输入检查 |
|---|---|---|
| [R01](registers.cu#L8-L15) | 找四项的最后使用点，是否有 local | 四项全为 1，结果 2 |
| [R02](registers.cu#L17-L31) | 对照两个模板的索引与选择指令 | idx=3 两版应相同 |
| [R03](registers.cu#L33-L43) | 在临时副本改 unroll 1/2/4，计数循环体 | 全一时结果 32 |
| [R04](registers.cu#L45-L54) | 比较共享读和 XOR 指令 | 输入 lane 号，lane 2 取 6 |
| [R05](registers.cu#L56-L64) | 手解两个半字的指数 | 参见 [S13](../study/S13.md) |
| [R06](registers.cu#L66-L84) | 检查四个 A、两个 B、四个输出操作数 | 全一矩阵 C 为 16 |
| [R07](registers.cu#L86-L96) | 沿异步投递追到消费前的等待 | 相邻 lane 交换 float4 |
| [R08](registers.cu#L98-L114) | 将 N=32 与 256 的报告逐列对应 | 全零时结果 0 |

**仅本地离线编译观察**　NVCC 13.2.51、上述 sm_120 参数下，R02 的两个实例都报告 32 寄存器、零 spill。R08 的 N=32/256 分别是 40/255 寄存器，stack/store/load 分别为 0/0/0 和 32/32/32 B。尝试删去首次累加的循环后，大数组版只用 39 个寄存器且未报告 spill。改变的是消费依赖，两个程序的数值功能不同。可在副本中做相同对照。R06 可查 HMMA，R07 可查 LDGSTS。其他工具链可能生成不同指令。

本页不提供运行时间。表中输入检查是手算预测，未在设备上运行。项目历史计数器另见[实测索引](../EVIDENCE.md)。
