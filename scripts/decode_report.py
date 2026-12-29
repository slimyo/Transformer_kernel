"""B=4 decode retest. Timing and profiler capture come from different processes."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
FD = ROOT / 'records/flashdecoding'


def require(ok, where):
    if not ok:
        raise ValueError(where)


def recorded_kernel():
    """Check the actual measured bytes and allow only line-comment edits in this kernel."""
    name = 'src/flashdecoding/flash_decoding_cute.cu'
    original = (ROOT/'tests/fixtures/20261227'/name).read_bytes()
    def body(src):
        # This translation unit has no block comments, URLs or continued comments.
        result = []
        for line in src.splitlines():
            code, sep, note = line.partition(b'//')
            require(not (sep and note.rstrip().endswith(b'\\')), 'continued line comment')
            if code.strip():
                result.append(code.rstrip())
        return result
    require(body(original) == body((ROOT/name).read_bytes()), 'decode code changed')
    return original


def report():
    doc = json.loads((FD/'focus.json').read_bytes())
    for path,digest in doc['source_sha256'].items():
        if path == 'src/flashdecoding/flash_decoding_cute.cu':
            data = recorded_kernel()
        elif path == 'src/flashdecoding/setup.py':
            data = (ROOT/'src/flashdecoding/versions/v0_e06_paged_baseline/setup.py').read_bytes()
        elif path == 'bench/flashdecoding/correctness.py':
            data = (ROOT/'tests/fixtures/20261227'/path).read_bytes()
        else:
            data = (ROOT/path).read_bytes()
        require(hashlib.sha256(data).hexdigest()==digest,path)
    expected = dict(B=4,Hq=32,Hkv=4,L=131072,D=128,page_size=16,seed=42,
                    q='bf16',warmup=10,repeats=30,flush_bytes=256*1024**2)
    require(expected.items()<=doc.items(), 'wrong benchmark')
    with (FD/'focus.csv').open() as f:
        units,*rows = csv.DictReader(line for line in f if line.startswith('"'))
    require(units['gpu__time_duration.sum']=='ns' and units['dram__bytes.sum']=='byte','NCU units')
    require(len(rows)==4 and len(doc['runs'])==2,'missing measurements')
    lines=['# FlashDecoding 主形状复测','',
        f"{doc['device']} · PyTorch {doc['torch']} · B=4，32 个 Q 头共享 4 个 KV 头，D=128，L=131072，页长 16，Q/O 为 BF16。随机页表，种子 42。",
        '', '## 独立于 NCU 的 CUDA Event 计时','',
        '每种格式先对同格式 KV 解码得到的 FP32 参考做检查。每次先写 256 MiB，再在事件之间执行两个核。一次进程，固定 BF16 后 FP8，预热 10 次，记录 30 次，计时后再次对拍。plan 在窗口外。','',
        '| KV | split | 前 / 后最大绝对差 | 中位 μs | 逻辑 GB/s |',
        '|---|---:|---:|---:|---:|']
    for i,r in enumerate(doc['runs']):
        require(r['kv']==('same','fp8_e4m3')[i] and r['splits']==13,'layout')
        require(all(r[k]['passed'] and r[k]['finite'] and 0<=r[k]['max_abs']<=.01 for k in ('check','post')),'check')
        ts = r['us']
        require(len(ts)==30 and all(math.isfinite(t) and t>0 for t in ts) and median(ts)==r['median_us'],'events')
        logical=2*4*131072*4*128*(2-i)+2*4*32*128*2
        lines.append(f"| {('BF16','E4M3')[i]} | {r['splits']} | {r['check']['max_abs']:.7g} / {r['post']['max_abs']:.7g} | {median(ts):.3f} | {logical/median(ts)/1000:.2f} |")
    lines.extend(['', '## 同形状单次 NCU 抓取','',
        '| KV | 阶段 | CTA × 线程 | 寄存器/线程 | DRAM 字节 | local LD / ST 扇区 | 核时间 μs |',
        '|---|---:|---:|---:|---:|---:|---:|'])
    for i,row in enumerate(rows):
        name=('stage1_d128','stage2_v4','fp8_stage1','stage2_v4')[i]
        require(name in row['Kernel Name'] and int(row['launch__grid_size'])==(208,256)[i%2],name)
        sectors=[int(row[f'l1tex__t_sectors_pipe_lsu_mem_local_op_{op}.sum']) for op in ('ld','st')]
        lines.append(f"| {('BF16','E4M3')[i//2]} | {1+i%2} | {row['launch__grid_size']} × {row['launch__block_size']} | {row['launch__registers_per_thread']} | {int(row['dram__bytes.sum']):,} | {sectors[0]} / {sectors[1]} | {float(row['gpu__time_duration.sum'])/1000:.3f} |")
    lines.extend(['','逻辑带宽只计一次 Q/O 和有效 K/V。DRAM 包括其他设备流量。采样可能重放核，两个核时间之和不能替代事件中位数。当前对照同时改变格式和核映射，不能把全部差异归给某条指令。','',
        '[计时原件](../records/flashdecoding/focus.json) · [NCU 原件](../records/flashdecoding/focus.csv) · [走读与命令](coding/C08_bench.md) · [历史对照](DECODE_RESULTS.md)'])
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    print(report(),end='')
