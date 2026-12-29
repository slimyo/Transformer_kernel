"""由原始 JSON、NCU 与 ptxas 生成 M2 数表。纯标准库，禁止在汇总层替换样本或放宽阈值。"""
import csv
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.flash_report import CASES, require, verify_errors
from scripts.measure import GPU, digest

DIR=ROOT/"records/flashattention"
RAW=DIR/"m2"
V1=DIR/"v1_kv_pipe_reg_diet"
V2=DIR/"v2_causal_sched_gqa_d256"
TRAIN=[f"v{i}_{r}" for i in range(3) for r in ("split","fused")]+["dsl","sdpa"]
GQA=["v2","sdpa","flashinfer"]
WIDE=[(h,h//8,d,dt,[n]) for h,d,dt in
      ((8,256,"bf16"),(8,256,"fp16"),(16,256,"bf16"),(32,128,"bf16"))
      for n in (512,1024,4096,16384,32768) if d==256 or n>=1024]
WIDE+=[(8,1,256,dtype,[512,1536,4096]) for dtype in ("bf16","fp16")]


def read(file):
    return json.loads(file.read_bytes())


def gqa_error(check,dt,lse):
    require(check["passed"] and 0<=check["o_abs"]<=(.02 if dt=="bf16" else .002),"GQA O")
    if lse:
        require(0<=check["lse2_abs"]<=.005,"GQA L2")


# ================= (1) 先检查每一次事件和参考误差，再允许跨进程取中位数 =================
def events(entry,flops):
    times=entry["us"]
    require(len(times)==30 and all(math.isfinite(t) and t>0 for t in times),"M2 events")
    require(entry["median_us"]==median(times),"M2 median")
    rate=flops/median(times)/1e6
    require(math.isclose(entry["tflops"],rate) and math.isclose(entry["mfu_pct"],rate/87.9*100),
            "M2 effective FLOPs")


def trials(mode):
    train=mode=="train"
    keys=TRAIN if train else GQA
    cases=CASES if train else WIDE
    data=[]
    contexts=(RAW/"contexts.log").read_text().splitlines()
    for trial in range(3):
        run=read(RAW/f"{mode}_{trial}.json")
        require(run["mode"]==mode and run["trial"]==trial and run["warmup"]==10 and
                run["repeats"]==30 and run["peak"]==87.9 and run["gpu"]==GPU and
                run["sm_count"]==70 and len(run["points"])==len(cases),"M2 protocol")
        require(run["start"]<run["end"] and run["lib_sha256"]==(RAW/"lib.sha256").read_text().split()[0],
                "M2 measured binary")
        # 启动检查和退出检查要包住同一物理卡、同一个计时进程。
        card=run["device"]
        start,=[x for x in contexts if x.endswith(f" e19/{mode}_{trial} card={card} contexts=0")]
        stop,=[x for x in contexts if x.endswith(f" e19_{mode}{trial} released card={card} contexts=0")]
        require(datetime.fromisoformat(start.split()[0]).timestamp()<=run["start"] and
                run["end"]<datetime.fromisoformat(stop.split()[0]).timestamp()+1,"GPU window")
        for i,(row,target) in enumerate(zip(run["points"],cases)):
            require(row["order"]==keys[trial:]+keys[:trial] and set(row["checks"])==set(keys),"rotation")
            if train:
                b,n,c=target
                require((row["b"],row["n"],row["causal"])==target and row["seed"]==4200+i,"training case")
                pairs=b*(n*(n+1)//2 if c else n*n)
                for name in keys:
                    verify_errors(row["checks"][name],name.startswith("v"))
                    for phase,count in [("fwd",4),("fwd_bwd",12)]:
                        events(row[phase][name],pairs*64*count)
            else:
                h,hk,d,dt,lengths=target
                require((row["hq"],row["hkv"],row["d"],row["dtype"],row["lengths"])==target
                        and row["seed"]==5500+i,"prefill case")
                require(row["flashinfer_backend"]=="fa2" and run["flashinfer"]=="0.7.4","FlashInfer")
                for name in keys:
                    for group in ("checks","post"):
                        gqa_error(row[group][name],dt,name=="v2")
                    events(row["fwd"][name],4*h*d*sum(n*(n+1)//2 for n in lengths))
        data.append(run)
    return data


def summary(data,index,phase,name):
    vals=[run["points"][index][phase][name] for run in data]
    return tuple(median(e[key] for e in vals) for key in ("median_us","tflops","mfu_pct"))


def validate_tests():
    results=read(RAW/"correctness.json")
    frozen=read(DIR/"v0_e06_baseline/bench.json")["suite"]["cases"]
    for tag in ("v0","v1","v2"):
        require(len(results[tag])==2,"both gradient routes")
        for route in results[tag]:
            require(len(route["cases"])==32 and route["bad_inputs_rejected"]==5
                    and route["side_stream"] and route["oracle_autograd"],"E06 suite")
            for row,base in zip(route["cases"],frozen):
                require(all(row[k]==base[k] for k in ("seed","shape","causal","gain")),"M1 shape or gain")
                verify_errors(row,True)
    require(len(results["routes"])==24 and len(results["gqa"])==36,"FA matrix")
    routes={(row["n"],row["version"],row["fused"]) for row in results["routes"]}
    require(routes=={(n,tag,f) for n in (384,448,512,4096) for tag in ("v0","v1","v2")
                     for f in (False,True)},"route coverage")
    for d in (64,128,256):
        for dtype in ("torch.bfloat16","torch.float16"):
            rows=[r for r in results["gqa"] if r["d"]==d and r["dtype"]==dtype]
            shapes={(r["nq"],r["nk"],r["causal"],r["right"]) for r in rows if "nq" in r}
            require(shapes=={(65,91,True,True),(75,33,True,True),(65,91,True,False),
                             (67,129,False,True)} and any(r.get("flat") for r in rows)
                    and any(r.get("qs")==[7,0,129,68] and r.get("ks")==[35,17,0,41] for r in rows),
                    "GQA coverage")
    for row in results["routes"]:
        verify_errors(row,True)
    for row in results["gqa"]:
        gqa_error(row,"bf16" if row["dtype"]=="torch.bfloat16" else "fp16",True)
    log=(RAW/"checks.log").read_text()
    for token in ("PASS v0 2x32","PASS v1 2x32","PASS v2 2x32","PASS 36 decode",
                  "PASS fused v0 128","PASS FA M2","PASS v0/v1/v2 Meta"):
        require(token in log,token)
    require(log.count("PASS DSL {")==4 and log.count("PASS DSL API, 22")>=3,"DSL API")
    require("PASS paired coverage" in (RAW/"layout.log").read_text(),"triangular schedule")
    for tool in ("memcheck","racecheck","synccheck"):
        text=(RAW/f"{tool}.log").read_text()
        token="0 hazards displayed (0 errors, 0 warnings)" if tool=="racecheck" else "ERROR SUMMARY: 0 errors"
        require(token in text and "PASS FA M2" in text,tool)
    builds=read(RAW/"binary_check.json")
    require([x["role"] for x in builds]==["measured","annotated","multi_arch"] and
            builds[0]["library"]==(RAW/"lib.sha256").read_text().split()[0] and
            builds[0]["sm120_sass"]==builds[1]["sm120_sass"] and
            len({x["without_identifiers"] for x in builds})==1,"compiled code")
    sources=read(RAW/"sources.json")
    require(sources.keys()==read(RAW/"measured_sources.json").keys(),"source files")
    for name,sha in sources.items():
        frozen = ROOT/"tests/fixtures/m2"/name
        require(digest(frozen if frozen.is_file() else ROOT/name)==sha,f"M2 source drift {name}")


# ================= (2) 用模板实例核对 ptxas 与 NCU，检查整个发射窗口和 local 流量 =================
def resources(path):
    """ptxas 编译每个入口一条记录。检查模板实例唯一性，不能只挑无溢出的条目。"""
    records={}
    lines=path.read_text().splitlines()
    for i,line in enumerate(lines):
        m=re.search(r"Compiling entry function '([^']+)' for 'sm_(\d+)'",line)
        if not m:
            continue
        key=m.group(1),int(m.group(2))
        require(key not in records and key[0].startswith("_ZN5fa_v"),"compiled symbols")
        require("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in lines[i+2],key)
        records[key]=int(re.search(r"Used (\d+) registers",lines[i+3]).group(1))
    return records


def counters(folder,stem,expected,compiled):
    require("PROFILE_PASS" in (folder/f"{stem}.csv.log").read_text(),stem)
    with (folder/f"{stem}.csv").open() as f:
        units,*rows=csv.DictReader(line for line in f if line.startswith('"'))
    require(len(rows)==len(expected) and units["gpu__time_duration.sum"]=="ns","NCU window")
    for r,(name,symbol) in zip(rows,expected):
        require(symbol.split("I")[0].strip("_") in r["Kernel Name"],(symbol,r["Kernel Name"]))
        regs=int(r["launch__registers_per_thread"])
        matches=[v for (s,sm),v in compiled.items() if symbol in s and sm==120]
        require(matches==[regs],(symbol,regs,matches))
        for op in ("ld","st"):
            require(float(r[f"l1tex__t_sectors_pipe_lsu_mem_local_op_{op}.sum"])==0,"local traffic")
        wait=float(r["smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"])
        if name=="dQ":
            require(wait<=4.5,("dQ long scoreboard",wait))
        yield [name,r["launch__grid_size"],regs,r["launch__shared_mem_per_block_static"],
               r["launch__shared_mem_per_block_dynamic"],r["sm__warps_active.avg.pct_of_peak_sustained_active"],
               wait,r["l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"],
               r["l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum"],r["dram__bytes.sum"]]


def profiles():
    one=resources(V1/"ptxas.log")
    two=resources(V2/"ptxas.log")
    require(len(one)==11 and len(two)==19,"architecture entry count")
    all_regs=one|two
    fat=resources(RAW/"architectures.log")
    require(set(fat)=={(key,sm) for key,_ in all_regs for sm in (80,89,90,120)},"fatbin symbols")
    require(all(fat[k]==regs for k,regs in all_regs.items()),"sm120 register consistency")
    base=[("前向","flash_fwdILb1")]
    wide=[("前向","flash_fwd_paired"),("合并 O","merge_rows")]
    delta=[("δ","flash_bwd_preprocessILb0")]
    zero=[("δ + 清零","flash_bwd_preprocessILb1")]
    specs=[(V1,"ncu",base+delta+[("dKV","flash_gradILb1ELb0ELb1"),("dQ","flash_gradILb0ELb0ELb1")]),
           (V1,"fused",base+zero+[("融合梯度","flash_gradILb1ELb1ELb1"),("转写","flash_bwd_postprocess")]),
           (V2,"ncu",wide+delta+[("dKV","flash_grad_pairedILb1ELb0"),("dQ","flash_grad_pairedILb0ELb0"),
                                  ("合并梯度","merge_gradsILb0")]),
           (V2,"fused",wide+zero+[("融合梯度","flash_grad_pairedILb1ELb1"),("合并梯度","merge_gradsILb1")]),
           (V2,"gqa",[("D256 前向","flash_gqaIN7cutlass10bfloat16_tELi256ELb1")])]
    for folder,stem,expected in specs:
        for row in counters(folder,stem,expected,all_regs):
            yield [folder.name[:2],stem,*row]


def clocks(run):
    # nvidia-smi 用主机本地时钟，JSON 的 start/end 以 Unix 秒计。只取对应进程窗口内的行。
    data=[]
    with (RAW/"load.csv").open() as f:
        for r in csv.DictReader(f,skipinitialspace=True):
            t=datetime.strptime(r["timestamp"],"%Y/%m/%d %H:%M:%S.%f")
            stamp=t.replace(tzinfo=timezone(timedelta(hours=8))).timestamp()
            if str(r["index"])==str(run["device"]) and run["start"]<=stamp<=run["end"]:
                data.append(int(r["sm_mhz"]))
    require(len(data)>0,"clock samples")
    return f'{min(data)} / {median(data):g} / {max(data)}'


def table(rows):
    yield "| "+" | ".join(str(x) for x in rows[0])+" |"
    yield "|"+"|".join(["---"]*len(rows[0]))+"|"
    for row in rows[1:]:
        require(len(row)==len(rows[0]),"table columns")
        yield "| "+" | ".join(map(str,row))+" |"


def cell(data,i,phase,key):
    return "%.3f / %.2f / %.2f"%summary(data,i,phase,key)


def validate_index(training):
    """版本目录存同一次对照的子集。逐数重建，确保展示值可回到完整输入和同轮其他后端。"""
    for tag,folder in (("v1",V1),("v2",V2)):
        index=read(folder/"bench.json")
        require(index["version"]==tag and index["warmup"]==10 and index["repeats"]==30
                and len(index["train"])==3,"version index")
        for t,entry in enumerate(index["train"]):
            raw=RAW/f"train_{t}.json"
            require(entry["raw"]==str(raw.relative_to(ROOT)) and entry["sha256"]==digest(raw),"train digest")
            points=[]
            for r in training[t]["points"]:
                point={k:r[k] for k in ("b","n","causal","seed")}
                for part in ("fwd","fwd_bwd","checks"):
                    point[part]={key:r[part][key] for key in (tag+"_split",tag+"_fused")}
                points.append(point)
            require(points==entry["points"],"version data")
        if tag=="v2":
            require(index["prefill"]==[dict(raw=str(p.relative_to(ROOT)),sha256=digest(p))
                                        for p in (RAW/f"prefill_{t}.json" for t in range(3))],"GQA digest")
        for tool in ("memcheck","racecheck","synccheck"):
            require(digest(folder/f"{tool}.log")==digest(RAW/f"{tool}.log"),tool)


def sample(file,index):
    with file.open() as f:
        units,*rows=csv.DictReader(line for line in f if line.startswith('"'))
    require(units["gpu__time_duration.sum"]=="ns","NCU time unit")
    r=rows[index]
    return [r["Kernel Name"],r["launch__registers_per_thread"],
            sum(int(r[f"launch__shared_mem_per_block_{k}"]) for k in ("static","dynamic")),
            r["sm__warps_active.avg.pct_of_peak_sustained_active"],
            r["smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"],
            r["smsp__warp_issue_stalled_barrier_per_warp_active.pct"],
            float(r["gpu__time_duration.sum"])/1000]


def experiments():
    rows=[["dQ · 4K","v1 long %","v2 long %","v1 屏障 %","v2 屏障 %","v1 μs","v2 μs"]]
    for prefix,title in (("p1","E15 双缓冲"),("e16p","E16 三组预取"),("e18p_g","E18 TMA"),
                         ("e18_repeat","E18 复测"),("","E19 单线程等相位")):
        pts=[]
        for version,folder,pos in (("v1",V1,3),("v2",V2,4)):
            file=RAW/f"{prefix}_{version}_split.csv" if prefix else folder/"ncu.csv"
            require("PROFILE_PASS" in file.with_suffix(".csv.log").read_text(),"dQ check")
            pt=sample(file,pos)
            require("flash_grad" in pt[0] and "<0, 0" in pt[0],"dQ entry")
            pts.append(pt)
        rows.append([title,*[p[i] for i in (4,5,6) for p in pts]])
    pcs=read(RAW/"e18_instructions.json")
    total=sum(row["long_sb"] for row in pcs)
    branches=sum(row["long_sb"] for row in pcs if "BRA" in row["instruction"])
    yield from ["","### dQ 等待实验","",
                "每行取 [原始采样](../../records/flashattention/m2/) 或最终版本的 NCU 单次核窗口，"
                "屏障与 long scoreboard 均按活跃 warp 计。μs 是 profiler 耗时，端到端比较使用上面的 Event 表。","",
                *table(rows),"",
                f"E18 的 [指令样本](../../records/flashattention/m2/e18_instructions.json) 中，"
                f"{total} 个长等待样本有 {branches} 个落在相位轮询的分支。"
                "E19 中其余 warp 在 CTA 屏障汇合，long scoreboard 下降，但相对 E18 复测，"
                "两个 dQ 核都略慢。单看此比例会高估收益。","",
                "### D256 编译反例",""]
    rows=[["尝试","架构","出现溢出的入口数","最大 spill 读 / 写 B"]]
    for trial,title in (("e11b","全部展开"),("e11c","增加 warp 同步"),("fat","64 列分块")):
        path=RAW/f"rejected_{trial}.log"
        log=path.read_text()
        entries=re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads",log)
        arch=", ".join(sorted(set(re.findall(r"sm_\d+",log))))
        require(entries and arch,"spill control")
        st,ld=map(max,zip(*[(int(x),int(y)) for x,y in entries]))
        rows.append([f"[{title}](../../{path.relative_to(ROOT)})",arch,len(entries),f"{ld} / {st}"])
    yield from table(rows)


# ================= (3) 同一份样本派生面向读者的矩阵和演进对照 =================
def render():
    validate_tests()
    training=trials("train")
    validate_index(training)
    wide=trials("prefill")
    resources_table=list(profiles())
    lead=lambda key,phase: summary(training,4,phase,key)[0]
    winner=min(("v2_split","v2_fused"),key=lambda k:lead(k,"fwd_bwd"))
    require(lead(winner,"fwd")<95 and lead(winner,"fwd_bwd")<420,"M2 training latency")
    doc=["# M2 · FlashAttention 实测", "",
         "## 先看 4K 因果训练", "",
         f"在 B1、N4096、D64、BF16 上，{winner} 前向 {lead(winner,'fwd'):.3f} μs，"
         f"含 autograd 的前反向共 {lead(winner,'fwd_bwd'):.3f} μs。"
         "同一输入上比较两条反向时，以前反向总时间选路线，前向取同一路线。", "",
         f"同一轮 v0 融合为 {lead('v0_fused','fwd_bwd'):.3f} μs，"
         f"v1 融合为 {lead('v1_fused','fwd_bwd'):.3f} μs，"
         f"SDPA 为 {lead('sdpa','fwd_bwd'):.3f} μs。"
         f"v2 最佳路线相对同轮 v0 融合节省 {100*(1-lead(winner,'fwd_bwd')/lead('v0_fused','fwd_bwd')):.2f}% 时间。"
         f"短序列有反例。1K 因果融合从 v1 的 {summary(training,1,'fwd_bwd','v1_fused')[0]:.3f} μs"
         f" 变为 v2 的 {summary(training,1,'fwd_bwd','v2_fused')[0]:.3f} μs，分段开销尚未得到补偿。","",
         "[版本推导与反例](../src/flashattention/EVOLUTION.md) · "
         "[测试入口](../tests/attention_m2.py) · [基准驱动](../bench/attention_m2.py) · "
         "[原始样本](../records/flashattention/m2/) · [复现步骤](BUILD.md)", "",
         "## 怎样读数字", "",
         "每格依次为 μs、有效 TFLOP/s、MFU %。RTX 5070 Ti 的稠密 BF16 Tensor Core、"
         "FP32 累加峰值按 87.9 TFLOP/s 计，FP16 使用同一分母。"
         "取自 [NVIDIA RTX Blackwell 白皮书附录 B](https://images.nvidia.cn/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf#page=52)。"
         "这是标称频率口径，未按瞬时频率重算。每个有效 Q/K 对每头计 4D 个前向 FLOP、12D 个前反向 FLOP，"
         "乘加算两次。因果只计 n(n+1)/2 个位置，忽略 softmax 与反向重算的额外执行量。", "",
         "每套形状跑三个独立进程。每个进程用同一输入完成 FP32 对拍、预热 10 次和 CUDA Event 采样 30 次。"
         "轮换首发顺序，表格取三次进程中位数的中位数。训练窗口覆盖同一层 autograd 封装，显式 C++ 反向调用 torch.ops。"
         "M1 的 Python 包装与单进程数据保留在 [历史表](M1.md)，以下版本比较全部重新采样。", "",
         "### 进程期间的时钟", "",
         "下表取 [load.csv](../records/flashattention/m2/load.csv) 中进程窗口内所有 SM 时钟，包括对拍与准备间隙。"
         "[contexts.log](../records/flashattention/m2/contexts.log) 保存启动前的空卡检查。", ""]
    doc+=list(table([["矩阵","轮次","设备","最低 / 中位 / 最高 MHz"]]+
                    [[r["mode"],r["trial"],r["device"],clocks(r)] for r in training+wide]))
    for phase,title in [("fwd","前向"),("fwd_bwd","前反向")]:
        doc+=["",f"## D64 {title}", "",
              "三维 BF16 方阵，B 为批与头合并后的维度。split 与 fused 各自记录了前向样本。",""]
        for names in (TRAIN[:6:2]+TRAIN[-2:],TRAIN[1:6:2]+TRAIN[-2:]):
            rows=[["B / N / 因果",*names]]
            for i,(b,n,c) in enumerate(CASES):
                rows.append([f"{b} / {n} / {int(c)}",*(cell(training,i,phase,k) for k in names)])
            doc+=list(table(rows))+[""]
    doc+=["## GQA 前向", "",
          "每个样本因果、B=1，混批逐样本计算有效工作量。FlashInfer 使用 BatchPrefillWithRaggedKVCacheWrapper，"
          "plan 在计时外。SDPA 使用 enable_gqa=True，混批逐样本发射并拼接。v2 混批使用两个 int32 前缀和。"
          "三方计时前后都检查输出，v2 同时检查 L2。",""]
    rows=[["头 / D / 精度","长度",*GQA]]
    for i,(h,hk,d,dt,lengths) in enumerate(WIDE):
        rows.append([f"{h}/{hk} · {d} · {dt}","+".join(map(str,lengths)),
                     *(cell(wide,i,"fwd",k) for k in GQA)])
    doc+=list(table(rows))
    faster=lambda i,other: summary(wide,i,"fwd","v2")[0]<summary(wide,i,"fwd",other)[0]
    wins=sum(all(faster(i,name) for name in GQA[1:]) for i in range(len(WIDE)))
    doc+=["",f"v2 在 {len(WIDE)} 个测试点中有 {wins} 个同时快于两个基线。"
          "下列例子固定 BF16，短序列优势没有延续到 4K。8/1 代表单张卡上的 TP=2 形状，"
          "16/2 是全头形状。两者均未测跨卡通信或完整模型。",""]
    for i in (0,2,12):
        h,hk,d,dt,lengths=WIDE[i]
        v,sd,fi=[summary(wide,i,"fwd",k)[0] for k in GQA]
        doc.append(f"- {h}/{hk} D{d} N{lengths[0]} 的 v2、SDPA、FlashInfer 分别为 "
                   f"{v:.3f}、{sd:.3f}、{fi:.3f} μs，v2 较 FlashInfer 的耗时变化为 {100*(v/fi-1):+.2f}%。")
    doc+=["","## 4K NCU 与编译记录","",
          "ncu 和 fused 分别采集 D64 的分离与融合反向，gqa 为 16/2、D256、BF16 前向。"
          "完整窗口逐次列出，发射数包含前向及合并。smem 单位为 B，活跃 warp 和 long scoreboard 为百分比。"
          "每条记录核对编译寄存器数及 local 读写扇区为零。四架构检查覆盖所有新入口，v0 独立封存。",""]
    doc+=list(table([["版","路线","入口","CTA","寄存器","静态","动态","活跃","等待","bank 读","bank 写","DRAM B"],
                     *resources_table]))
    doc+=["","## 如何核验证据","",
          "1. [正确性](../records/flashattention/m2/correctness.json) 包含三版各两条梯度路线的 32 组、"
          "24 组切换与 36 组 GQA。运行 [全套回归](../records/flashattention/m2/checks.log) 后，"
          "另用 memcheck、racecheck 和 synccheck 对两版尾块、分段和宽头样本做检查。",
          "2. [sm_120 以外的编译核对](../records/flashattention/m2/architectures.log) 包含四架构共 120 个新入口实例。"
          "实卡数据仅来自 sm_120，v1/v2 的融合反向均为三次发射。v2 另有两次前向发射。",
          "3. 计时使用 [实测输入](../records/flashattention/m2/measured_sources.json) 与同一份 [共享库](../records/flashattention/m2/lib.sha256)。"
          "回填注释后的 [源码摘要](../records/flashattention/m2/sources.json) 独立核对。"
          "两份库的二进制摘要不同，`cuobjdump -arch sm_120 --dump-sass` 文本逐字节相同。"
          "四架构库只在去掉 identifier 行后比较 sm_120，差异来自分页解码兼容文件的路径。"
          "详见[二进制校验](../records/flashattention/m2/binary_check.json)。"
          "运行 `bash scripts/offline.sh` 会校验归档、原始样本、版本子集、时钟窗口和本文。"]
    evo=["## M2 · 同一输入下的版本对照","",
         "以下表格由 [m2_report.py](../../scripts/m2_report.py) 复算。全矩阵、计量方法、时钟和逐核采样见 [实测](../../doc/M2.md)。",""]
    rows=[["B","N","因果","v0 前向","v1 前向","v2 前向",*TRAIN[:6]]]
    for i,(b,n,c) in enumerate(CASES):
        rows.append([b,n,int(c),*(f'{summary(training,i,"fwd",k)[0]:.3f}' for k in TRAIN[:6:2]),
                     *(f'{summary(training,i,"fwd_bwd",k)[0]:.3f}' for k in TRAIN[:6])])
    evo+=["每格单位为 μs。前三个耗时列仅计前向，使用 split 轮次。后六列为包含前向的训练全程。","",*table(rows)]
    evo+=["","### 显式调度是否值得",""]
    for old,new in (("v0","v1"),("v1","v2")):
        gains=[]
        for i,(b,n,c) in enumerate(CASES):
            for suffix in ("split","fused"):
                a=summary(training,i,"fwd_bwd",old+"_"+suffix)[0]
                z=summary(training,i,"fwd_bwd",new+"_"+suffix)[0]
                gains.append((100*(1-z/a),f"B{b} N{n} {'因果' if c else '非因果'} {suffix}"))
        worst,best=min(gains),max(gains)
        evo.append(f"- {old} → {new} 的前反向耗时降幅最大为 {best[0]:+.2f}%（{best[1]}），最小为 {worst[0]:+.2f}%（{worst[1]}）。负值表示变慢。")
    evo+=["","### 同一批 4K 的资源核对","",
          "前向按分离路线列一次。寄存器按线程计，smem 为每 CTA 静态与动态之和。"
          "建表时同时检查每个新入口的 spill 和 NCU 样本的 local 流量。",""]
    rows=[["版本","核","寄存器","共享 B","活跃 warp %","long scoreboard %"]]
    for file,pos,name in (("ncu",0,"前向"),("ncu",2,"dKV"),("ncu",3,"dQ"),("fused",3,"融合梯度")):
        r=sample(DIR/"v0_e06_baseline"/f"{file}.csv",pos)
        rows.append(["v0 · M1",name,*r[1:5]])
    for ver,mode,name,cta,regs,static,dynamic,active,wait,*_ in resources_table:
        if (mode=="ncu" and name in {"前向","dQ","dKV"}) or name in {"融合梯度","D256 前向"}:
            rows.append([ver,name,regs,int(static)+int(dynamic),active,wait])
    evo+=list(table(rows))+list(experiments())
    return "\n".join(doc)+"\n","\n".join(evo)+"\n"


if __name__=="__main__":
    report,comparison=render()
    if "--write" in sys.argv:
        (ROOT/"doc/M2.md").write_text(report)
        ledger=ROOT/"src/flashattention/EVOLUTION.md"
        prefix=ledger.read_text().split("## M2 · 同一输入下的版本对照")[0].rstrip()
        ledger.write_text(prefix+"\n\n"+comparison)
    else:
        print(report,end="")
