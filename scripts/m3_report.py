"""M3 离线复算。原始矩阵中的失败点与不支持项都必须保留，逐点判定后才计算比值。"""
import csv
import json
import math
from itertools import product
from pathlib import Path
import re
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.flash_report import require
from scripts.measure import digest,GPU

RAW = ROOT/"records/m3"
FD = ROOT/"records/flashdecoding/m3"
OP = ROOT/"records/fused_ops/m3"
FD_NAMES = ["v0","v1","v2","xqa","tc","fi","triton"]
PREP_NAMES = ["v0","v1","strong","native","native32"]
WINDOWS = ("cold","graph")
MARK = "## M3 · 同输入复测"


def read(p):
    return json.loads(p.read_bytes())


# ================= (1) 以独立笛卡尔积核对每个形状，不能跳过失败的后端 =================
def required(fd):
    if not fd:
        return {(n,h,x) for n,h,x in product((1,2,4,8,16,32,128,1024,4096),(8,16),(False,True))}
    wanted = set()
    for b,x in product((1,4),(False,True)):
        for n in (2048,32768,131072):
            wanted.add(((n,)*b,32,4,128,16,x,1))
        for h,p,n in product((8,16),(1,16,64),(4096,32768,131072)):
            wanted.add(((n,)*b,h,h//8,256,p,x,1))
        for h,m in product((8,16),(2,4)):
            wanted.add(((32768,)*b,h,h//8,256,16,x,m))
    for h,x in product((8,32),(False,True)):
        wanted.add(((64,1025,8192,131072),h,h//8,256 if h==8 else 128,16,x,1))
    return wanted


def events(r,fd,n):
    require(r["status"]=="ok" and len(r["post"])==2,"missing replay")
    for c in [r["pre"],*r["post"]]:
        require(c["passed"] is True and c["tol"]==(.01 if fd else .02),"oracle or tolerance")
        if fd:
            require(c["finite"] and math.isfinite(c["max_abs"]),"decode nonfinite")
        else:
            errors = c["max_abs"]
            require(len(errors)==4 and errors[1]==errors[3]==0 and all(map(math.isfinite,errors)),"gate or V")
    for w in WINDOWS:
        require(len(r[w])==n and all(x>0 and math.isfinite(x) for x in r[w]),"invalid event")


def matrix(folder,fd,learn=False):
    rows = {}
    source = [folder/"learn.jsonl"] if learn else sorted(folder.glob("matrix*.jsonl"))
    for path in source:
        cfg,*items = map(json.loads,path.read_text().splitlines())
        require(cfg["gpu"]==GPU and cfg["flush_mib"]==256 and cfg["layers"]==32
                and cfg["mode"]==("learn" if learn else "matrix") and cfg["rounds"]>=12
                and cfg["kind"]==("decode" if fd else "prep"),"timing protocol")
        for item in items:
            a = item["shape"]
            key = (tuple(a[0]),*a[1:]) if fd else tuple(a)
            require(key not in rows,("duplicate",key))
            results = item["results"]
            names = FD_NAMES+([] if key[-1]==1 else ["v2loop","prefill"]) if fd else PREP_NAMES
            if learn:
                names = ["e01","v0","v1","v2"] if fd else ["naive","v0","v1","strong"]
            require(set(results)==set(names),("missing backend",key))
            for name,r in results.items():
                if r["status"]=="ok":
                    events(r,fd,cfg["rounds"])
                else:
                    require(not any(w in r for w in WINDOWS),"invalid timings on failed backend")
                    if r["status"]=="unsupported":
                        require(fd and key[4]==1 and name in ("xqa","v0") and r["reason"],"unsupported")
                    else:
                        frozen = (not fd and name=="v0" and key==(1024,8,True) and r["status"]=="precision")
                        require((frozen or name in ("xqa","fi","tc","triton","native","native32","strong","prefill")) and
                                r["status"] in ("precision","error") and (r.get("reason") or
                                r.get("pre",{}).get("passed") is False),("unexplained failure",key,name))
            rows[key] = results
    if learn:
        keys = ({((n,),h,h//8,d,16,False,1) for n in (2048,32768) for h,d in ((32,128),(8,256))}
                if fd else set(product((1,16,1024),(8,),(False,True))))
    else:
        keys = required(fd)
    require(set(rows)==keys,("incomplete",keys-set(rows),set(rows)-keys))
    return rows


def resources():
    # (2) 每条独立入口 × 每个架构保留完整的 ptxas 报告。旧 v0 的编译结果不计入新核。
    lines = (RAW/"ptxas.log").read_text().splitlines()
    values = {}
    for i,line in enumerate(lines):
        match = re.search(r"Compiling entry function '([^']+)' for 'sm_(\d+)'",line)
        if not match:
            continue
        name,sm = match.groups()
        require((name,sm) not in values,"duplicate build")
        require("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in lines[i+2],name)
        regs = int(re.search(r"Used (\d+) registers",lines[i+3])[1])
        if name.startswith("_ZN7prep_v1"):
            require("bytes smem" not in lines[i+3],"prep static smem")
        values[name,sm] = regs
    counts = []
    for group,start in [("解码","2fd"),("前处理","7prep_v1"),("E01","8learn_fd"),("拆分","10learn_prep")]:
        keys = {k for k in values if k[0].startswith("_ZN"+start)}
        names = {k[0] for k in keys}
        require(names and keys==set(product(names,("80","89","90","120"))),group)
        regs = [values[s,"120"] for s in names]
        counts.append([group,len(names),len(keys),f"{min(regs)}–{max(regs)}"])
    require([row[1] for row in counts]==[26,12,8,22] and len(values)==272,"build coverage")
    arches = re.findall(r"\.sm_(\d+)\.cubin", (RAW/"architectures.log").read_text())
    require(len(arches)==60 and all(arches.count(sm)==15 for sm in ("80","89","90","120")),"fatbin")
    before,after = (RAW/"e44-sass.log").read_text().splitlines()
    require(before.split()[0]==after.split()[0] and len(before.split()[0])==64,"SASS changed")
    return counts


def counters(path):
    require("PROFILE_PASS" in Path(str(path)+".log").read_text(),path)
    with path.open() as f:
        units,*rows = csv.DictReader(line for line in f if line.startswith('"'))
    require(rows and units["gpu__time_duration.sum"]=="ns","NCU window")
    def integer(key):
        return int(float(r[key].replace(",","")))
    for r in rows:
        local = [integer(f"l1tex__t_sectors_pipe_lsu_mem_local_op_{op}.sum") for op in ("ld","st")]
        bank = [integer(f"l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_{op}.sum") for op in ("ld","st")]
        smem = [integer(f"launch__shared_mem_per_block_{what}") for what in ("static","dynamic")]
        yield dict(name=r["Kernel Name"],local=local,bank=bank,smem=smem,dram=integer("dram__bytes.sum"),
                   regs=integer("launch__registers_per_thread"),ctas=integer("launch__grid_size"),
                   wait=float(r["smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"]))


def validate():
    for path,token in [("layout_final.log","PASS E01, K/V, sWarpO"),("owners.log","PASS 6144 coordinates"),
                       ("meta.log","1122 masks"),("diag.log","PASS naive 1024 8")]:
        require(token in (RAW/path).read_text(),path)
    for name,sha in read(RAW/"sources.json").items():
        require(digest(ROOT/name)==sha,("source drift",name))
    for tool in ("memcheck","racecheck","synccheck"):
        log = (RAW/f"{tool}.log").read_text()
        token = "0 hazards displayed (0 errors, 0 warnings)" if tool=="racecheck" else "ERROR SUMMARY: 0 errors"
        require(token in log and "PASS M3 quick" in log,tool)
    log = (RAW/"check.log").read_text()
    for token in ("PASS FA M2","PASS 36 decode","PASS fused v0 128","PASS M3 decode","PASS M3 fused","PASS M3 Meta"):
        require(token in log,token)
    test = read(FD/"decode.json")
    require(len(test["full"])==134 and len(test["extra_fd"])==192 and test["rejected"]==34 and test["graph"],"decode")
    require(len(test["retained"])==4 and all(r["passed"] and r["torch_compile_passed"] and
            r["cuda_graph_passed"] and len(r["cases"])==18 for r in test["retained"]),"retained decode")
    for r in test["full"]:
        for tag in ("v1","v2"):
            require(r[tag]["passed"] and r[tag]["finite"] and r[tag]["tol"]==(.01 if r["dt"]=="bf16" else .001),tag)
    require(all(r["passed"] for r in test["extra_fd"]),"extra decode")
    op = read(OP/"fused.json")["fused"]
    require(len(op["rows"])==128 and len(op["extra"])==52 and op["rejected"]==15 and
            op["graph"] and op["compiled"] and len(op["aligned"])==8 and
            all(r["passed"] for r in op["rows"]+op["extra"]+op["aligned"]),"prep")
    return resources()


# ================= (3) 同一轮每个窗口独立取中位数。精度不合格不参与比值 =================
def table(header,rows):
    def line(r):
        return "| "+" | ".join(map(str,r))+" |"
    return [line(header),line(["---"]+["---:"]*(len(header)-1)),*map(line,rows),""]


def timing(row,name,w):
    x = row[name]
    return median(x[w]) if x["status"]=="ok" else None


def cell(row,name):
    if name not in row:
        return "—"
    if row[name]["status"]!="ok":
        return {"unsupported":"不支持","precision":"误差超限","error":"调用失败"}[row[name]["status"]]
    return " / ".join(f"{timing(row,name,w):.3f}" for w in WINDOWS)


def label(k):
    if len(k)==3:
        n,h,x = k
        return f"{h}/{h//8} · T{n} · {'FP8' if x else 'BF16'}"
    lens,h,hk,d,p,x,m = k
    n = lens[0] if len(set(lens))==1 else "混批"
    return f"B{len(lens)} · {h}/{hk} · D{d} · L{n} · P{p} · M{m} · {'FP8' if x else 'BF16'}"


def display(rows,names):
    return table(["形状",*names],[[label(k),*(cell(r,t) for t in names)] for k,r in rows.items()])


def ratios(rows,target,refs,limit):
    out = []
    for name,w in product(refs,WINDOWS):
        ratios = [(timing(row,name,w)/timing(row,target,w),key) for key,row in rows.items() if timing(row,name,w)]
        if not ratios:
            out.append([name,w,0,0,len(rows),"—","—"])
            continue
        low,where = min(ratios)
        out.append([name,w,sum(x>=limit for x,_ in ratios),len(ratios),len(rows),f"{low:.3f}×",label(where)])
    return table(["对照","窗口","达标","可比","应测","最低倍数","最低点"],out)


def micro(fd):
    values = []
    for suffix in ("bf","fp"):
        for tag in (("v0","v1","v2") if fd else ("v1","strong")):
            rows = list(counters((FD if fd else OP)/f"{tag}_{suffix}.csv"))
            require(len(rows)==(2 if fd or tag=="strong" else 1),"launch coverage")
            for i,r in enumerate(rows):
                if fd and tag!="v0":
                    require(("stage1" if not i else "merge_splits") in r["name"],"wrong decode kernel")
                if not fd and (i or tag=="v1"):
                    require(("warp_append" if i else "qwen_append") in r["name"],"append kernel")
                text = lambda a: " / ".join(map(str,a))
                values.append(["BF16" if suffix=="bf" else "FP8",tag,i+1,r["ctas"],r["regs"],
                               text(r["smem"]),text(r["bank"]),text(r["local"]),f"{r['wait']:.2f}",r["dram"]])
    return table(["池","版本","发射","块数","寄存器","共享 B","bank","local","等待 %","DRAM B"],values)


def traffic():
    # 同一形状比较每个实现的完整窗口。strong 包含另一次真正写页的发射。
    lines = []
    traffic = []
    for suffix in ("bf","fp"):
        pool = "BF16" if suffix=="bf" else "FP8"
        base = next(counters(FD/f"v0_{suffix}.csv"))["bank"]
        for tag in ("v1","v2"):
            old,old_merge = counters(RAW/f"e37n_{tag}_{suffix}.csv")
            new,new_merge = counters(FD/f"{tag}_{suffix}.csv")
            decrease = f"{100*(1-new['bank'][0]/base[0]):.2f}%" if suffix=="bf" else "—"
            pair = lambda a: " / ".join(map(str,a))
            lines.append([pool,tag,pair(base),pair(old["bank"]),pair(new["bank"]),decrease,
                          old_merge["bank"][0],new_merge["bank"][0]])
        one,two = [sum(r["dram"] for r in counters(OP/f"{tag}_{suffix}.csv")) for tag in ("v1","strong")]
        traffic.append([pool,one,two,two-one,f"{100*(1-one/two):.2f}%"])
    return (table(["池","版本","v0 读 / 写","E37 读 / 写","本轮读 / 写","较 v0 减少读","E37 合并读","本轮合并读"],lines),
            table(["池","v1 字节","strong 两核字节","减少字节","降幅"],traffic))


def pilot(fd):
    # 开发时的短跑只解释选择依据，禁止用它们填补后面的完整矩阵。
    sample = []
    for trial in ("e33d","e36p"):
        path = RAW/(trial+("_d.jsonl" if fd else "_p.jsonl"))
        cfg,*items = map(json.loads,path.read_text().splitlines())
        require(cfg["kind"]==("decode" if fd else "prep") and cfg["gpu"]==GPU and
                cfg["layers"]==32 and cfg["flush_mib"]==256,"pilot")
        for item in items:
            k = item["shape"]
            if fd:
                if k[1]!=16 or k[4]!=16 or len(k[0])!=4:
                    continue
                target,ref = "v2","tc"
            else:
                if k[0]!=1:
                    continue
                target,ref = "v1","strong"
            r = item["results"]
            for tag in (target,ref):
                events(r[tag],fd,cfg["rounds"])
            sample.append([trial,label(k),cfg["rounds"],cell(r,target),cell(r,ref)])
    require(len(sample)==4,"missing pilot")
    return table(["试验","形状","轮数",target,ref],sample)


def render():
    resources = validate()
    fd,op = matrix(FD,True),matrix(OP,False)
    learn_fd,learn_op = matrix(FD,True,True),matrix(OP,False,True)
    summary = []
    for name,data,folder in (("flashdecoding",fd,FD),("fused_ops",op,OP)):
        brief = [MARK,"","由 [m3_report.py](../../scripts/m3_report.py) 从 [原始数据](../../"+
                 str(folder.relative_to(ROOT))+"/) 生成。时间为冷缓存 / 图重放单层中位数，单位 μs。[完整矩阵与失败项](../../doc/M3.md)",""]
        if name=="flashdecoding":
            focus = {k:r for k,r in data.items() if k[4]==16 and k[-1]==1 and
                     ((k[3]==128 and len(k[0])==4) or (k[1]==8 and len(k[0])==1))}
            brief += display(focus,["v0","v1","v2","tc","triton","xqa"])
        else:
            brief += display({k:r for k,r in data.items() if k[0] in (1,16,4096) and k[1]==8},PREP_NAMES)
        brief += ["以下为开发中的短跑，轮数不同。只用于定位改动的动机，未计入最终门禁。",""]
        brief += pilot(name=="flashdecoding")
        banks,dram = traffic()
        if name=="flashdecoding":
            brief += ["H 的 Stage 1 共享冲突及 Stage 2 读冲突如下。E37 与本轮同时改变了分段和输出布局。",""]+banks
        else:
            brief += ["T4096、16/2 的窗口内 NCU DRAM 读写总量如下，strong 为两次发射之和。",""]+dram
        summary.append((name,"\n".join(brief)))
    doc = ["# M3 分页解码与前处理实测","","[学习起点](NAIVE.md) · [复测](BUILD.md) · "
           "[解码演进](../src/flashdecoding/EVOLUTION.md) · [前处理演进](../src/fused_ops/EVOLUTION.md)","",
           "## 读表","","RTX 5070 Ti，CUDA 13.0，PyTorch 2.14.1+cu130，FlashInfer 0.7.4。"
           "实际执行 sm_120，另三种架构只验证编译。[设备窗口](../records/m3/contexts.log)和"
           "[负载采样](../records/m3/load.csv)包含中止的尝试，矩阵只取通过独立检查的完整批次。","",
           "每格为冷缓存 / 32 次图内重复的单次耗时，单位 μs，越低越好。单次图前写入 256 MiB，"
           "清缓存不计时。32 次图内重复使用相同输入、页表和地址，预热一次后测重放，用时除以 32。"
           "每个形状各后端轮换起跑，按 CUDA Event 样本取中位数。捕获前和两次图重放后都核对 FP32 参考。"
           "分配、页表准备、plan 与 JIT 不计入。这里只测算子，不能推算整模型吞吐。","",
           "所有时间和胜负只绑定该次通过的输出。加速比为对照用时除以候选用时，按未舍入值判定。"
           "误差超限、不支持或调用失败不进入可比数，分母同时列出应测数。横线代表该项不适用。","",
           "## 关键形状的逐点判定","","简历主点 H 为 B4、32/4、D128、L131072、P16。"
           "Qwen4 长序列含两种头配置、两种批量、三种页长、L32768 与 L131072。共同要求 v2 相对 TC 和 Triton 至少 1×。"
           "XQA 和 FI 列给出同一范围内的边界。",""]
    long = {k:r for k,r in fd.items() if k[-1]==1 and len(set(k[0]))==1 and
            ((k[3]==128 and k[0]==(131072,)*4) or (k[3]==256 and k[0][0]>=32768))}
    require(len(long)==50,"focus set")
    doc += ratios(long,"v2",["tc","triton","xqa","fi"],1.)
    for title,subset in (("H",{k:r for k,r in long.items() if k[3]==128}),
                         ("D256 BF16",{k:r for k,r in long.items() if k[3]==256 and not k[5]}),
                         ("D256 FP8",{k:r for k,r in long.items() if k[3]==256 and k[5]})):
        doc += ["### "+title,""]+ratios(subset,"v2",["tc","triton","xqa"],1.)
    doc += ["MTP 按 M 单列。逐步循环不含堆叠开销，列出超过 1× 的点数及最弱点。",""]
    for m in (2,4):
        doc += [f"### M={m}",""]+ratios({k:r for k,r in fd.items() if k[-1]==m},"v2",["v2loop","xqa","prefill"],1.)
    doc += ["### 小批前处理","","T≤32，目标为 v1 相对 SGLang 融合加追加至少 1.4×。",""]
    doc += ratios({k:r for k,r in op.items() if k[0]<=32},"v1",["strong"],1.4)
    doc += ["## 资源与核窗口","","四架构按编译入口计数，寄存器为 sm_120 的每线程范围。"
            "旧 v0 不计入新增核零 spill 检查，低架构回退实例包含在编译数量内。",""]
    doc += table(["组","每架构入口","四架构合计","寄存器"],resources)
    doc += ["NCU 在 H 与 T4096、16/2 上采样，保留窗口内全部发射。共享内存列为静态 / 动态，"
            "bank 为读 / 写冲突次数，local 为读 / 写扇区，等待为 long scoreboard 百分比。"
            "NCU 逐核重放与 Event 计时分开，DRAM 字节不能等同于连续运行时的总线流量。",""]
    doc += micro(True)+micro(False)
    banks,dram = traffic()
    doc += ["### 共享冲突与显存流量","","读取降幅按 H 的 BF16 主核相对本轮 v0 计算。"
            "D128 窄组直接写分段输出，消除了共享 O。D256 路径仍会合并多个 warp，不能外推。",""]
    doc += banks+dram
    doc += ["strong 的两次发射分别重放。减少的字节数描述这次 NCU 采样，不能据此宣称重复实验的统计显著性。","",
            "## 正确性与回归","","解码 v1 和 v2 各核对 36 个保留用例和 134 个完整矩阵点。"
            "新增 192 条检查包括教学版、GQA 1–16、变长与因果草稿，另有 34 个拒绝用例。"
            "前处理核对 128 个保留用例、52 个扩展用例和 8 个对齐特化用例，另有 15 个拒绝用例。"
            "数值对拍与强基线矩阵分别判定。超限的外部后端与 v0 在下面单列。","",
            "[全局回归](../records/m3/check.log)和 [Meta 检查](../records/m3/meta.log)通过。"
            "Compute Sanitizer 在 quick 子集运行 memcheck、racecheck 和 synccheck。"
            "三次均无错误，racecheck 无 hazard。",""]
    doc += ["## 原生 FP8 精度对照","","两种 k32 都动态量化 Q。native1 用 FP16 PV，native2 还把概率乘 448 后转 E4M3。"
            "严格使用原 FP32 参考和逐元素容差，最大绝对误差只做定位。",""]
    tests = read(FD/"ablation.json")["ablation"]
    require(len(tests)==24 and {(r["d"],r["dt"],r["high_mag_qk"],r["tag"]) for r in tests}==
            set(product((128,256),("torch.bfloat16","torch.float16"),(False,True),("v2","native1","native2"))),
            "missing ablation")
    require(all(t["finite"] and t["tol"]==(.01 if t["dt"]=="torch.bfloat16" else .001) and
                (t["tag"]!="v2" or t["passed"]) for t in tests),"precision experiment")
    doc += table(["D","查询","高幅值","路线","最大绝对误差","通过"],
                 [[t["d"],t["dt"].split(".")[-1],int(t["high_mag_qk"]),t["tag"],f"{t['max_abs']:.7g}",
                   "是" if t["passed"] else "否"] for t in tests])
    doc += ["## 解码全矩阵","","BF16 查询。P 为页长，混批为 [64,1025,8192,131072]。"
            "xqa 强制 FlashInfer TRT-LLM XQA，tc 和 fi 分别打开与关闭 Tensor Core 选项，triton 为 SGLang Decode。"
            "P1 保留真实物理页。多查询时 v0、v1、tc、fi、triton 都逐 token 调用，v2loop 为 v2 逐步调用，"
            "prefill 为 FlashInfer FA2 分页因果前向。M1 对照复用 P16、L32768 的单查询行。",""]
    doc += display(fd,FD_NAMES+["v2loop","prefill"])
    doc += ["## 前处理全矩阵","","T 行 BF16 交错投影，D256、旋转 64 列、三轴位置，Gate 直通。"
            "v0 预先将 BF16 表值无损扩为 FP32，v1 调用预分配接口。strong 为 SGLang Triton 融合加独立 CUDA 追加。"
            "native 为 Gemma RMSNorm 和 MRotaryEmbedding 使用的 Triton 旋转，再用相同的追加核。native32 使用同一组 BF16 角度值，在计时前无损扩展成 FP32 表。"
            "两个基线的写页核来自本项目，均执行真实槽位寻址和必要的 FP8 量化。",""]
    doc += display(op,PREP_NAMES)
    doc += ["## 教学对照","","仅使用本轮重实现的原始核，旧 E01 数字见[历史记录](DECODE_RESULTS.md)。",""]
    doc += display(learn_fd,["e01","v0","v1","v2"])+display(learn_op,["naive","v0","v1","strong"])
    return "\n".join(doc),summary


if __name__=="__main__":
    report,tables = render()
    if sys.argv[1:]==["--write"]:
        (ROOT/"doc/M3.md").write_text(report)
        for op,table in tables:
            p = ROOT/"src"/op/"EVOLUTION.md"
            p.write_text(p.read_text().split(MARK,1)[0].rstrip()+"\n\n"+table)
    else:
        sys.stdout.write(report)
