"""Extract historical measurements. No imports from the GPU packages."""
from pathlib import Path
from functools import lru_cache
import csv, json, hashlib, math
ROOT = Path(__file__).resolve().parents[1]
EV = ROOT/'records'
FD = EV/'flashdecoding'
GPU = 'NVIDIA GeForce RTX 5070 Ti'
Q, X = 'bf16','fp8_e4m3'
H = dict(B=4,H_q=32,H_kv=4,D=128,L=131072,page_size=16,dtype=Q)
P = dict(H,B=1,H_q=16,H_kv=2,D=256,L=32768)
GEN='F/E00_v1_d128_regression'
SPEC='F/E05a_d128_spec'
MMA='F/E05b_fp8_cute'
BASE='F/E00_fp8_baselines'
GRAPH='F/E05c_sglang_32l_cg'
H_RUNS=[(GEN,'cute_v1',Q),(SPEC,'cute_v2',Q),(MMA,'cute_v2',X)]
P_RUNS=[('R/'+name,'cute' if i<2 else 'cute_wave70',Q) for i,name in enumerate(
    ['E01_cute_v1','E02_cute_gqa_cpasync','E03_cute_ilp_wave70','E04_cute_zerospill'])]

def check(ok,msg):
    if not ok: raise ValueError(msg)

def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def manifest(root=ROOT):
    items=json.loads((root/'records/manifest.json').read_text())
    seen=set()
    for m in items:
        f=root/m['path']
        check(f.resolve().is_relative_to(root.resolve()) and not f.is_symlink(),f)
        check(f not in seen and digest(f)==m['sha256'],f)
        if m['change']=='原件': check(m['source_sha256']==m['sha256'],f)
        seen.add(f)
    return items

def one(rows,**key):
    found=[r for r in rows if all(r.get(k)==v for k,v in key.items())]
    check(len(found)==1, (key,len(found)))
    return found[0]

def path(name):
    repo,tag=name.split('/')
    return FD/repo/'results'/(tag+'.json')

@lru_cache(None)
def read(name):
    j=json.loads(path(name).read_text())
    check(j['tag']==name.split('/')[1] and j['gpu']==GPU and j['l2_flush_mib']==256,name)
    return j

def valid(b,backend):
    c=b['correctness']
    return (c['backend']==backend and c['passed'] is True and not b.get('speed_ref_only')
            and not b.get('fallback') and bool(c['cases'])
            and all(x['passed'] is True and x['finite'] is True for x in c['cases']))

def budget(B,H_q,H_kv,D,L,kv_dtype,**kw):
    return 2*B*D*(2*H_q+L*H_kv*(1 if kv_dtype==X else 2))

def point(shape,name,backend,kv):
    j=read(name)
    b=j['backends'][backend]
    check((j['warmup'],j['iters'])==(10,30) and valid(b,backend),name+backend)
    c=b['correctness']
    if name.startswith('F/'):
        check(c['kv_dtype']==j['kv_mode']==('same' if kv==shape['dtype'] else X),name)
    rows=b['points']
    if name.startswith('R/'): rows=[{'kv_dtype':r['dtype'],**r} for r in rows]
    r=one(rows,**shape,kv_dtype=kv)
    t=r['median_us']
    check(0<r['p10_us']<=t<=r['p90_us'] and r['cv']>=0 and not r.get('fallback'),r)
    check(budget(**r)==r['eff_bytes'] and abs(r['eff_bw_gb_s']-budget(**r)/1000/t)<.02,r)
    return dict(r,run=name,backend=backend,n=len(c['cases']),copy=j['measured_copy_bw_gb_s'])

def graph():
    g=read(GRAPH)
    r=one(g['cuda_graph_32layer_loop'],num_layers=32,B=4,L=32768,geom=[32,4,128],page_size=16,kv_dtype=X)
    check(g['all_passed'] is True and all(x['passed'] is True for x in g['cuda_graph_32layer_loop']),g['tag'])
    return r

def groups():
    return [[point(shape,*a) for a in runs] for shape,runs in
            [(H,H_RUNS),(P,P_RUNS),(dict(P,L=2048),H_RUNS[1:])]]

def sweep():
    return [(L,*(point(dict(P,L=L),*a)['median_us'] for a in H_RUNS[1:]))
            for L in (2048,8192,32768,65536,131072)]

PROFILES=['F/P1_v1_d128_L128k','F/E05a_d128_L128k','F/E05b1_fp8_d128_L128k',
          'F/E05b_fp8_d128_L128k','R/E02_L32768','R/E04_L32768']
def profile(i):
    repo,n=PROFILES[i].split('/')
    f=FD/repo/'profile'/('ncu_'+n+'.csv')
    with f.open() as fp:
        rows=list(csv.DictReader(line for line in fp if line.startswith('"')))
    kernel=['stage1_v4','stage1_d128_v2','fp8_stage1_mma','fp8_stage1_mma','stage1_v2','stage1_v4'][i]
    first=[r for r in rows if 'flash_decoding_'+kernel+'_kernel' in r['Kernel Name']]
    check(len({r['ID'] for r in first})==1,f)
    expected_grid=['(35, 4, 1)']*4+['(64, 2, 1)','(70, 2, 1)']
    check(all(r['Grid Size']==expected_grid[i] for r in first),f)
    check(one(first,**{'Metric Name':'dram__bytes.sum'})['Metric Unit']=='byte',f)
    def metric(name):
        hit=[r for r in first if name in r['Metric Name']]
        if not hit:return '—'
        check(len(hit)==1,name)
        return hit[0]['Metric Value'].replace(',','')
    return [metric(n) for n in ('launch__grid_size','registers_per_thread','dram__bytes.sum','shared_op_ld.sum',
            'shared_op_st.sum','local_op_ld.sum','local_op_st.sum','stalled_short_scoreboard','sm__throughput')]

def table(headers,rows):
    def row(r):return '| '+' | '.join(map(str,r))+' |'
    return '\n'.join([row(headers),row(['---']*len(headers)),*map(row,rows)])

def result():
    h,p,s=groups()
    ex=[point(shape,name,b,kv) for shape,name,kv in [(H,GEN,Q),(H,BASE,X),(P,'R/E00_baselines',Q)]
        for b in ['triton','flashinfer','flashinfer_tc'] if valid(read(name)['backends'][b],b)]
    g=graph()
    check(len(ex)==8 and not valid(read(BASE)['backends']['triton'],'triton'),'baseline eligibility')
    text=['# 可复算的历史测量','RTX 5070 Ti · 单层 decode · plan 在窗口外 · warmup 10，事件计时 30 次，每次前清 256 MiB。CV 为标准差/均值。n 是同次正确性套件通过例数，未提供每个 timing 点的逐元素检查或全部原始事件。R 依协议补 KV=Q。所有时间单位 μs，带宽为十进制 GB/s。', '## 单算子']
    for title,rows in [('H · 4 × 32/4 × 128，L=131072',h+ex[:5]),('P · 1 × 16/2 × 256，L=32768',p+ex[5:]),('短例 · 同 P，L=2048',s)]:
        text += ['### '+title+'，ps=16，Q/O BF16',table(['原件','backend','KV','n','p10 / 中位 / p90','CV','有效 B','GB/s','copy'],[
           [f"[{r['run']}](../{path(r['run']).relative_to(ROOT)})",r['backend'],r['kv_dtype'],r['n'],
           ' / '.join(str(r[k]) for k in ['p10_us','median_us','p90_us']),r['cv'],r['eff_bytes'],r['eff_bw_gb_s'],r['copy']] for r in rows])]
    text+=['H 中位数比 %.5f、%.5f、%.5f（通用/特化、特化/FP8、通用/FP8）。'%tuple(h[i]['median_us']/h[j]['median_us'] for i,j in [(0,1),(1,2),(0,2)]),
           'F/E00_fp8_baselines 的 Triton 标记 speed_ref_only 且未过严格参考，排除正式比值。FlashInfer TC 表示请求 use_tensor_cores=True，未逐点证明内部实际指令路径。没有 fallback 记录不保证库内部从未换路。',
           '### 短例随 L 改变 · 沿用上表两份原件',table(['L','BF16','E4M3'],sweep()),
           '## 单次 Stage-1 NCU · B=1，F 其余同 H，R 同 P',
           table(['CSV','grid','regs/thread','DRAM B','bank LD','bank ST','local LD','local ST','short %','SM %'],
                 [[f'[{n}](../records/flashdecoding/{n[0]}/profile/ncu_{n[2:]}.csv)',*profile(i)] for i,n in enumerate(PROFILES)]),
           '按 Kernel Name 选 Stage-1 唯一 launch，排除 Stage-2。bank 为 shared conflict 总数，local 为 sector，short 为 short scoreboard stall 占 active warp 百分比，SM 为 sustained elapsed 峰值百分比。— 表示未采集。完整 metric 名及单位见 CSV。不能据此拆分 H 的逐项收益。',
           '## 构造元数据的 32 次 AttentionBackend 图循环',
           f'[原件](../{path(GRAPH).relative_to(ROOT)}) · 同 H 改 L=32768，FP8。表内为整段循环，结果与误差均取同一行。',
           table(['字段','值'],[(k,v) for k,v in g.items() if k.startswith(('sglang','max_err','passed'))]),
           '## 测量文件 SHA-256',*['- '+str(f.relative_to(ROOT))+'  \n  '+digest(f) for f in sorted(FD.glob('*/results/*.json'))+sorted(FD.glob('*/profile/*.csv'))]]
    return '\n\n'.join(text)+'\n'

if __name__=='__main__':
    print(result(),end='')
