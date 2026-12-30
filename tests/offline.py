import ast, hashlib, json, sys, re
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from scripts import lab,measure as m

def rejects(fn):
    try:fn()
    except ValueError:return
    raise AssertionError('negative control accepted')

def check_lab():
    h,p,s=m.groups()
    assert [[x['median_us'] for x in g] for g in (h,p,s)]==[
        [1972.224,1374.208,686.08],[311.296,120.832,133.12,102.432],[18.432,24.576]]
    g=m.graph()
    assert (g['sglang_cute_v2_32l_us'],g['sglang_flashinfer_tc_32l_us'])==(5535.7,5536.8)
    assert m.sweep()[0][1]<m.sweep()[0][2] and all(b>x for _,b,x in m.sweep()[1:])
    for bad in [dict(m.H,B=1),dict(m.H,dtype='fp16')]:
        rejects(lambda:m.one([h[1]],**bad,kv_dtype=m.Q))
    rejects(lambda:m.one([h[1]],**m.H,kv_dtype=m.X))
    rejects(lambda:m.one([h[1]]*2,**m.H,kv_dtype=m.Q))
    rejects(lambda:m.point(m.H,m.BASE,'triton',m.X))
    for key in ['speed_ref_only','fallback']:
        assert not m.valid(dict(m.read(m.MMA)['backends']['cute_v2'],**{key:True}),'cute_v2')
    for x in h+p:
        c=m.read(x['run'])['backends'][x['backend']]['correctness']
        assert c['cuda_graph_passed'] and (x in p or c['torch_compile_passed'])
    for i in range(6):
        metrics=m.profile(i)
        assert metrics[0]==('128' if i==4 else '140')
    assert m.profile(3)[5:7]==['0','0'] and m.profile(0)[4]=='82393'
    from scripts.decode_report import recorded_kernel
    def blob(data):
        return hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
    assert blob(recorded_kernel())=='7fa79a624c76566de2e00137f4a889f1c90d13e1'
    rejects(lambda:lab.address(16,[0],16))
    rejects(lambda:lab.address(0,[2],16))
    rejects(lambda:lab.merge([lab.part([])]))
    a,b=lab.part([(0,0)]),lab.part([(3,10)])
    assert abs(lab.merge([b,lab.part([]),a])-80/9)<1e-12
    assert abs((a[0]+b[0])/2-80/9)>3
    lab.coverage()
    t = lab.trace()
    assert (t['tid'],t['hq'],t['score'],t['K_tid'],t['merge'])==(179,21,7,115,(42,1))
    assert lab.address(10119,lab.page_test(131072,16),16)==61927192
    assert lab.plan()==(32,13,208,316)
    for d in (128,256):
        for ps in (16,64):
            for L in (1,17,33,65):
                assert lab.vector_error(L,ps,5,d)<1e-12
    assert lab.trace()['token']==10119
    print('PASS  evidence rows, counterexamples, 16 dense vs paged vector cases')

def check_fd_history():
    from scripts.fd_history import SOURCES, plan, tile, verify
    verify()
    # 固定历史驱动的三个示例，防止误把 v0 的策略套到 E01 或 E03。
    assert [plan(v,1,2,256,32768) for v in SOURCES] == [64,64,105,70,70,70,70,70]
    assert [plan(v,4,4,128,131072) for v in SOURCES] == [64,64,18,8,13,13,13,13]
    assert plan("e03",1,2,256,32769)==140
    assert plan("e03",1,70,256,32769)==1
    assert plan("e04",1,2,256,2048)==35
    assert plan("e05a",4,4,128,16383)==8
    assert plan("e05a",4,4,128,16384)==13
    rejects(lambda:plan("e05a",4,4,128,131072,True))
    rejects(lambda:plan("e01",1,2,256,0))
    for tag in SOURCES:
        for d in (128,256):
            for fp8 in ([False,True] if tag in ("e05b1","e05b","e06") else [False]):
                step=tile(tag,d,fp8)
                assert step == ((64 if d==128 else 32) if fp8 else
                                (32 if d==128 and tag not in ("e01","e02","e03","e04") else 16))
                for length in (1,15,16,17,31,32,33,63,64,65,2048,2049,8192,8193,131072):
                    splits=plan(tag,4,4,d,length,fp8)
                    assert 1 <= splits <= min(256,(length+step-1)//step)
                    if tag in ("e05b1","e05b","e06"):
                        assert splits==lab.plan(4,length,d,4,fp8)[1]
    print("PASS  historical split policies and transition lengths")


def check_fp8_layout():
    # Track the bytes supplied to B and the output elements returned in C.
    for D in (128,256):
        v,o = [],[]
        for lane in range(32):
            for dg in range(D//32):
                x = lab.fp8_trace(lane,dg,D)
                for pair in x['b_pairs']:
                    (r,d),(s,e) = pair
                    assert s == r+1 and d == e
                    v.extend(pair)
                o.extend((x['head'],d) for d in x['o_cols'])
        assert sorted(v) == [(r,d) for r in range(16) for d in range(D)]
        assert sorted(o) == [(g,d) for g in range(8) for d in range(D)]
    example = lab.fp8_trace()
    assert example['scores'] == (2,3,10,11)
    assert example['b_pairs'][0] == ((2,20),(3,20))
    assert example['o_cols'] == tuple(range(8,16))
    print('PASS  FP8 byte labels, PV operand and accumulator coverage for D128 and D256')


def static_review():
    for tree in ('src','bench','tests','scripts','transformer_kernel'):
        for p in (root/tree).rglob('*'):
            if p.suffix in ('.cu','.cuh','.cpp','.py'):
                code=p.read_text()
                assert not re.search(r'/data[0-9]+/', code),p
                if p.suffix=='.py':ast.parse(code)
    for op,v,files in (
        ("flashattention","v0_e06_baseline",("forward.cu","backward.cu","tiles.cuh")),
        ("flashdecoding","v0_e06_paged_baseline",("flash_decoding_cute.cu",))):
        directory=root/'src'/op
        for name in files:
            assert (directory/name).read_bytes()==(directory/"versions"/v/name).read_bytes()
    fd=root/'src/flashdecoding'
    cu=(fd/'flash_decoding_cute.cu').read_text()
    py=(root/'bench/flashdecoding/correctness.py').read_text()
    for op in ('paged_decode_fwd','paged_decode_fp8_fwd'):
        assert 'cute_flashdecoding' in py and op in py and cu.count('m.impl("'+op+'"')==2
    assert 'getCurrentCUDAStream' in cu and 'TORCH_LIBRARY(cute_flashdecoding' in cu
    build=(root/'CMakeLists.txt').read_text()
    assert '80;89;90;120' in build and 'get_device_capability' in build
    assert 'CMAKE_CUDA_ARCHITECTURES' in build and (root/'setup.py').is_file()
    # Extract only the two pure host arithmetic functions. No module import or benchmark.
    for name,path in [('_choose_splits','correctness.py'),('_choose_v2_splits','sglang_backend_v2.py')]:
        node=next(x for x in ast.walk(ast.parse((root/'bench/flashdecoding'/path).read_text()))
                  if isinstance(x,ast.FunctionDef) and x.name==name)
        assert all(isinstance(x.func,ast.Name) and x.func.id in ('min','max') for x in ast.walk(node) if isinstance(x,ast.Call))
        space={'__builtins__':dict(min=min,max=max,bool=bool,int=int)}
        exec(compile(ast.Module(body=[node],type_ignores=[]),name,'exec'),space)
        for d in [128,256]:
            for fp in [False,True]:
                for B in (1,2,4,8,64):
                    for L in (1,17,2048,2049,8192,8193,16383,16384,131072):
                        args=(B,4,d,L,fp)
                        if name=='_choose_splits':args=(type('Plan',(),{'split_mode':'v2'})(),)+args
                        assert space[name](*args)==lab.plan(B,L,d,4,fp)[1],args
    for path, names in [('flashattention/ops.cpp',('flash_fwd','flash_bwd')),
                        ('fused_ops/versions/v0_block_smem_naive_fused/append.cu',
                         ('fused_qk_rmsnorm_mrope_paged_kv_quant_append',))]:
        src=(root/'src'/path).read_text()
        assert path in build and 'getCurrentCUDAStream' in src
        assert all(src.count('m.impl("'+name+'"')==2 for name in names)
    print('PASS  source paths, Python syntax, registration, 360 split-plan comparisons')

def check_records():
    from scripts import flash_report as fa, decode_report as fd, validation_report as current
    from scripts import v0_report as v0
    items = m.manifest()
    files = {p for p in (root/'records').rglob('*') if p.is_file()}
    assert files == {root/x['path'] for x in items} | {root/'records/manifest.json'}
    for tool in ("memcheck","racecheck","synccheck"):
        ok = '0 hazards displayed (0 errors, 0 warnings)' if tool=='racecheck' else 'ERROR SUMMARY: 0 errors'
        for log in (root/f'records/flashattention/{tool}_fixed.log',current.EVIDENCE/f'{tool}.log'):
            txt=log.read_text()
            assert ok in txt and "PASS" in txt
    for name, fn in [('VALIDATION',current.report),('FLASH_RESULTS',fa.report),('DECODE_FOCUS',fd.report),('DECODE_RESULTS',m.result)]:
        assert (root/f'doc/{name}.md').read_text() == fn(), name
    text = v0.report()
    assert (root/"doc/M1.md").read_text() == text
    for op,table in v0.evolution_tables(text):
        history=(root/"src"/op/"EVOLUTION.md").read_text()
        if op in ("flashdecoding","fused_ops"):
            history=history.split("## v1_",1)[0].rstrip()+"\n"
        if op=="flashattention":
            history=history.split("## v1_kv_pipe_reg_diet",1)[0].rstrip()+"\n"
        assert history.endswith(table),op
    from scripts import m2_report as m2
    report,table=m2.render()
    assert (root/"doc/M2.md").read_text()==report
    assert (root/"src/flashattention/EVOLUTION.md").read_text().endswith(table)
    from scripts import m3_report as m3
    report,tables=m3.render()
    assert (root/"doc/M3.md").read_text()==report
    for op,table in tables:
        assert (root/"src"/op/"EVOLUTION.md").read_text().endswith(table)
    # 抽一项破坏计时、图回写判定和容差。确认脚本不会把失败样本塞回可比集合。
    rows=m3.matrix(m3.FD,True)
    assert len(rows)==104 and len(m3.matrix(m3.OP,False))==36
    point=next(iter(rows.values()))["v2"]
    n=len(point["cold"])
    rejects(lambda:m3.events(dict(point,cold=point["cold"][:-1]),True,n))
    rejects(lambda:m3.events(dict(point,post=point["post"][:1]),True,n))
    rejects(lambda:m3.events(dict(point,pre=dict(point["pre"],tol=.02)),True,n))
    # 证据自检。少一次事件、越过 FP16 容差或把峰值口径换掉，都必须拒绝。
    gate=m2.read(m2.RAW/"prefill_0.json")["points"][5]
    assert gate["dtype"]=="fp16"
    check=gate["checks"]["v2"]
    rejects(lambda:m2.gqa_error(dict(check,o_abs=.0021),"fp16",True))
    rejects(lambda:m2.gqa_error(dict(check,lse2_abs=.0051),"fp16",True))
    event=gate["fwd"]["v2"]
    count=4*8*256*(512*513//2)
    m2.events(event,count)
    rejects(lambda:m2.events(dict(event,us=event["us"][:-1]),count))
    rejects(lambda:m2.events(dict(event,mfu_pct=0),count))
    rejects(lambda:m2.validate_index(list(reversed(m2.trials("train")))))
    check = v0.read(v0.PREP/"correctness.json")
    check["cases"].pop()
    rejects(lambda:v0.verify_append(v0.read(v0.PREP/"bench.json"),check))
    row = current.read("fp8_full")["backends"]["cute_v2"]["points"][-1]
    row["post"]["passed"] = False
    rejects(lambda:current.check_events(row, rounded=True))
    row["post"]["passed"] = True
    row["us"].pop()
    rejects(lambda:current.check_events(row, rounded=True))
    run = fa.load()[-1]
    run['points'][0]['fwd']['cpp']['us'].pop()
    rejects(lambda:fa.verify(run))
    decode = json.loads((root/'records/flashdecoding/correctness.json').read_bytes())
    assert [r['kv_dtype'] for r in decode]==['same','fp8_e4m3']
    assert all(r['passed'] and len(r['cases'])==18 and r['cuda_graph_passed']
               and r['torch_compile_passed'] for r in decode)
    print(f"PASS  {len(items)} artifacts, M1–M3 and historical reports, historical hashes, unchanged decode instructions and recorded checks")


def check_m4():
    from scripts import m4_report as m4
    full, overview = m4.render()
    assert (root/"doc/M4.md").read_text() == full
    assert (root/"README.md").read_text().split(m4.MARK)[1] == "\n" + overview
    # 窗口外的时钟、超限的 MFU、截断的生成序列和不合格的误差均须拒绝。
    data = json.loads((m4.RAW/"prefill.jsonl").read_text().splitlines()[0])
    data["forward"]["clocks"][0][0] = 0
    rejects(lambda: m4.rate(data, "forward", "v2"))
    data["forward"]["clocks"][0][0] = data["forward"]["start"]
    data["forward"]["us"]["v2"] = [0.01]*30
    rejects(lambda: m4.rate(data, "forward", "v2"))
    rejects(lambda: m4.first_delta([1]*64, [1]*63))
    rejects(lambda: m4.validate_error(dict(max_abs=.01, cosine=1., rel_l2=.05)))
    assert m4.first_delta([1]*64, [1]*63+[2]) == 63
    for file in [root/"README.md", *[p for folder in ("doc", "src", "bench", "tests", "scripts", "records/qwen4")
                                     for p in (root/folder).rglob("*") if p.is_file()]]:
        if file.suffix in {".md",".html",".sh",".json",".jsonl",".csv",".py",".cu",".cuh",".cpp"}:
            assert not re.search(r"/(?:data[0-9]+|home|mnt)/", file.read_text()), file
    print("PASS  M4 resources, clocks, prefill, real weights, 10+1 layers, TP2 streams and negative controls")


def check_walkthroughs():
    """核对长篇清单和正文的对应关系。摘录内容由 check_docs 逐段与源码比对。"""
    coding = root / 'doc/coding'
    matrix = (coding / 'README.md').read_text()
    tracks = (
        ('flashattention', 'FA', 'A', range(3, 9)),
        ('flashdecoding', 'FD', 'B', (*range(3, 11), 12, 13, 14, 15)),
        ('fused_ops', 'FU', 'C', (2, 6, 7)),
    )
    covered, labs = set(), set()
    for op, prefix, series, chapters in tracks:
        folder = coding / op
        index = (folder / 'README.md').read_text()
        for n, i in enumerate(chapters, 1):
            key = f'{prefix}-{series}{n:02}'
            path = folder / f'{prefix}{i:02}.md'
            text = path.read_text()
            prose = re.sub(r'```.*?```', '', text, flags=re.S)
            han = len(re.findall(r'[\u4e00-\u9fff]', prose))
            assert len(text) >= 24206 and han >= 4889, (path, len(text), han)
            assert key in index and key in prose, path
            assert len(set(re.findall(r'!\[.*?\]\(([^)]+\.svg)\)', prose))) >= 4, path
            qa = prose.split('## 8 面试追问与答题要点')[1].split('### 90 秒口述')[0]
            questions = re.findall(r'^\d+\. \*\*(.+?)\*\*', qa, flags=re.M)
            assert len(set(questions)) >= 15 and '### 90 秒口述' in prose, path
            assert '<details>' in prose and '</details>' in prose, path

            # 仅检查语法。普通离线测试不执行 Markdown 中的任意代码。
            [title] = re.findall(r'^### 白板实验 · (.+)$', prose, re.M)
            lab = text.split('### 白板实验 · ')[1].split('```python\n')[1].split('\n```')[0]
            tree = ast.parse(lab, filename=str(path))
            assert any(isinstance(node, ast.Assert) for node in ast.walk(tree)), path
            assert lab not in labs, path
            labs.add(lab)

            refs = re.findall(r'\]\(([^)\n]+)#L\d+-L\d+\)\n\n```\w+', text)
            # E05b 保留在历史快照里，不能让后继的 v0 代替它通过覆盖检查。
            expected = ('/tests/fixtures/20261227/src/flashdecoding/flash_decoding_cute.cu'
                        if key == 'FD-B08' else f'/src/{op}/versions/')
            assert any(expected in ref for ref in refs), path
            covered.update((folder / ref).resolve() for ref in refs)
            [row] = [line for line in matrix.splitlines() if line.startswith(f'| {key} |')]
            assert f'({op}/{path.name})' in row, path
            summary = f'| {title} | {len(text)} | {han} | {len(refs)} |'
            assert row.endswith(summary), (path, summary)
    for src in (root / 'src').glob('*/versions/*/*'):
        if src.suffix in {'.cu', '.cuh', '.cpp'}:
            assert src.resolve() in covered, src
    print(f'PASS  {len(labs)} CuTe walkthroughs, chapter counts, exercises, Q&A and version coverage')



def check_docs():
    from textwrap import dedent
    import xml.etree.ElementTree as ET
    docs=root/'doc'
    assert all(len(list((docs/d).glob("*.md")))>=8 for d in ("study","coding"))
    # 按真实课程核对入口，兼容页 C01–C08 不能替代版本专题。
    study = (docs/'study/README.md').read_text()
    for i in range(1, 22):
        [chapter] = (docs/'study').glob(f"S{i:02}*.md")
        assert f"({chapter.name})" in study, chapter
    for name, prefix, count in (("flashattention","FA",10),("flashdecoding","FD",17),("fused_ops","FU",9)):
        folder = docs/'coding'/name
        index = (folder/'README.md').read_text()
        for i in range(count):
            chapter = folder/f"{prefix}{i:02}.md"
            body = chapter.read_text()
            assert f"({chapter.name})" in index, chapter
            assert body.index("## 先做决定") < body.index("```") < body.index("## 合上代码推一遍"), chapter
            assert ".svg)" in body and "#L" in body, chapter
    matrix = (docs/'coding/README.md').read_text()
    for src in (root/'src').glob("*/versions/*/*"):
        if src.suffix in {".cu",".cuh",".cpp"}:
            assert f"(../../{src.relative_to(root)})" in matrix, src
    refs=set()
    num=0
    for f in [root/'README.md',root/'practice/README.md',*docs.rglob("*.md"),
              *(root/'src').glob('*/EVOLUTION.md'),root/'src/flashdecoding/versions/history/README.md']:
        text=f.read_text()
        assert text.count('```')%2==0 and '\n@@' not in text,f
        for rel in re.findall(r'\]\(([^ )]+)\)',text):
            if rel.startswith(("http:", "https:")):continue
            path,_,anchor=rel.partition('#')
            p=(f.parent/path).resolve() if path else f
            assert p.exists() and p.is_relative_to(root), (f,rel)
            if p.suffix=='.svg': refs.add(p)
            if anchor.startswith("L"):
                bounds = [int(v[1:]) for v in anchor.split("-")]
                assert 0 < bounds[0] <= bounds[-1] <= len(p.read_text().splitlines()),rel
            elif anchor and p.suffix == ".md":
                headings = re.findall(r"^#+ (.+)", p.read_text(), re.M)
                assert anchor in {re.sub(r"[^\w -]+", "", h.lower()).replace(" ", "-")
                                  for h in headings}, (f, rel)
            elif anchor and p.suffix == ".html":
                assert f'id="{anchor}"' in p.read_text(), (f, rel)
        for path,a,b,body in re.findall(
                r'\]\(((?:\.\./)*[^)\n]+)#L(\d+)-L(\d+)\)\n\n```\w+\n(.*?)\n```',text,re.S):
            src=(f.parent/path).read_text().splitlines()
            assert body==dedent('\n'.join(src[int(a)-1:int(b)])), (f,path,a,b)
            num+=1
    for svg in (docs/'images').glob('*.svg'):
        ET.parse(svg)
        assert svg in refs,svg
    assert num>=200,num
    print(f"PASS  local links, {len(refs)} diagrams, {num} excerpts match source")


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Use python without -O')
    check_lab()
    check_fd_history()
    check_fp8_layout()
    from scripts.m3_schedule import check as check_schedules
    print("PASS  Split-KV intervals and inverse mapping",check_schedules())
    static_review()
    check_records()
    check_m4()
    check_docs()
    check_walkthroughs()
