"""Pure Python geometry and scalar reference, independent of torch/CUDA."""
from math import log2, fsum, inf, isclose

def ceildiv(a,b): return (a+b-1)//b

def plan(B=4,L=131072,D=128,hkv=4,fp8=False,special=True):
    if min(B,L,hkv)<1 or D not in (128,256): raise ValueError('shape')
    base=B*hkv
    if fp8:
        tile=64 if D==128 else 32
        target=70 if L<=2048 else 210 if L>8192 and base>=8 else 140
    elif special and D==128:
        tile=32
        target=70 if L<=2048 else 210 if base>=16 and L>=16384 else 140
    else:
        tile=16
        target=70 if L<=2048 else 140
    n=ceildiv(L,tile)
    S=min(n,max(1,target//base))
    return tile,S,base*S,ceildiv(n,S)

def address(t,table,ps,head=2,hkv=4,D=128,d=24):
    page,row=divmod(t,ps)
    if not (ps in (16,64) and 0<=page<len(table) and 0<=head<hkv and 0<=d<D):
        raise ValueError('bounds')
    phys=table[page]
    if not 0<=phys<len(table): raise ValueError('demo pool')
    return ((phys*ps+row)*hkv+head)*D+d

def page_test(L,ps):
    # One request, unique physical pages. Poison every unused slot.
    n=ceildiv(L,ps)
    table=list(reversed(range(n)))
    mem=[None]*(n*ps)
    for i in range(L):
        p,r=divmod(i,ps)
        mem[table[p]*ps+r]=i
    ids=[mem[address(i,table,ps)//512] for i in range(L)]
    assert ids==list(range(L))
    return table

def trace(lane=19,warp=5,split=1,b=1,hkv=2,ps=16):
    tile,S,grid,per=plan()
    assert 0<=lane<32 and 0<=warp<8 and 0<=split<S and 0<=hkv<4 and 0<=b<4
    tid=32*warp+lane
    half,sub=divmod(lane,16)
    n=2*sub+half
    t=split*per*tile+n
    q=hkv*8+warp
    d=sub*8
    table=page_test(131072,ps)
    return dict(tid=tid,hq=q,copy_rows=(tid//16,tid//16+16),cols=(d,d+7),score=n,
                token=t,page=divmod(t,ps),demo_phys=table[t//ps],K_tid=(n%16)*16+sub,
                pair=lane^16,writer=sub,partial=(b,q,split),merge=(q*2+d//64,b),
                threads=(d%64,d%64+7))

def coverage():
    copy=[(t//16+block,t%16*8+i) for block in (0,16) for t in range(256) for i in range(8)]
    assert len(set(copy))==len(copy)==32*128 and max(copy)==(31,127)
    for valid in range(1,33):
        owners=[2*(l%16)+l//16 for l in range(32)]
        assert sorted(x for x in owners if x<valid)==list(range(valid))
        for d in range(128):
            p=lambda n: (n+1)/528
            v=lambda n: (n+2)*(d-64)
            partial=[fsum(p(n)*v(n) for n in range(h,valid,2)) for h in range(2)]
            assert isclose(sum(partial),fsum(p(n)*v(n) for n in range(valid)),abs_tol=1e-10)
    return '4096 elements · 32 scores · 32 tail sizes · even + odd ✓'

def part(pairs):
    # Scores in log2 units. Return normalized output and base-2 log mass.
    if not pairs: return float('nan'),-inf
    m=max(s for s,v in pairs)
    l=fsum(2**(s-m) for s,v in pairs)
    return fsum(v*2**(s-m) for s,v in pairs)/l,m+log2(l)

def merge(parts):
    kept=[(z,o) for o,z in parts if z!=-inf]
    if not kept: raise ValueError('empty request')
    return part(kept)[0]

def vector_error(L=65,ps=16,S=4,D=128):
    """Check one complete Q group against an independent dense FP64 softmax."""
    from math import exp, log2, sqrt
    from random import Random
    if L<1 or S<1 or ps not in (16,64) or D not in (128,256):
        raise ValueError('shape')
    rng=Random(21)
    vec=lambda:[rng.uniform(-1,1) for _ in range(D)]
    kv=[(vec(),vec()) for _ in range(L)]
    table=list(range(ceildiv(L,ps)))
    rng.shuffle(table)
    pool=[None]*(ps*len(table))
    for i,row in enumerate(kv):
        pool[table[i//ps]*ps+i%ps]=row
    block=32 if D==128 else 16
    span=ceildiv(ceildiv(L,block),S)*block
    worst=0
    for _ in range(8):
        q=vec()
        dot=lambda k:fsum(x*y for x,y in zip(q,k))/sqrt(D)
        scores=[dot(k) for k,v in kv]
        m=max(scores)
        weights=[exp(x-m) for x in scores]
        total=fsum(weights)
        ref=[fsum(w*v[d] for w,(k,v) in zip(weights,kv))/total for d in range(D)]
        partial=[]
        for start in range(0,S*span,span):
            rows=[pool[address(i,table,ps,0,1,D,0)//D] for i in range(start,min(start+span,L))]
            zscores=[dot(k)*log2(exp(1)) for k,v in rows]
            partial.append([part([(s,v[d]) for s,(k,v) in zip(zscores,rows)]) for d in range(D)])
        out=[merge(col) for col in zip(*partial)]
        worst=max(worst,max(abs(a-b) for a,b in zip(ref,out)))
    return worst


def fp8_trace(lane=21, dg=0, D=128):
    """Track (token, d) byte labels through PV, without emulating the numeric MMA."""
    if D not in (128,256) or not 0 <= lane < 32 or not 0 <= dg < D//32:
        raise ValueError("invalid head width, lane or column group")
    g,t = divmod(lane,4)
    tokens = (2*t,2*t+1,8+2*t,9+2*t)
    columns = range(32*dg+4*g,32*dg+4*g+4)
    # Two uint32 words, each from one token. The low nibble chooses the first byte.
    def permute(rows,selector):
        src = [(r,d) for r in rows for d in columns]
        return tuple(src[(selector >> (4*i)) & 7] for i in range(4))
    pairs = []
    for rows in (tokens[:2],tokens[2:]):
        for mask in (0x5140,0x7362):
            word = permute(rows,mask)
            pairs.extend((word[:2],word[2:]))
    output = tuple(32*dg+4*(2*t+e)+j for e in range(2) for j in range(4))
    return dict(head=g, scores=tokens, v_cols=tuple(columns), b_pairs=pairs, o_cols=output)
