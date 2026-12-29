"""把设备端 Split-KV 调度展开成可以在白板上计算的整数区间。只依赖标准库。"""
from bisect import bisect_right
from itertools import accumulate, product


def intervals(lengths, tile, splits, dynamic):
    """第 b 行给出 [first, stop) 和有效 tile 数，输出工作区保留 B*splits 个槽。"""
    if not lengths or min(lengths)<0 or tile<=0 or not 1<=splits<=1024:
        raise ValueError("invalid schedule")
    batch = len(lengths)
    blocks = [(n+tile-1)//tile for n in lengths]
    if not dynamic or batch==1 or batch>32 or splits==1:
        return [(b*splits,b*splits+max(1,min(n,splits)),n) for b,n in enumerate(blocks)]

    # 一个请求先分一个槽。把余量按累计需求分配，做差后总数一定与预算一致。
    demand = list(accumulate((max(0,n-1) for n in blocks),initial=0))
    budget = min(batch*(splits-1),demand[-1])
    ends = [i+budget*v//max(1,demand[-1]) for i,v in enumerate(demand)]
    return list(zip(ends,ends[1:],blocks))


def check():
    cases = 0
    batches = [(64,1025,8192,131072),(0,0,0),(1,),(1,17,0,129),(17,)*32,(17,)*33]
    for lengths,tile,splits,dynamic in product(batches,(16,32,64,128),(1,7,13,52,1024),(False,True)):
        rows = intervals(lengths,tile,splits,dynamic)
        # Stage 2 按请求读取区间。Stage 1 按任务号找第一个 end>task 的请求。
        ends = [end for _,end,_ in rows]
        last = 0
        for b,(start,end,n) in enumerate(rows):
            count = end-start
            assert last<=start<end<=len(rows)*splits and count<=max(1,n)
            last = end
            # 每个任务领取连续 tile，验证没有缝隙或重复。最后一个 tile 可以不完整。
            covered = 0
            for task in range(start,end):
                assert bisect_right(ends,task)==b
                offset = task-start
                assert n*offset//count==covered
                stop = n*(offset+1)//count
                assert n==0 or stop>covered
                covered = stop
            assert covered==n
        if dynamic and len(rows)<=32:
            assert last==min(len(rows)*splits,sum(max(1,n) for _,_,n in rows))
        cases += 1
    return cases


if __name__=="__main__":
    lengths = [64,1025,8192,131072]
    for enabled in (False,True):
        print("dynamic",enabled)
        for n,(a,b,tiles) in zip(lengths,intervals(lengths,64,13,enabled)):
            print(f"L={n:6d}   tiles={tiles:4d}   tasks=[{a:2d},{b:2d})")
    print("PASS schedules",check())
