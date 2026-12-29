"""无设备验证版本路由、Meta 形状、2-bit 轴号与不可接受的输入。"""
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from transformer_kernel import get_ops,mrope_axis_mask

def rejected(op,*args):
    try:
        op(*args)
    except (RuntimeError,ValueError):
        return
    raise AssertionError(op)


def main():
    v0,v1,v2 = (get_ops(v) for v in ("v0","v1","v2"))
    assert get_ops() is v2 and v0.fused_qk_rmsnorm_mrope_paged_kv_quant_append_out is None
    assert len({v.paged_decode_fwd for v in (v0,v1,v2)})==3
    assert len({v.paged_decode_fp8_fwd for v in (v0,v1,v2)})==3
    assert v1.fused_qk_rmsnorm_mrope_paged_kv_quant_append is v2.fused_qk_rmsnorm_mrope_paged_kv_quant_append
    # (1) 逐位解码 Python 打包值，包括 bit 63。覆盖所有总和为 32 的分配。
    for t in range(33):
        for h in range(33-t):
            w = 32-t-h
            for inter in (True,False):
                mask = mrope_axis_mask((t,h,w),inter)
                axes = [0]*t+[1]*h+[2]*w
                if inter:
                    axes = [0]*32
                    for a,n in ((1,h),(2,w)):
                        for i in range(a,min(32,3*n),3):
                            axes[i] = a
                assert -(1<<63)<=mask<1<<63 and axes==[(mask>>(2*i))&3 for i in range(32)]
    for bad in ((0,32),(-1,32,1),(1.5,20,10.5),(11,11,11)):
        rejected(mrope_axis_mask,bad)

    # (2) 只有 v2 接收草稿轴，任一工作区差一个元素都必须拒绝。
    def tensor(*shape,dt=torch.bfloat16):
        return torch.empty(shape,device="meta",dtype=dt)
    for d in (128,256):
        for m in (1,2,4,8):
            q = tensor(2,m,8,d)
            k = tensor(131,1,1,d)
            bt,l = tensor(2,64,dt=torch.int32),tensor(2,dt=torch.int32)
            po = tensor(3*q.numel(),dt=torch.float32)
            z = tensor(po.numel()//d,dt=torch.float32)
            args = q,k,k,bt,l,torch.empty_like(q),po,z,d**-.5
            v2.paged_decode_fwd(*args,3)
            rejected(v1.paged_decode_fwd,*args,3)
            rejected(v2.paged_decode_fwd,*args[:6],po[:-1],*args[7:],3)
            rejected(v2.paged_decode_fwd,*args[:7],z[:-1],args[8],3)
            kv = k.to(torch.float8_e4m3fn)
            v2.paged_decode_fp8_fwd(q,kv,kv,*args[3:],.02,.01,3)

    # (3) Meta 应与真实 out 入口共用形状校验。空 token 和分离投影也要覆盖。
    for n in (0,17):
        d = 256
        args = [tensor(n,18*d),tensor(d),tensor(d),tensor(3,n,dt=torch.int64),
                tensor(4096,64,dt=torch.float16),tensor(n,dt=torch.int32),tensor(3,16,1,d),tensor(3,16,1,d)]
        q,g = v1.fused_qk_rmsnorm_mrope_paged_kv_quant_append(*args,8)
        assert q.shape==g.shape==(n,8,d)
        write = v2.fused_qk_rmsnorm_mrope_paged_kv_quant_append_out
        assert write(*args,q,g,8) is None
        rejected(write,*args,q,g[:,:,:-1],8)
        qg,k,v = args[0].split((16*d,d,d),dim=1)
        write(qg,*args[1:],q,g,8,axis_mask=mrope_axis_mask((16,8,8),False),k_src=k,v_src=v)
    print("PASS M3 Meta, three routes, 1122 masks, 4D drafts, split sources and zero tokens")


if __name__=="__main__":
    main()
