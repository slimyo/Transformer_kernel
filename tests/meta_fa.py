"""CPU 上用 Meta 复核三版 schema、输出维度与非法视图，数值对拍单独在实卡运行。"""
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from transformer_kernel import get_ops

def tensors(n, h, d, dtype=torch.bfloat16):
    return torch.empty((2,h,n,d),device="meta",dtype=dtype).transpose(1,2)

for tag in ("v0","v1","v2"):
    ops=get_ops(tag)
    q,k,v=[tensors(n,1,64).squeeze(2) for n in (197,259,259)]
    o,z=ops.flash_fwd(q,k,v,True)
    assert o.shape==q.shape and z.shape==q.shape[:-1] and z.dtype==torch.float
    for fused in (False,True):
        grads=ops.flash_bwd(q,k,v,o,z,q,True,fused)
        assert [x.shape for x in grads]==[q.shape,k.shape,v.shape]

for d in (64,128,256):
    q,k,v=[tensors(100,h,d,torch.half) for h in (16,2,2)]
    o,z=ops.flash_fwd(q,k,v,True)
    assert o.shape==q.shape and z.shape==q.shape[:-1]
    cu=torch.empty(3,device="meta",dtype=torch.int)
    a,b=ops.flash_fwd(q[0],k[0],v[0],True,cu,cu,80,80)
    assert a.shape==q[0].shape and b.shape==q[0].shape[:-1]
    for arg in ((q,k,v,False,cu,None),(q[:,:,:15],k,v),(q[...,::2],k[...,::2],v[...,::2])):
        try:
            ops.flash_fwd(*arg)
        except RuntimeError:
            continue
        raise AssertionError("invalid GQA shape accepted")
print("PASS v0/v1/v2 Meta, packed and strided GQA, negative inputs")
