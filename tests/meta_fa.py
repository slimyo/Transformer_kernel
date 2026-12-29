"""CPU 上用 Meta 复核三版 schema、输出维度与非法视图，数值对拍单独在实卡运行。"""
# [M2 5070 Ti] B1 4K 因果 BF16 D64，v0 → v1 → v2 融合前反向 387.440 → 273.952 → 205.344 μs。
# dQ 长等待 7.70% → 1.70% → 0.86%。TMA 单线程等待降低此比例，但核时间略升，详见 EVOLUTION.md。
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from transformer_kernel import get_ops

def tensors(n, h, d, dtype=torch.bfloat16):
    return torch.empty((2,h,n,d),device="meta",dtype=dtype).transpose(1,2)

# ================= (1) 只走 dispatcher 的 Meta 分支，不申请设备内存 =================
# 三个 schema 对三维训练给出相同的 O、L2 和梯度形状。数值另见 attention_m2.py。
for tag in ("v0","v1","v2"):
    ops=get_ops(tag)
    q,k,v=[tensors(n,1,64).squeeze(2) for n in (197,259,259)]
    o,z=ops.flash_fwd(q,k,v,True)
    assert o.shape==q.shape and z.shape==q.shape[:-1] and z.dtype==torch.float
    for fused in (False,True):
        grads=ops.flash_bwd(q,k,v,o,z,q,True,fused)
        assert [x.shape for x in grads]==[q.shape,k.shape,v.shape]

# ================= (2) 沿用上面最后绑定的 v2。先验证 4D，再去掉 B 作为 packed =================
# Hq=16 与 Hkv=2 可整除。反例依次缺一个前缀数组、头数不整除、末维步长为 2。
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
