"""一份页池，四个执行器。所有静态 workspace 和页索引都在计时之前构造。"""
import torch
from bench.m3.decode import Paged, steps
from bench.flashdecoding.correctness import FlashInferBackend, TritonBackend


def metadata(case, q):
    b, m, p = case.batch, case.rows, case.page
    n = case.history + m
    count = (n + p - 1) // p
    arange = lambda x: torch.arange(x, device=q.device, dtype=torch.int32)
    table = arange(count * b).view(b, count)
    k, v = case.pools[0]
    return dict(q=q, h_q=case.h, h_kv=case.hk, head_dim=256, page_size=p, block_table=table,
                sm_scale=1 / 16, k_scale=1., v_scale=1., kv_lens_list=[n] * b,
                kv_lens=table.new_full((b,), n), fi_indptr=arange(b + 1) * count,
                fi_indices=table.flatten(), fi_last_page_len=table.new_full((b,), (n - 1) % p + 1),
                triton_indptr=arange(b + 1) * n,
                triton_indices=(arange(b)[:, None] * (count * p) + arange(n)).flatten(),
                k_cache=k, v_cache=v)


def plan(case, tag):
    b, m, h = case.batch, case.rows, case.h
    q = case.q.view(b, m, h, 256) if m > 1 else case.q
    args = metadata(case, q)
    if tag == "v2":
        op = Paged()
        op.plan(args)

        def run(query, k, v):
            return op.run(dict(args, q=query.view_as(q), k_cache=k, v_cache=v)).view_as(query)
        return run
    if tag == "xqa":
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache
        assert case.page == 16 and m in (1, 2)
        work = torch.zeros(128 << 20, device=q.device, dtype=torch.uint8)
        out = torch.empty_like(case.q)
        # M=2 时两行的草稿位分别为 01 和 11。历史窗口对两行都完全可见。
        mask = None if m == 1 else torch.tensor([[1, 0], [3, 0]], device=q.device,
                                                 dtype=torch.uint16).repeat(b, 1, 1)

        def run(query, k, v):
            trtllm_batch_decode_with_kv_cache(
                query, (k, v), work, args["block_table"], args["kv_lens"], case.history + m,
                1 / 16, 1., out=out, kv_layout="NHD", backend="xqa", q_len_per_req=m, mask=mask)
            return out
        return run
    if tag == "tc" and m == 2:
        # 一次处理两行的 tensor-core paged causal prefill。右下对齐正好实现 Target Verify。
        import flashinfer
        buf = torch.empty(128 << 20, device=q.device, dtype=torch.uint8)
        op = flashinfer.BatchPrefillWithPagedKVCacheWrapper(buf, kv_layout="NHD", backend="fa2")
        out = torch.empty_like(case.q)
        qo = torch.arange(b + 1, device=q.device, dtype=torch.int32) * m
        op.plan(qo, args["fi_indptr"], args["fi_indices"], args["fi_last_page_len"],
                h, case.hk, 256, case.page, causal=True, sm_scale=1 / 16, q_data_type=q.dtype,
                kv_data_type=args["k_cache"].dtype)

        def run(query, k, v):
            op.run(query, (k, v), out=out, k_scale=1., v_scale=1.)
            return out
        return run
    assert tag in ("triton", "tc")
    calls = []
    for meta in steps(args):
        backend = TritonBackend() if tag == "triton" else FlashInferBackend(True)
        backend.plan(meta)
        calls.append((backend, meta))

    def run(query, k, v):
        outputs = []
        for i, (backend, meta) in enumerate(calls):
            # M3 的单层 Triton plan 持有扁平视图。切换层时必须重绑，避免读回第 0 层。
            if tag == "triton":
                backend._state.update(k_flat=k.flatten(0, 1), v_flat=v.flatten(0, 1))
            x = query.view(b, m, h, 256)[:, i].contiguous()
            outputs.append(backend.run(dict(meta, q=x, k_cache=k, v_cache=v)))
        return outputs[0] if m == 1 else torch.stack(outputs, dim=1).view_as(query)
    return run
