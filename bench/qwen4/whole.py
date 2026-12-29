"""单后端、单会话，每个启动进程都是新的 SGLang Engine。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def prompt(tokenizer, length):
    # 尾部问题固定，填充在同一用户轮内。按 ID 截断仅操作可重复的填充段。
    start = tokenizer.encode("<|im_start|>user\n", add_special_tokens=False)
    fill = tokenizer.encode("已知三角形有三条边。", add_special_tokens=False)
    end = tokenizer.encode("请用中文回答，三角形有几条边？先写答案再简要解释。"
                           "<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
    return start + (fill * length)[:length - len(start) - len(end)] + end


def request(engine, ids, tokens):
    # TTFT 从发出请求到首个有 token 的流事件，TPOT 只计后续 token 到达。
    ticks, output = [], []
    start = time.perf_counter_ns()
    for item in engine.generate(input_ids=ids, stream=True, sampling_params={
            "temperature": 0, "max_new_tokens": tokens, "ignore_eos": True}):
        arrival = time.perf_counter_ns()
        current = list(item["output_ids"])
        count = item["meta_info"]["completion_tokens"]
        if count <= len(output):
            continue
        # SGLang 可返回累积 ID 或增量 ID。以实际完成数判断，不能把重复 token 当成空事件。
        if len(current) == count:
            assert current[:len(output)] == output
            output = current
        else:
            assert len(current) == count - len(output)
            output.extend(current)
        ticks.append([count, (arrival - start) / 1e6])
    assert len(output) == tokens and ticks[0][0] == 1, (len(output), ticks[:2])
    return dict(ids=output, ticks=ticks, ttft_ms=ticks[0][1],
                tpot_ms=(ticks[-1][1] - ticks[0][1]) / (tokens - 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("route", choices=["triton", "tk", "flashinfer", "qsa"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    repo = Path(os.environ["SGLANG_REPO"]).resolve()
    model = os.environ["QWEN4_MODEL_PATH"]
    trace = args.out.resolve().with_suffix(".trace")
    if "TK_Q4_ROUTE" not in os.environ:
        trace.mkdir(parents=True)
        env = dict(os.environ, TK_Q4_ROUTE=args.route, TK_Q4_TRACE=str(trace),
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
                   PYTHONPATH=os.pathsep.join(map(str, [ROOT/"bench/qwen4/inject", ROOT,
                                                        repo/"python"])))
        os.execve(sys.executable, [sys.executable, "-B", *sys.argv], env)
    assert args.route == os.environ["TK_Q4_ROUTE"]
    # 仅单请求、最多 8192 token。为四条路线设同样的 FlashInfer 预算，
    # 将未使用的默认 384 MiB 空间让给整段 Prefill 的 PLE 临时张量。
    os.environ["SGLANG_FLASHINFER_WORKSPACE_SIZE"] = str(64 << 20)
    import sglang
    from transformers import AutoTokenizer
    assert Path(sglang.__file__).resolve().is_relative_to(repo)
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True, local_files_only=True)
    config = dict(tp_size=2, trust_remote_code=True, ple_offload_embedding=True,
                  attention_backend="flashinfer" if args.route == "flashinfer" else "triton",
                  linear_attn_prefill_backend="flashinfer", linear_attn_decode_backend="flashinfer",
                  mamba_ssm_dtype="bfloat16", mem_fraction_static=.90, disable_radix_cache=True,
                  max_running_requests=1, max_total_tokens=9216, chunked_prefill_size=8192,
                  max_prefill_tokens=8192, cuda_graph_backend_prefill="disabled",
                  disable_custom_all_reduce=True, random_seed=42, stream_interval=1,
                  disable_cuda_graph=args.eager, cuda_graph_max_bs_decode=1)
    if args.route != "qsa":
        config.update(page_size=1, kv_cache_dtype="bf16")
    result = dict(route=args.route, config=config, started=time.time(), cases=[],
                  flashinfer_workspace=int(os.environ["SGLANG_FLASHINFER_WORKSPACE_SIZE"]),
                  sglang=subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"],
                                                 text=True).strip())
    engine = sglang.Engine(model_path=model, **config)
    try:
        for n in ([512, 576, 2048] if args.route == "qsa" else [512, 576, 2048, 8192]):
            ids = prompt(tokenizer, n)
            assert len(ids) == n
            request(engine, ids, 4)
            trials = [request(engine, ids, 64) for _ in range(3)]
            row = dict(n=n, grid=n == 576, trials=trials,
                       prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                       text=tokenizer.decode(trials[0]["ids"]))
            result["cases"].append(row)
            print(args.route, n, row["text"][:100], flush=True)
    finally:
        engine.shutdown()
    result["ended"] = time.time()
    result["workers"] = [json.loads(line) for path in sorted(trace.glob("*.jsonl"))
                         for line in path.read_text().splitlines()]
    for rank in range(2):
        rows = [w for w in result["workers"] if w["rank"] == rank]
        assert {w["layer"] for w in rows if w.get("grid")} == set(range(3, 40, 4))
        if not args.eager:
            assert any(w.get("graph") and w["decode"] for w in rows)
            assert any(w.get("replay") for w in rows)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
