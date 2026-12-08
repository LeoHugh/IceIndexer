#!/usr/bin/env python3
"""离线跑 longalign_128k 前 N 条，采集 MiniMax-M3.1 indexer 的 q/k。

默认 --stage norm：采集 RMSNorm 之后、RoPE 之前 的 idx_q/idx_k（内部会强制
该层走非融合的 Python norm 路径）；--stage post_rope 则采集送入 sparse ops 的最终值。

不修改 sglang 源码：
  - hook 实现在 minimax_qk_hook/minimax_qk_dump.py；
  - 通过 PYTHONPATH + sitecustomize 注入到所有子进程（TP/PP）；
  - 父进程在 Engine 创建前也显式 install()，兼容 fork 启动。

用法：
  python dump_minimax_m31_qk.py \
      --model /data1/MiniMax-M3.1-Flash \
      --data /home/user1/data/longalign_128k.jsonl \
      --out /data1/minimax_m31_indexer_qk \
      --num-samples 10

注意：128k 序列 × 60 层 × 4 个 idx head（bf16）单条约 7.9GB；10 条约 79GB。
      可用 M3_QK_CAST=fp16、M3_QK_LAYERS=0,30,59 或只采样部分层来减量。
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
HOOK_DIR = os.path.join(HERE, "minimax_qk_hook")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data1/MiniMax-M3.1-Flash")
    ap.add_argument("--data", default="/home/user1/data/longalign_128k.jsonl")
    ap.add_argument("--out", default="/data1/minimax_m31_indexer_qk")
    ap.add_argument("--num-samples", type=int, default=10)
    ap.add_argument("--skip", type=int, default=0, help="跳过前 N 条")
    ap.add_argument("--max-new-tokens", type=int, default=8)
    # 与用户给定的启动配置一致
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--context-length", type=int, default=1048576)
    ap.add_argument("--max-running-requests", type=int, default=1)
    ap.add_argument("--kv-cache-dtype", default="fp8_e4m3")
    ap.add_argument("--chunked-prefill-size", type=int, default=8192)
    ap.add_argument("--mem-fraction-static", type=float, default=0.93)
    # 首个 8k chunk 会触发大量 kernel JIT（本次实测 ~465s），默认 300s watchdog 会误杀
    ap.add_argument("--watchdog-timeout", type=int, default=3600)
    # 采集相关（转成 M3_QK_* 环境变量）
    ap.add_argument(
        "--stage",
        default="norm",
        choices=["norm", "post_rope"],
        help="norm=norm 之后/RoPE 之前（默认）；post_rope=送入 sparse ops 的最终值",
    )
    ap.add_argument("--cast", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--only-prefill", type=int, default=1)
    ap.add_argument("--layers", default="", help='只采这些层，如 "0,30,59"')
    return ap.parse_args()


def iter_samples(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            ids = obj.get("input_ids")
            if ids is None:
                raise SystemExit(
                    f"{path} 的样本没有 input_ids 字段；请确认这是 tokenized 数据集"
                )
            yield ids


def main():
    args = parse_args()

    if os.path.isdir(args.out) and os.listdir(args.out):
        raise SystemExit(
            f"输出目录非空：{args.out}\n"
            "hook 采用追加写，复用旧目录会串数据；请换一个 --out 或先手动清理。"
        )
    os.makedirs(args.out, exist_ok=True)

    # 0) 清掉 DeepSeek indexer 系列的 hook 开关，避免与已有 sitecustomize 冲突
    for key in (
        "INDEXER_QK_OUT_DIR",
        "INDEXER_TRAIN_OUT_DIR",
        "INDEXER_EVAL_OUT_DIR",
        "INDEXER_LOAD_DIR",
        "INDEXER_TOPK_OUT_DIR",
    ):
        if os.environ.pop(key, None) is not None:
            print(f"[warn] unset {key} to avoid deepseek hook conflict", flush=True)

    # 1) 先设置环境变量，再安装 hook / 导入 sglang
    os.environ["M3_QK_OUT_DIR"] = args.out
    os.environ["M3_QK_STAGE"] = args.stage
    os.environ["M3_QK_ONLY_PREFILL"] = str(int(args.only_prefill))
    os.environ["M3_QK_CAST"] = args.cast
    if args.layers:
        os.environ["M3_QK_LAYERS"] = args.layers
    os.environ["PYTHONPATH"] = HOOK_DIR + (
        os.pathsep + os.environ["PYTHONPATH"]
        if os.environ.get("PYTHONPATH")
        else ""
    )
    sys.path.insert(0, HOOK_DIR)

    import minimax_qk_dump

    minimax_qk_dump.install()

    from sglang import Engine

    engine = Engine(
        model_path=args.model,
        tp_size=args.tp,
        trust_remote_code=True,
        context_length=args.context_length,
        max_running_requests=args.max_running_requests,
        kv_cache_dtype=args.kv_cache_dtype,
        chunked_prefill_size=args.chunked_prefill_size,
        mem_fraction_static=args.mem_fraction_static,
        disable_radix_cache=True,
        disable_cuda_graph=True,
        watchdog_timeout=args.watchdog_timeout,
        log_level="info",
    )

    with open(os.path.join(args.out, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    total = 0
    done = 0
    started = time.time()
    samples_log = os.path.join(args.out, "samples.jsonl")

    try:
        for idx, ids in enumerate(iter_samples(args.data)):
            if idx < args.skip:
                continue
            if done >= args.num_samples:
                break
            if len(ids) > args.context_length:
                print(f"[skip] sample {idx} len={len(ids)} > context_length", flush=True)
                continue

            rid = f"sample{idx:03d}"
            total += len(ids)
            print(
                f"[run ] sample={idx} rid={rid} prompt_tokens={len(ids)}",
                flush=True,
            )
            t0 = time.time()
            out = engine.generate(
                input_ids=ids,
                rid=rid,
                sampling_params={
                    "max_new_tokens": args.max_new_tokens,
                    "temperature": 0.0,
                    "ignore_eos": True,
                },
            )
            text = out.get("text", "") if isinstance(out, dict) else str(out)
            cost = time.time() - t0
            with open(samples_log, "a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "sample": idx,
                            "rid": rid,
                            "prompt_len": len(ids),
                            "elapsed_s": round(cost, 2),
                            "text": text[:200],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            print(
                f"[done] sample={idx} {cost:.1f}s out={text[:80]!r}", flush=True
            )
            done += 1
    finally:
        print(
            f"[exit] samples={done} tokens={total} elapsed={time.time() - started:.1f}s "
            f"out={args.out}",
            flush=True,
        )
        engine.shutdown()


if __name__ == "__main__":
    main()
