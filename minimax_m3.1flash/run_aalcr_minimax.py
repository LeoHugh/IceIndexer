#!/usr/bin/env python3
"""离线 Engine 跑 AA-LCR（MiniMax-M3.1-Flash），可选注入 indexer 的 pre-RoPE 均值。

与 run_aa_lcr_bench.py 的关系：
  - 数据加载、prompt 拼接、记录格式、断点续跑全部复用 run_aa_lcr_bench；
  - 区别是这里不连 HTTP 服务，而是用 sglang.Engine 在进程内批量生成。

indexer 注入（参考 dsa_indexer_load.py 的 sitecustomize + import hook 方式）：
  - 把 analyze_indexer_qk.py 得到的 final_mean.npz 里 q_mean/k_mean 的前 N 维
    （默认 64）写成常量，覆盖到 `_index_qk_norm()` 的输出上；
  - 后 64 维仍在线投影/归一化计算，RoPE 照常在注入后应用；
  - 注入发生在所有 TP worker 子进程里，父进程只负责调度。

典型用法：
  # 不带注入（baseline）
  python run_aalcr_minimax.py --data <AA-LCR 目录> --out aalcr_base.jsonl --repeats 1 --no-inject

  # 注入前 64 维（每层/每 head 的 10 条样本均值广播）
  python run_aalcr_minimax.py --data <AA-LCR 目录> --out aalcr_inject.jsonl --repeats 1 \
      --qk-mean /data1/minimax_m31_indexer_qk_norm/analysis/final_mean.npz --inject-dims 64

生成完再走判分/对比（沿用原脚本）：
  python run_aa_lcr_bench.py judge --results aalcr_inject.jsonl --judge-base-url ... --judge-model ...
  python run_aa_lcr_bench.py compare --base aalcr_base.judged.jsonl --test aalcr_inject.judged.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))
_SGLANG_ROOT = os.path.dirname(_HERE)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import run_aa_lcr_bench as bench  # noqa: E402

_INJECT_DIR = os.path.join(_SGLANG_ROOT, "m3_qk_inject")


def _sanitize_ld_library_path():
    """去掉会遮住系统 libstdc++ 的 LD_LIBRARY_PATH 条目。

    某些 IDE/agent 环境会把自带的 libstdc++.so.6 放进 LD_LIBRARY_PATH，
    它缺少 GLIBCXX_3.4.29，导致 flashinfer 的 JIT 调用 ninja 时直接启动失败
    （sampling kernel 编译不出来 → 第一步 decode 就崩）。
    """
    ld = os.environ.get("LD_LIBRARY_PATH", "")
    keep = [
        p for p in ld.split(os.pathsep)
        if p and ".trae-cn-server" not in p
    ]
    env_lib = os.path.join(sys.prefix, "lib")
    if os.path.isdir(env_lib):
        keep.insert(0, env_lib)
    if keep:
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys(keep))
    else:
        os.environ.pop("LD_LIBRARY_PATH", None)


def configure_env(args):
    """必须在 import sglang 之前调用，子进程才能继承到注入环境。"""
    _sanitize_ld_library_path()
    for key in (
        "INDEXER_LOAD_DIR",
        "INDEXER_EVAL_OUT_DIR",
        "SGLANG_DISABLE_DSA_INDEXER_FUSION",
    ):
        os.environ.pop(key, None)

    os.environ.setdefault("SGLANG_JIT_DEEPGEMM_FAST_WARMUP", "1")

    if args.no_inject:
        os.environ.pop("M3_QK_MEAN", None)
        return
    pythonpath = os.environ.get("PYTHONPATH", "")
    if _INJECT_DIR not in pythonpath.split(os.pathsep):
        os.environ["PYTHONPATH"] = (
            _INJECT_DIR + (os.pathsep + pythonpath if pythonpath else "")
        )
    os.environ["M3_QK_MEAN"] = args.qk_mean
    os.environ["M3_QK_INJECT_DIMS"] = str(args.inject_dims)
    os.environ.setdefault("M3_QK_INJECT_LOG", "1")


_TEMPLATE_CACHE = {}


def _chat_template(tokenizer, mode):
    """adaptive 直接用 checkpoint 自带模板；其它模式改写写死的那一行。"""
    if mode == "adaptive":
        return None
    if mode not in _TEMPLATE_CACHE:
        _TEMPLATE_CACHE[mode] = tokenizer.chat_template.replace(
            "Current thinking mode: adaptive.",
            f"Current thinking mode: {mode}.",
        )
    return _TEMPLATE_CACHE[mode]


def build_input_ids(tokenizer, prompt, thinking_mode="adaptive", reasoning_effort=None):
    """返回 list[int]。注意部分 tokenizer 在 tokenize=True 时返回 BatchEncoding。"""
    messages = [{"role": "user", "content": prompt}]
    kwargs = {"add_generation_prompt": True, "tokenize": True}
    template = _chat_template(tokenizer, thinking_mode)
    if template is not None:
        kwargs["chat_template"] = template
    if reasoning_effort:
        kwargs["reasoning_effort"] = reasoning_effort
    try:
        out = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("reasoning_effort", None)
        out = tokenizer.apply_chat_template(messages, **kwargs)
    # 兼容三种返回：list[int]、BatchEncoding、tokenizers.Encoding
    if hasattr(out, "keys") and "input_ids" in out:
        out = out["input_ids"]
    if hasattr(out, "ids") and not isinstance(out, (list, tuple)):
        out = out.ids
    if hasattr(out, "tolist"):
        out = out.tolist()
    return [int(x) for x in out]


def split_reasoning(text):
    """M3.1 用 <mm:think>...</mm:think> 包裹思考，兼容 DeepSeek 的 <think>。"""
    for open_tag, close_tag in (
        ("<mm:think>", "</mm:think>"),
        ("<think>", "</think>"),
    ):
        if close_tag in text:
            reasoning, content = text.split(close_tag, 1)
            reasoning = reasoning.replace(open_tag, "", 1)
            return reasoning.strip(), content.strip()
    return "", text.strip()


def _field(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def generate_one(engine, input_ids, max_tokens, temperature, top_p):
    t0 = time.time()
    outs = engine.generate(
        input_ids=input_ids,
        sampling_params={
            "temperature": temperature,
            "top_p": top_p,
            "max_new_tokens": max_tokens,
        },
    )
    elapsed = time.time() - t0
    # 本仓库 Engine.generate 对单条请求直接返回 dict（不是 list）；
    # 兼容 list 的写法，避免 outs[0] 触发 KeyError: 0。
    out = outs[0] if isinstance(outs, (list, tuple)) else outs
    meta = _field(out, "meta_info", {}) or {}
    err = _field(out, "error", None) or meta.get("error")
    if err:
        raise RuntimeError(f"engine error: {err}")
    text = _field(out, "text", "") or ""
    finish = meta.get("finish_reason")
    if isinstance(finish, dict):
        finish = finish.get("type")
    out_ids = _field(out, "output_ids", None) or []
    completion = meta.get("completion_tokens") or len(out_ids)
    return elapsed, text, finish, completion


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--data", required=True, help="含 AA-LCR_Dataset.csv 的目录（v1.1）")
    ap.add_argument("--docs", default=None, help="文档 zip 或已解压目录，默认自动探测")
    ap.add_argument("--model", default="/data1/MiniMax-M3.1-Flash")
    ap.add_argument("--num", type=int, default=0, help="跑几题，0 = 全部")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--qids", default=None, help="按 question_id 选，如 3,7,12")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument(
        "--thinking-mode", choices=["adaptive", "enabled", "disabled"], default="adaptive",
        help="该 checkpoint 的模板写死 adaptive；enabled/disabled 会改写模板中的模式行",
    )
    ap.add_argument(
        "--reasoning-effort", default=None,
        help="模板渲染为 <effort>值</effort>，如 high / medium / low",
    )
    ap.add_argument("--context-len", type=int, default=131072)
    ap.add_argument("--margin", type=int, default=256)
    ap.add_argument("--max-new-tokens", type=int, default=0)
    ap.add_argument("--min-budget", type=int, default=1024)
    ap.add_argument(
        "--redo-truncated", action="store_true",
        help="把 finish_reason=length 的记录也视为未完成，用更长上下文重跑",
    )
    ap.add_argument("--out", default="aalcr_minimax.jsonl")
    ap.add_argument(
        "--save-reasoning", action=argparse.BooleanOptionalAction, default=True,
    )

    engine_group = ap.add_argument_group("sglang engine")
    engine_group.add_argument("--tp", type=int, default=8)
    engine_group.add_argument("--mem-fraction-static", type=float, default=0.85)
    engine_group.add_argument("--max-running-requests", type=int, default=1)
    engine_group.add_argument("--chunked-prefill-size", type=int, default=8192)
    engine_group.add_argument(
        "--disable-radix-cache", action=argparse.BooleanOptionalAction, default=True,
    )
    engine_group.add_argument("--disable-cuda-graph", action="store_true")
    engine_group.add_argument("--watchdog-timeout", type=float, default=3600)

    inject_group = ap.add_argument_group("indexer qk injection")
    inject_group.add_argument(
        "--qk-mean",
        default="/data1/minimax_m31_indexer_qk_norm/analysis/final_mean.npz",
        help="analyze_indexer_qk.py 产出的 final_mean.npz",
    )
    inject_group.add_argument(
        "--inject-dims", type=int, default=64,
        help="覆盖 idx_q/idx_k 的前多少维（默认 64），其余维度在线计算",
    )
    inject_group.add_argument("--no-inject", action="store_true", help="关闭注入，跑 baseline")

    args = ap.parse_args()

    if not args.no_inject and not os.path.exists(args.qk_mean):
        raise SystemExit(f"--qk-mean 不存在: {args.qk_mean}")
    configure_env(args)

    import sglang as sgl

    rows = bench.load_questions(args.data)
    if args.qids:
        wanted = {q.strip() for q in args.qids.split(",")}
        rows = [r for r in rows if str(r.get("question_id")).strip() in wanted]
    else:
        end = args.start + args.num if args.num else len(rows)
        rows = rows[args.start:end]

    store = bench.DocStore(args.data, args.docs)
    prepared = []
    for row in rows:
        docs, missing = store.read_set(row)
        if missing:
            raise SystemExit(f"qid={row.get('question_id')} 缺文档: {missing}")
        prepared.append((row, bench.build_prompt(docs, row["question"])))

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True
    )

    mode = "baseline(no inject)" if args.no_inject else (
        f"inject first {args.inject_dims} dims <- {args.qk_mean}"
    )
    print(f"[cfg] model={args.model} tp={args.tp} context={args.context_len} {mode}", flush=True)

    engine = sgl.Engine(
        model_path=args.model,
        tp_size=args.tp,
        context_length=args.context_len,
        mem_fraction_static=args.mem_fraction_static,
        max_running_requests=args.max_running_requests,
        chunked_prefill_size=args.chunked_prefill_size,
        disable_radix_cache=args.disable_radix_cache,
        disable_cuda_graph=args.disable_cuda_graph,
        trust_remote_code=True,
        watchdog_timeout=args.watchdog_timeout,
    )

    done = {
        k for k, r in bench.load_latest(args.out).items()
        if not r.get("error")
        and not (args.redo_truncated and r.get("finish_reason") == "length")
    }
    tasks = []
    for sample in range(args.repeats):
        for row, prompt in prepared:
            qid = str(row["question_id"]).strip()
            if (qid, sample) in done:
                continue
            tasks.append((row, prompt, sample))

    total = len(prepared) * args.repeats
    print(
        f"[run] {len(prepared)} 题 × {args.repeats} 次 = {total}，"
        f"已完成 {total - len(tasks)}，待跑 {len(tasks)}",
        flush=True,
    )

    meta = {
        "argv": sys.argv,
        "args": vars(args),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "inject": {
            "enabled": not args.no_inject,
            "qk_mean": None if args.no_inject else args.qk_mean,
            "dims": None if args.no_inject else args.inject_dims,
            "note": "覆盖 _index_qk_norm 输出的前 N 维，其余在线计算，RoPE 在注入后应用",
        },
        "engine": {
            "tp": args.tp,
            "context_length": args.context_len,
            "mem_fraction_static": args.mem_fraction_static,
            "max_running_requests": args.max_running_requests,
            "chunked_prefill_size": args.chunked_prefill_size,
            "disable_radix_cache": args.disable_radix_cache,
            "disable_cuda_graph": args.disable_cuda_graph,
        },
        "decoding": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "thinking_mode": args.thinking_mode,
            "reasoning_effort": args.reasoning_effort,
        },
    }
    with open(args.out + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=str)

    writer = bench.JsonlWriter(args.out)
    n_done = 0
    started = time.time()
    try:
        for row, prompt, sample in tasks:
            qid = str(row["question_id"]).strip()
            input_ids = build_input_ids(
                tokenizer, prompt, args.thinking_mode, args.reasoning_effort
            )
            prompt_tokens = len(input_ids)
            budget = args.context_len - prompt_tokens - args.margin
            if args.max_new_tokens:
                budget = min(budget, args.max_new_tokens)

            rec = {
                "qid": qid,
                "sample": sample,
                "category": row.get("document_category", "").strip(),
                "set": f"{row['document_category'].strip()}/{row['document_set_id'].strip()}",
                "question": row["question"],
                "answer_ref": bench.restore_newlines(row.get("answer", "")),
                "official_tokens": row.get("input_tokens"),
                "prompt_tokens_est": prompt_tokens,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "thinking": args.thinking_mode,
                "reasoning_effort": args.reasoning_effort,
                "max_tokens": budget,
            }

            if budget < args.min_budget:
                rec.update(error="budget_exceeded", final="", finish_reason=None)
                writer.write(rec)
                n_done += 1
                print(
                    f"[{n_done}/{len(tasks)}] qid={qid} s={sample} "
                    f"prompt={prompt_tokens} budget_exceeded",
                    flush=True,
                )
                continue

            try:
                elapsed, text, finish, completion = generate_one(
                    engine, input_ids, budget, args.temperature, args.top_p
                )
                reasoning, final = split_reasoning(text)
                rec.update(
                    latency_s=round(elapsed, 2),
                    finish_reason=finish,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion,
                    final=final,
                    reasoning_chars=len(reasoning),
                )
                if args.save_reasoning:
                    rec["reasoning"] = reasoning
                flag = f"{finish} out={completion} {elapsed:.1f}s"
            except Exception as exc:
                tb = traceback.format_exc()
                rec.update(
                    error=str(exc)[:2000], final="", finish_reason=None,
                    traceback=tb[-4000:],
                )
                print(tb, flush=True)
                flag = f"ERROR {str(exc)[:120]}"

            writer.write(rec)
            n_done += 1
            print(
                f"[{n_done}/{len(tasks)}] qid={qid} s={sample} "
                f"prompt={prompt_tokens} {flag}",
                flush=True,
            )
    finally:
        writer.close()
        engine.shutdown()

    recs = bench.load_latest(args.out)
    n_err = sum(1 for r in recs.values() if r.get("error"))
    n_len = sum(1 for r in recs.values() if r.get("finish_reason") == "length")
    print(
        f"\n[done] {len(recs)} 条记录，报错 {n_err}，截断 {n_len}，"
        f"耗时 {time.time() - started:.0f}s\n"
        f"下一步：python run_aa_lcr_bench.py judge --results {args.out} "
        f"--judge-base-url <url>/v1 --judge-model <judge>",
        flush=True,
    )


if __name__ == "__main__":
    main()
