#!/usr/bin/env python3
"""按 query 位置评测三种 top-k 选择：full attention / 原版 indexer / 训练后 indexer。

主干走 MHA dense 路径（与训练一致），但打开 chunked prefill（默认 4096）：
  - full 概率：MHA one-shot 在有 prefix 时会把整段前缀的 k 一起送进 attn_mha，hook 直接可用；
  - 两套 indexer：逐块累积 key 缓存。
因此 MoE 等激活只按块大小分配，mem-frac 可以开大，评测长度可到 10 万级。只做前向统计，不更新参数。
在 query 位置 [--pos-lo, --pos-hi] 内每隔 --row-stride 取一行，记录：
  recall_dsa / recall_ours : 与 full attention top-k 的 token 重合比例
  score_full / score_dsa / score_ours : 各自 top-k 覆盖的 attention 总分（主干概率之和）

用法：
  python eval_indexer_recall.py \
      --model /data1/DeepSeek-V3.2 \
      --data /home/user1/data/longalign_ids.jsonl \
      --out /home/user1/ckpt/recall_eval \
      --ckpt /home/user1/ckpt/indexer_warmup_full/ckpt/step000100 \
      --pos-lo 16384 --pos-hi 51200 --row-stride 512 --bucket 4096 \
      --max-samples 8 --skip-trained --layers 0,30,60

  --data 也可以直接给 AA-LCR 数据集目录（含 AA-LCR_Dataset.csv），此时按
  run_aa_lcr_bench.py 的同一套逻辑把 documents + question 拼成 prompt 再分词：
  python eval_indexer_recall.py \
      --model /data1/DeepSeek-V3.2 \
      --data /home/user1/.cache/modelscope/datasets/evalscope--AA-LCR/snapshots/master \
      --out /home/user1/ckpt/recall_eval_aalcr \
      --ckpt /home/user1/ckpt/indexer_warmup_full/ckpt/step000100 \
      --max-len 65536 --min-len 16384 --max-samples 6 --qids 1,6,47 \
      --pos-lo 16384 --pos-hi 65024 --row-stride 1024 --bucket 8192

  更长的区间（如到 96K）：加 --pos-hi 98304，并保证 KV 池放得下 --max-len 个 token（看启动日志
  "KV Cache is allocated. #tokens"，不够就调大 --mem-frac）。

  不做训练、只用离线中心（原版权重 + centers.npz，只替换前 16 个频带 0:16）：
  python eval_indexer_recall.py \
      --model /data1/DeepSeek-V3.2 \
      --data /home/user1/.cache/modelscope/datasets/evalscope--AA-LCR/snapshots/master \
      --out /home/user1/ckpt/recall_eval_offline16 \
      --center-file /home/user1/sglang/process_data/centers.npz --bands 0:16 \
      --max-len 65536 --min-len 16384 --max-samples 6 --qids 1,6,47 \
      --pos-lo 16384 --pos-hi 65024 --row-stride 1024 --bucket 8192

产物：
  <out>/eval_rank*.jsonl   每行 = 一个 (layer, query 位置)
  <out>/summary.txt        按 layer × 位置桶的均值（另有全部层合并）
  <out>/summary.csv        同上，便于画图
"""

import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=None,
                    help="训练产物目录（含 layerXXX.pt），即 ckpt/stepXXXXXX；与 --center-file 二选一")
    ap.add_argument("--center-file", default=None,
                    help="离线 center npz（不做训练）：用原版权重 + 该文件里的中心替换 --bands 指定频带")
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=None, help="评测切段长度，默认 pos-hi + 64")
    ap.add_argument("--min-len", type=int, default=None, help="最短段长，默认 pos-lo + 4096")
    ap.add_argument("--max-samples", type=int, default=8)
    ap.add_argument("--qids", default="", help="仅 AA-LCR 数据集：只评测这些 question_id（逗号分隔，空=全部）")
    ap.add_argument("--skip-segs", type=int, default=0, help="跳过开头 N 段（按文档切段顺序）")
    ap.add_argument("--skip-trained", action="store_true",
                    help="剔除训练用过的序列（按 train_indexer.py 相同 seed/max-samples 复现）")
    ap.add_argument("--train-seed", type=int, default=0)
    ap.add_argument("--train-max-samples", type=int, default=200)
    ap.add_argument("--train-epochs", type=int, default=1)
    ap.add_argument("--train-max-len", type=int, default=32768,
                    help="训练时的切段长度（用于还原训练段，默认与训练命令一致）")
    ap.add_argument("--train-min-len", type=int, default=8192)
    ap.add_argument("--layers", default="all")
    ap.add_argument("--bands", default="all", help="必须与训练时一致（决定 c_q / c_k 的形状）")
    ap.add_argument("--topk", type=int, default=2048)
    ap.add_argument("--pos-lo", type=int, default=16384, help="query 位置下界（含）")
    ap.add_argument("--pos-hi", type=int, default=51200, help="query 位置上界（含）")
    ap.add_argument("--row-stride", type=int, default=512, help="区间内每隔多少个位置取一行")
    ap.add_argument("--bucket", type=int, default=4096, help="汇总时按绝对位置分桶的宽度")
    ap.add_argument("--row-chunk", type=int, default=16, help="每次一起计算的采样行数")
    ap.add_argument("--chunk", type=int, default=4096, help="sglang 的 chunked prefill 块大小")
    ap.add_argument("--check-chunks", type=int, default=2, help="每层对前 N 个带 prefix 的块做自检（0 关闭）")
    ap.add_argument("--kcache-device", default="cuda", choices=["cuda", "cpu"],
                    help="indexer key 缓存放哪里；评测层很多、序列很长时可放 cpu")
    ap.add_argument("--head-chunk", type=int, default=4, help="重算主干概率时每次处理的头数")
    ap.add_argument("--mem-frac", type=float, default=0.91,
                    help="chunked prefill 下激活很小，可以开大；需保证 KV 池能放下 --max-len 个 token")
    ap.add_argument("--kv-cache-dtype", default="fp8_e4m3", help="与训练保持一致")
    ap.add_argument("--watchdog-timeout", type=float, default=3600)
    return ap.parse_args()


def iter_docs(paths, model):
    """逐篇产出 token id（input_ids 优先，缺省时才用 tokenizer）。"""
    tok = None
    for path in paths:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                ids = obj.get("input_ids")
                if ids is None:
                    if tok is None:
                        from transformers import AutoTokenizer

                        tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
                    ids = tok(obj["text"], add_special_tokens=True)["input_ids"]
                yield ids


def _seg_len(n_tok, st, max_len):
    return min(max_len, n_tok - st)


def trained_indices(n, seed, epochs, max_samples):
    """复现 train_indexer.py 的 shuffle 顺序，返回训练实际用到的段索引。"""
    rng = random.Random(seed)
    order = []
    for _ in range(epochs):
        ep = list(range(n))
        rng.shuffle(ep)
        order += ep
    if max_samples > 0:
        order = order[:max_samples]
    return set(order)


def trained_docs(paths, model, train_max_len, train_min_len, seed, epochs, max_samples):
    """训练段 → 文档 id 集合（训练与评测切段长度不同时，按整篇排除）。"""
    n = 0
    for ids in iter_docs(paths, model):
        for st in range(0, len(ids), train_max_len):
            if _seg_len(len(ids), st, train_max_len) >= train_min_len:
                n += 1
    used = trained_indices(n, seed, epochs, max_samples)

    docs, idx = set(), 0
    for d, ids in enumerate(iter_docs(paths, model)):
        for st in range(0, len(ids), train_max_len):
            if _seg_len(len(ids), st, train_max_len) >= train_min_len:
                if idx in used:
                    docs.add(d)
                idx += 1
    return docs


def load_segments(paths, model, max_len, min_len, exclude_docs=(), skip=0, limit=0):
    out = []
    skipped = 0
    for d, ids in enumerate(iter_docs(paths, model)):
        if d in exclude_docs:
            continue
        for st in range(0, len(ids), max_len):
            if _seg_len(len(ids), st, max_len) < min_len:
                continue
            if skipped < skip:
                skipped += 1
                continue
            out.append(ids[st : st + max_len])
            if limit and len(out) >= limit:
                return out
    return out


def is_aa_lcr_dir(path):
    return os.path.isdir(path) and os.path.exists(os.path.join(path, "AA-LCR_Dataset.csv"))


def load_aa_lcr(dataset_dir, model, max_len, min_len, qids=(), skip=0, limit=0):
    """AA-LCR：documents + question 拼 prompt（与 run_aa_lcr_bench.py 一致）后分词切段。"""
    bench_dir = os.path.join(HERE, "run_bench")
    if bench_dir not in sys.path:
        sys.path.insert(0, bench_dir)
    from run_aa_lcr_bench import DocStore, build_prompt, load_questions

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    store = DocStore(dataset_dir)
    rows = load_questions(dataset_dir)
    wanted = {q.strip() for q in qids if q.strip()}

    out = []
    skipped = 0
    for row in rows:
        qid = (row.get("question_id") or "").strip()
        if wanted and qid not in wanted:
            continue
        docs, missing = store.read_set(row)
        if missing:
            print(f"[data] qid={qid} 缺文档 {len(missing)} 个，已用读到的 {len(docs)} 个", flush=True)
        if not docs:
            continue
        ids = tok(build_prompt(docs, row["question"]), add_special_tokens=True)["input_ids"]
        print(f"[data] qid={qid} tokens={len(ids)}", flush=True)
        for st in range(0, len(ids), max_len):
            if _seg_len(len(ids), st, max_len) < min_len:
                continue
            if skipped < skip:
                skipped += 1
                continue
            out.append(ids[st : st + max_len])
            if limit and len(out) >= limit:
                return out
    return out


KEYS = ["recall_dsa", "recall_ours", "score_full", "score_dsa", "score_ours"]


def summarize(out_dir, pos_lo, pos_hi, width):
    files = [os.path.join(out_dir, f) for f in os.listdir(out_dir) if f.startswith("eval_rank")]
    rows = []
    for p in files:
        with open(p) as f:
            rows += [json.loads(l) for l in f if l.strip()]
    if not rows:
        print("没有产出任何评测行（检查序列长度是否超过 --pos-lo、是否走了 MHA dense 路径）", flush=True)
        return

    def bucket(pos):
        lo = pos_lo + (pos - pos_lo) // width * width
        return lo, min(lo + width - 1, pos_hi)

    buckets = sorted({bucket(r["pos"]) for r in rows})
    layers = sorted({r["layer"] for r in rows})

    def mean_row(sel):
        return [sum(r[k] for r in sel) / len(sel) for k in KEYS]

    head = f"{'layer':>5} {'pos range':>13} {'n':>5} " + " ".join(f"{k:>12}" for k in KEYS)
    lines, csv = [head], ["layer,pos_lo,pos_hi,n," + ",".join(KEYS)]
    for L in layers + ["ALL"]:
        for blo, bhi in buckets:
            sel = [
                r for r in rows
                if (L == "ALL" or r["layer"] == L) and bucket(r["pos"]) == (blo, bhi)
            ]
            if not sel:
                continue
            means = mean_row(sel)
            lines.append(
                f"{L!s:>5} {f'{blo}-{bhi}':>13} {len(sel):>5} " + " ".join(f"{m:>12.4f}" for m in means)
            )
            csv.append(f"{L},{blo},{bhi},{len(sel)}," + ",".join(f"{m:.6f}" for m in means))
        sel = [r for r in rows if L == "ALL" or r["layer"] == L]
        lines.append(f"{L!s:>5} {'ALL':>13} {len(sel):>5} " + " ".join(f"{m:>12.4f}" for m in mean_row(sel)))
        lines.append("")
    lines.append("dsa=原版 indexer；ours=训练后 indexer；full=主干 dense 注意力概率自身的 top-k")
    lines.append("recall_* = 与 full top-k 的 token 重合比例 |B ∩ A_full| / k")
    lines.append("score_*  = 该 top-k 覆盖的 attention 总分 Σ_{s∈B} p_{t,s}（p 为 128 头平均、对 s<=t 归一化）")

    text = "\n".join(lines)
    print(text, flush=True)
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write(text + "\n")
    with open(os.path.join(out_dir, "summary.csv"), "w") as f:
        f.write("\n".join(csv) + "\n")


def main():
    a = parse_args()
    if a.ckpt and a.center_file:
        raise SystemExit("--ckpt 与 --center-file 只能二选一")
    if not a.ckpt and not a.center_file:
        raise SystemExit("需要 --ckpt（训练后权重）或 --center-file（离线中心，不做训练）之一")
    if a.pos_lo < a.topk - 1 or a.pos_hi < a.pos_lo:
        raise SystemExit("需要 topk-1 <= pos-lo <= pos-hi")
    if a.max_len is None:
        a.max_len = a.pos_hi + 64
    if a.min_len is None:
        a.min_len = a.pos_lo + 4096
    if a.max_len <= a.pos_hi:
        print(f"[eval] 提示：--max-len={a.max_len} <= --pos-hi，靠后的位置桶将没有样本", flush=True)
    os.makedirs(a.out, exist_ok=True)
    for f in os.listdir(a.out):
        if f.startswith("eval_rank") and f.endswith(".jsonl"):
            os.remove(os.path.join(a.out, f))

    aa_lcr = bool(a.data) and is_aa_lcr_dir(a.data[0])
    exclude = set()
    if aa_lcr:
        if a.skip_trained:
            print("[eval] AA-LCR 与训练数据无重叠，忽略 --skip-trained", flush=True)
        qids = [q for q in a.qids.split(",") if q.strip()]
        segs = load_aa_lcr(a.data[0], a.model, a.max_len, a.min_len,
                           qids=qids, skip=a.skip_segs, limit=a.max_samples)
    else:
        if a.skip_trained:
            exclude = trained_docs(
                a.data, a.model, a.train_max_len, a.train_min_len,
                a.train_seed, a.train_epochs, a.train_max_samples,
            )
            print(f"训练覆盖 {len(exclude)} 篇文档，将从评测集中整篇剔除", flush=True)

        segs = load_segments(a.data, a.model, a.max_len, a.min_len,
                             exclude_docs=exclude, skip=a.skip_segs, limit=a.max_samples)
    if not segs:
        raise SystemExit("过滤后没有可用序列")
    print(f"sequences={len(segs)} lengths={[len(s) for s in segs]}", flush=True)

    env = {
        "INDEXER_EVAL_OUT_DIR": a.out,
        "INDEXER_EVAL_CKPT": a.ckpt or "",
        "INDEXER_EVAL_LAYERS": a.layers,
        "INDEXER_EVAL_TOPK": str(a.topk),
        "INDEXER_EVAL_POS_LO": str(a.pos_lo),
        "INDEXER_EVAL_POS_HI": str(a.pos_hi),
        "INDEXER_EVAL_ROW_STRIDE": str(a.row_stride),
        "INDEXER_EVAL_ROW_CHUNK": str(a.row_chunk),
        "INDEXER_EVAL_HEAD_CHUNK": str(a.head_chunk),
        "INDEXER_EVAL_MAX_LEN": str(a.max_len),
        "INDEXER_EVAL_CHECK_CHUNKS": str(a.check_chunks),
        "INDEXER_EVAL_KCACHE_DEVICE": a.kcache_device,
        # ShadowIndexer 通过训练侧的 cfg 读取这些
        "INDEXER_TRAIN_BANDS": a.bands,
        "INDEXER_TRAIN_CKPT": a.model,
        "INDEXER_TRAIN_OFFLOAD": "1",
        "INDEXER_TRAIN_MIN_SEQ": str(a.min_len),
        # dense prefill（与训练一致）
        "SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD": str(a.max_len + 64),
        "SGLANG_ENABLE_DSA_Q8KV8_BORN_FP8_Q": "0",
        "SGLANG_ENABLE_DSA_Q8KV8_QPREP_OVERLAP": "0",
        # 注意：不要设置 SGLANG_DISABLE_DSA_INDEXER_FUSION。评测截获的是 indexer 的原始输入（pre-hook），
        # 与是否融合无关；关掉融合反而会让 sglang 自己的 indexer 在 32K 下额外物化 [T, 64, 128] 的 q 等张量。
    }
    os.environ.pop("SGLANG_DISABLE_DSA_INDEXER_FUSION", None)
    # 训练后的中心从 checkpoint 读取；--center-file 时用离线中心（不加载训练权重）
    if a.center_file:
        os.environ["INDEXER_TRAIN_CENTER_FILE"] = a.center_file
    else:
        os.environ.pop("INDEXER_TRAIN_CENTER_FILE", None)
    if a.max_len + 64 > 128 * 1024:
        env["SGLANG_MAX_KV_CHUNK_CAPACITY"] = str(a.max_len + 64)
    os.environ.update(env)
    os.environ["PYTHONPATH"] = HERE + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    sys.path.insert(0, HERE)

    import dsa_indexer_eval

    dsa_indexer_eval.install()

    import sglang as sgl
    from sglang.srt.server_args import ServerArgs

    want = dict(
        model_path=a.model,
        tp_size=a.tp,
        trust_remote_code=True,
        disable_cuda_graph=True,
        enable_torch_compile=False,
        enable_dp_attention=False,
        disable_radix_cache=True,
        chunked_prefill_size=a.chunk,
        max_prefill_tokens=max(a.chunk, 16384),
        context_length=a.max_len + 64,
        max_running_requests=1,
        kv_cache_dtype=a.kv_cache_dtype,
        disable_overlap_schedule=True,
        skip_server_warmup=True,
        watchdog_timeout=a.watchdog_timeout,
        mem_fraction_static=a.mem_frac,
        enforce_disable_flashinfer_allreduce_fusion=True,
    )
    try:
        fields = {f.name for f in __import__("dataclasses").fields(ServerArgs)}
    except TypeError:
        import msgspec

        fields = {f.name for f in msgspec.structs.fields(ServerArgs)}
    kwargs = {k: v for k, v in want.items() if k in fields}
    dropped = sorted(set(want) - set(kwargs))
    if dropped:
        print(f"[eval] 忽略当前 sglang 没有的字段: {dropped}", flush=True)

    engine = sgl.Engine(**kwargs)
    try:
        for i, ids in enumerate(segs):
            engine.generate(input_ids=ids, sampling_params={"max_new_tokens": 1, "temperature": 0.0})
            print(f"[{i + 1}/{len(segs)}] len={len(ids)} done", flush=True)
    finally:
        engine.shutdown()

    summarize(a.out, a.pos_lo, a.pos_hi, a.bucket)


if __name__ == "__main__":
    main()