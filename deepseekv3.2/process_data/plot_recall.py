#!/usr/bin/env python3
"""把 eval_indexer_recall.py 的产物画成图。

读取 <dir>/eval_rank*.jsonl（逐行明细），按 query 位置分桶求均值，输出三张图：
  recall.png  每层一个子图：原版 indexer vs 训练后 indexer 的 top-k 召回
  score.png   每层一个子图：full / dsa / ours 三套 top-k 覆盖的注意力总分
  gap.png     训练后 indexer 相对原版 indexer 的召回差距（正数=更差）

用法：
  python plot_recall.py --dir /home/user1/ckpt/recall_eval_aalcr_hf16
  python plot_recall.py --dir ... --bucket 4096 --layers 0,30,60 --xmax 65
"""

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="评测输出目录（含 eval_rank*.jsonl）")
    ap.add_argument("--bucket", type=int, default=2048, help="位置分桶宽度（token）")
    ap.add_argument("--layers", default="", help="只画这些层（逗号分隔，空=全部）")
    ap.add_argument("--xmax", type=float, default=0, help="x 轴上限（单位 K token，0=自动）")
    ap.add_argument("--out-dir", default="", help="图片输出目录，默认同 --dir")
    return ap.parse_args()


def load_rows(d):
    rows = []
    for p in sorted(glob.glob(os.path.join(d, "eval_rank*.jsonl"))):
        with open(p) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def binned(rows, layer, key, width):
    """按位置分桶求均值，返回 (x_k, y, n)。"""
    agg = {}
    for r in rows:
        if layer is not None and r["layer"] != layer:
            continue
        b = r["pos"] // width * width
        agg.setdefault(b, []).append(r[key])
    xs = sorted(agg)
    return ([x / 1024 for x in xs],
            [sum(agg[x]) / len(agg[x]) for x in xs],
            [len(agg[x]) for x in xs])


def style(ax, title, ylabel, xmax):
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("query position (K tokens)")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    if xmax > 0:
        ax.set_xlim(right=xmax)


def main():
    a = parse_args()
    out_dir = a.out_dir or a.dir
    os.makedirs(out_dir, exist_ok=True)
    rows = load_rows(a.dir)
    if not rows:
        raise SystemExit(f"{a.dir} 下没有 eval_rank*.jsonl")

    layers = [int(x) for x in a.layers.split(",") if x.strip()] or sorted({r["layer"] for r in rows})
    colors = {"dsa": "#1f77b4", "ours": "#d62728", "full": "#2ca02c"}

    # 1) recall
    fig, axes = plt.subplots(1, len(layers), figsize=(4.2 * len(layers), 3.6), squeeze=False)
    for ax, L in zip(axes[0], layers):
        for k, lab in (("recall_dsa", "original indexer"), ("recall_ours", "warm-up indexer")):
            x, y, _ = binned(rows, L, k, a.bucket)
            c = colors["dsa" if "dsa" in k else "ours"]
            ax.plot(x, y, marker="o", ms=2.5, lw=1.4, color=c, label=lab)
        style(ax, f"layer {L}", "recall@2048 vs full top-k", a.xmax)
    fig.suptitle("Top-2048 token recall by query position (AA-LCR)", fontsize=12)
    fig.tight_layout()
    p1 = os.path.join(out_dir, "recall.png")
    fig.savefig(p1, dpi=150)

    # 2) score
    fig, axes = plt.subplots(1, len(layers), figsize=(4.2 * len(layers), 3.6), squeeze=False)
    for ax, L in zip(axes[0], layers):
        for k, lab, c in (
            ("score_full", "full top-k", colors["full"]),
            ("score_dsa", "original indexer", colors["dsa"]),
            ("score_ours", "warm-up indexer", colors["ours"]),
        ):
            x, y, _ = binned(rows, L, k, a.bucket)
            ax.plot(x, y, marker="o", ms=2.5, lw=1.4, color=c, label=lab)
        style(ax, f"layer {L}", "attention mass covered", a.xmax)
    fig.suptitle("Attention mass covered by top-2048 (AA-LCR)", fontsize=12)
    fig.tight_layout()
    p2 = os.path.join(out_dir, "score.png")
    fig.savefig(p2, dpi=150)

    # 3) gap
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    palette = plt.cm.viridis([i / max(1, len(layers) - 1) for i in range(len(layers))])
    for L, c in zip(layers, palette):
        xd, yd, _ = binned(rows, L, "recall_dsa", a.bucket)
        xo, yo, _ = binned(rows, L, "recall_ours", a.bucket)
        m = {x: y for x, y in zip(xd, yd)}
        xs, ys = [], []
        for x, y in zip(xo, yo):
            if x in m:
                xs.append(x)
                ys.append(m[x] - y)
        ax.plot(xs, ys, marker="o", ms=2.5, lw=1.4, color=c, label=f"layer {L}")
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    style(ax, "Recall gap: original - warm-up (positive = warm-up worse)", "Δ recall@2048", a.xmax)
    fig.tight_layout()
    p3 = os.path.join(out_dir, "gap.png")
    fig.savefig(p3, dpi=150)

    # 终端摘要
    print(f"rows={len(rows)} layers={layers} bucket={a.bucket}", flush=True)
    for L in layers + ["ALL"]:
        sel = rows if L == "ALL" else [r for r in rows if r["layer"] == L]
        if not sel:
            continue
        mean = lambda k: sum(r[k] for r in sel) / len(sel)
        print(
            f"layer {str(L):>3}: recall dsa={mean('recall_dsa'):.4f} ours={mean('recall_ours'):.4f} "
            f"(Δ={mean('recall_dsa') - mean('recall_ours'):+.4f})  "
            f"score full={mean('score_full'):.4f} dsa={mean('score_dsa'):.4f} ours={mean('score_ours'):.4f}",
            flush=True,
        )
    print("saved:", p1, p2, p3, flush=True)


if __name__ == "__main__":
    main()
