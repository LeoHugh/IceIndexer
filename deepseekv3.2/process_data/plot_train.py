#!/usr/bin/env python3
"""画 warm-up 训练曲线：lr / grad_norm / KL / 每 step token 数。

数据源是 dsa_indexer_train_core 写的 log_pp00.jsonl（每条序列 × 每层一行）。

用法：
  python plot_train.py --log /home/user1/ckpt/indexer_128K_hf16/log_pp00.jsonl
  python plot_train.py --log ... --out-dir /tmp/fig --layers 0,10,30,60
"""

import argparse
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--accum", type=int, default=4, help="每 step 的序列数（仅用于标注）")
    ap.add_argument("--lr-center-ratio", type=float, default=10.0,
                    help="c_q/c_k 组与主参数组的 lr 比例（lr_center / lr），默认 10")
    ap.add_argument("--layers", default="0,10,30,45,60", help="单独画 KL 的层")
    ap.add_argument("--smooth", type=int, default=5, help="滚动平均窗口（step 数）")
    ap.add_argument("--step-lo", type=int, default=None, help="只画 step >= 该值的记录")
    ap.add_argument("--step-hi", type=int, default=None, help="只画 step <= 该值的记录")
    return ap.parse_args()


def rolling(xs, ys, w):
    if w <= 1 or len(ys) < 3:
        return xs, ys
    out, acc = [], []
    for i, y in enumerate(ys):
        acc.append(y)
        if len(acc) > w:
            acc.pop(0)
        out.append(sum(acc) / len(acc))
    return xs, out


def main():
    a = parse_args()
    out_dir = a.out_dir or os.path.dirname(os.path.abspath(a.log))
    os.makedirs(out_dir, exist_ok=True)

    lr, gn, kl, ce = {}, defaultdict(list), defaultdict(list), defaultdict(list)
    toks, seq_of_step = defaultdict(set), defaultdict(set)
    per_layer = defaultdict(lambda: defaultdict(list))

    with open(a.log) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            s = r["step"]
            if a.step_lo is not None and s < a.step_lo:
                continue
            if a.step_hi is not None and s > a.step_hi:
                continue
            if r["lr"]:
                lr[s] = r["lr"]
            if r["grad_norm"] is not None:
                gn[s].append(r["grad_norm"])
            kl[s].append(r["kl"])
            ce[s].append(r["ce"])
            per_layer[r["layer"]][s].append(r["kl"])
            seq_of_step[s].add(r["seq"])
            if r["seq"] not in toks:
                toks[r["seq"]] = r["T"]

    steps = sorted(lr)
    if not steps:
        raise SystemExit("日志里没有 lr 记录")

    def med(vals):
        v = sorted(vals)
        return v[len(v) // 2]

    xs = steps
    lr_y = [lr[s] for s in steps]
    gn_y = [med(gn[s]) for s in steps if gn.get(s)]
    gn_x = [s for s in steps if gn.get(s)]
    kl_y = [sum(kl[s]) / len(kl[s]) for s in steps]
    ce_y = [sum(ce[s]) / len(ce[s]) for s in steps]
    tok_y = [sum(toks[q] for q in seq_of_step[s]) / 1024 for s in steps]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    ax = axes[0][0]
    ax.plot(xs, lr_y, lw=1.4, color="#1f77b4", label="wq_b / wk / weights_proj / k_norm")
    ax.plot(xs, [v * a.lr_center_ratio for v in lr_y], lw=1.4, ls="--",
            color="#ff7f0e", label=f"c_q / c_k (x{a.lr_center_ratio:g})")
    ax.set_title("learning rate (same schedule, two groups)")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("lr")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0][1]
    ax.plot(gn_x, gn_y, lw=1.0, color="#d62728", label="median across layers")
    ax.axhline(1.0, color="gray", ls="--", lw=0.8, label="clip = 1.0")
    ax.set_title("grad norm (before clipping, per layer median)")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("grad_norm")
    ax.set_yscale("log")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1][0]
    sx, sy = rolling(xs, kl_y, a.smooth)
    ax.plot(xs, kl_y, lw=0.6, alpha=0.35, color="#2ca02c")
    ax.plot(sx, sy, lw=1.6, color="#2ca02c", label=f"KL (mean over 61 layers, MA{a.smooth})")
    ax.set_title("KL(p || q) per optimizer step")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("KL")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1][1]
    ax.plot(xs, tok_y, lw=1.2, color="#9467bd")
    ax.set_title(f"tokens per step (batch = {a.accum} sequences)")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("K tokens")
    ax.grid(alpha=0.3)

    fig.suptitle("DSA indexer warm-up training curves", fontsize=13)
    fig.tight_layout()
    p1 = os.path.join(out_dir, "train_curves.png")
    fig.savefig(p1, dpi=150)

    # 每层 KL
    layers = [int(x) for x in a.layers.split(",") if x.strip() and int(x) in per_layer]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for L in layers:
        ss = sorted(per_layer[L])
        ys = [sum(per_layer[L][s]) / len(per_layer[L][s]) for s in ss]
        sx, sy = rolling(ss, ys, a.smooth)
        ax.plot(ss, ys, lw=0.5, alpha=0.25)
        ax.plot(sx, sy, lw=1.5, label=f"layer {L}")
    ax.set_yscale("log")
    ax.set_title("KL by layer")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("KL (log)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p2 = os.path.join(out_dir, "kl_layers.png")
    fig.savefig(p2, dpi=150)

    n_seq = len(toks)
    print(f"steps={len(steps)} seqs={n_seq} rows={sum(len(v) for v in kl.values()) * 61 // 61}")
    print(f"lr {lr_y[0]:.2e} -> {lr_y[-1]:.2e} (peak {max(lr_y):.2e} at step {xs[lr_y.index(max(lr_y))]})")
    print(f"KL mean {kl_y[0]:.3f} -> {kl_y[-1]:.3f} | CE {ce_y[0]:.3f} -> {ce_y[-1]:.3f}")
    print(f"grad_norm median {gn_y[0]:.2f} -> {gn_y[-1]:.2f} (max {max(gn_y):.2f})")
    print(f"tokens/step mean {sum(tok_y)/len(tok_y):.1f}K  min {min(tok_y):.1f}K  max {max(tok_y):.1f}K")
    print("saved:", p1, p2)


if __name__ == "__main__":
    main()
