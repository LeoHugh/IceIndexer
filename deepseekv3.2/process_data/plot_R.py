"""绘制 indexer pre-RoPE q/k 的三张热力图（区分 RoPE 与 NoPE 配对）。
python plot_R.py --dir /mnt/km-nfs/jnxy/indexer_dump --out-prefix ~/figs/R_figs
频带配对逻辑（设 D=128, rope=64, nope=64）：
  - RoPE部分: 0和32配对, 1和33配对, ..., 31和63配对。 -> 32个频带
  - NoPE部分: 64和96配对, 65和97配对, ..., 95和127配对。-> 32个频带
  共计 64 个频带。

R 定义：
  R = |mean_t(complex_vec)| / mean_t(|complex_vec|)
  其中 |complex_vec| = sqrt(x^2 + y^2)
"""

import argparse
import os
import re
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

FNAME_RE = re.compile(r"l(\d+)_s(\d+)\.pt$")
REAL_LENGTHS = (8192, 848)

def is_real(pos):
    n = pos.numel()
    if n not in REAL_LENGTHS:
        return False
    first = int(pos[0].item())
    if n == 8192:
        return first % 8192 == 0
    return first > 0 and first % 8192 == 0

def collect(root):
    """layer -> {'q_sum_real','q_sum_imag','k_sum_real','k_sum_imag',
                'q_abs_sum','k_abs_sum','n'}"""
    acc = defaultdict(lambda: {
        "q_sum_real": None, "q_sum_imag": None,
        "k_sum_real": None, "k_sum_imag": None,
        "q_abs_sum": None, "k_abs_sum": None,
        "n": 0,
    })

    for dirpath, _dirs, files in os.walk(root):
        for name in sorted(files):
            m = FNAME_RE.search(name)
            if not m:
                continue
            path = os.path.join(dirpath, name)
            layer = int(m.group(1))
            try:
                d = torch.load(path, map_location="cpu", weights_only=False)
            except Exception:
                continue
            pos = d.get("positions")
            if pos is None or not is_real(pos):
                continue
            q = d.get("q_pre_rope")
            k = d.get("k_pre_rope")
            if q is None or k is None:
                continue
            q = q.float()
            k = k.float()

            D = q.shape[-1]  # 128
            half_rope = D // 4  # 32
            half_nope = D // 4  # 32

            # 1. RoPE 部分配对 (0~31 与 32~63)
            q_rope_real = q[..., :half_rope]
            q_rope_imag = q[..., half_rope : half_rope*2]
            k_rope_real = k[..., :half_rope]
            k_rope_imag = k[..., half_rope : half_rope*2]

            # 2. NoPE 部分配对 (64~95 与 96~127)
            q_nope_real = q[..., half_rope*2 : half_rope*3]
            q_nope_imag = q[..., half_rope*3 :]
            k_nope_real = k[..., half_rope*2 : half_rope*3]
            k_nope_imag = k[..., half_rope*3 :]

            # 拼接起来，形成 64 对
            q_real = torch.cat([q_rope_real, q_nope_real], dim=-1)  # [T, H, 64]
            q_imag = torch.cat([q_rope_imag, q_nope_imag], dim=-1)  # [T, H, 64]
            k_real = torch.cat([k_rope_real, k_nope_real], dim=-1)  # [T, 64]
            k_imag = torch.cat([k_rope_imag, k_nope_imag], dim=-1)  # [T, 64]

            # 计算当前块每个 token 的模长
            q_abs = torch.sqrt(q_real**2 + q_imag**2)  # [T, H, 64]
            k_abs = torch.sqrt(k_real**2 + k_imag**2)  # [T, 64]

            s = acc[layer]
            if s["q_sum_real"] is None:
                s["q_sum_real"] = q_real.sum(dim=0)
                s["q_sum_imag"] = q_imag.sum(dim=0)
                s["k_sum_real"] = k_real.sum(dim=0)
                s["k_sum_imag"] = k_imag.sum(dim=0)
                s["q_abs_sum"] = q_abs.sum(dim=0)
                s["k_abs_sum"] = k_abs.sum(dim=0)
            else:
                s["q_sum_real"] += q_real.sum(dim=0)
                s["q_sum_imag"] += q_imag.sum(dim=0)
                s["k_sum_real"] += k_real.sum(dim=0)
                s["k_sum_imag"] += k_imag.sum(dim=0)
                s["q_abs_sum"] += q_abs.sum(dim=0)
                s["k_abs_sum"] += k_abs.sum(dim=0)
            s["n"] += q.shape[0]

    return acc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out-prefix", default="R_figs_band")
    ap.add_argument("--eps", type=float, default=1e-12)
    args = ap.parse_args()

    acc = collect(args.dir)
    if not acc:
        raise SystemExit("没有找到 real 块")

    layers = sorted(acc)
    sample_q_real = acc[layers[0]]["q_sum_real"]
    n_heads = int(sample_q_real.shape[0])
    num_bands = int(sample_q_real.shape[-1])

    L = len(layers)
    D = num_bands

    q_R = np.zeros((L, D), dtype=np.float64)
    k_R = np.zeros((L, D), dtype=np.float64)
    contrib_ratio = np.zeros((L, D), dtype=np.float64)

    for i, layer in enumerate(layers):
        s = acc[layer]
        n = max(s["n"], 1)
        
        # 均值复数向量
        q_mean_real = s["q_sum_real"] / n
        q_mean_imag = s["q_sum_imag"] / n
        k_mean_real = s["k_sum_real"] / n
        k_mean_imag = s["k_sum_imag"] / n

        # 均值复数向量的模长
        q_mean_mag = torch.sqrt(q_mean_real**2 + q_mean_imag**2)
        k_mean_mag = torch.sqrt(k_mean_real**2 + k_mean_imag**2)

        # 平均模长
        q_abs_mean = s["q_abs_sum"] / n
        k_abs_mean = s["k_abs_sum"] / n

        # R' = |mean(vec)| / mean(|vec|)
        q_R_layer = q_mean_mag.numpy() / np.maximum(q_abs_mean.numpy(), args.eps)
        k_R_layer = k_mean_mag.numpy() / np.maximum(k_abs_mean.numpy(), args.eps)

        q_R[i] = q_R_layer.mean(axis=0)   # head 平均
        k_R[i] = k_R_layer

        # 贡献：|mean q| * |mean k|
        contrib = q_mean_mag.numpy() * k_mean_mag.numpy()[None, :]  # [H, D]
        denom = contrib.sum(axis=1, keepdims=True).clip(min=args.eps)
        ratio = contrib / denom           # [H, D]
        contrib_ratio[i] = ratio.mean(axis=0)  # head 平均

    os.makedirs(os.path.dirname(args.out_prefix) or ".", exist_ok=True)

    def heatmap(mat, title, cbar_label, fname, cmap):
        fig, ax = plt.subplots(figsize=(12, max(6, L * 0.18)))
        im = ax.imshow(mat, aspect="auto", cmap=cmap, origin="lower",
                       extent=[-0.5, D - 0.5, -0.5, L - 0.5])
        ax.set_xlabel("Feature Group (0-31: RoPE, 32-63: NoPE)")
        ax.set_ylabel("Layer")
        ax.set_title(title)
        
        # 加上中间分割线，区分 RoPE 和 NoPE
        ax.axvline(x=31.5, color='white', linestyle='--', linewidth=1.5, alpha=0.8)
        
        ax.set_yticks(range(L))
        ax.set_yticklabels([f"L{l}" for l in layers], fontsize=7)
        fig.colorbar(im, ax=ax, label=cbar_label)
        fig.tight_layout()
        fig.savefig(fname, dpi=200)
        plt.close(fig)
        print(f"saved {fname}")

    heatmap(q_R, "Q: R' (|mean(vec)| / mean(|vec|)), head-averaged",
            "R'", args.out_prefix + "_q_R.png", "viridis")
    heatmap(k_R, "K: R' (|mean(vec)| / mean(|vec|))",
            "R'", args.out_prefix + "_k_R.png", "viridis")
    heatmap(contrib_ratio, "QK offline-mean contribution share per feature group (head-avg)",
            "share", args.out_prefix + "_qk_contrib.png", "magma")

    np.savez(
        args.out_prefix + "_data.npz",
        layers=np.array(layers), q_R=q_R, k_R=k_R, contrib_ratio=contrib_ratio,
    )
    print(f"saved {args.out_prefix}_data.npz")

if __name__ == "__main__":
    main()