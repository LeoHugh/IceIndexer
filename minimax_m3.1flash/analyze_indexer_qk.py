#!/usr/bin/env python3
"""对已采集的 MiniMax-M3.1 indexer q/k 做「token 维平均 → 样本间对比 → 样本间平均」。

输入布局（dump_minimax_m31_qk.py 的产物）：
  <root>/pp00_tp00/sample000/layer_000/{q_head00.bin, k.bin, meta.json, *.jsonl}
  ...  q head 分布在 tp00/tp02/tp04/tp06，k 只在 tp00

处理：
  1. 每条样本、每一层、每个 head：对 128k token 维求平均，得到 128 维向量；
  2. 对比 10 条样本：全局/逐层 cosine 相似度、相对 L2、跨样本 std；
  3. 对 10 条样本求平均，并保存 std。

输出（<out> 默认 <root>/analysis）：
  means_per_sample.npz      q[S,L,H,D] / k[S,L,D]（float32）
  final_mean.npz            q_mean/q_std[L,H,D]、k_mean/k_std[L,D]
  pairwise_cosine_q.csv     10x10 全局 cosine
  pairwise_cosine_k.csv
  pairwise_rel_l2_q.csv     相对 L2 距离
  layer_head_stats_q.csv    每层每 head 的跨样本统计
  layer_k_stats.csv
  summary.txt
"""

import argparse
import csv
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

DTYPE_MAP = {
    "bf16": (np.uint16, torch.bfloat16),
    "fp16": (np.float16, torch.float16),
    "fp32": (np.float32, torch.float32),
}


def read_meta(layer_dir):
    p = os.path.join(layer_dir, "meta.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return {}


def token_mean(path, dim, dtype_name="bf16"):
    """读 .bin（行优先 [T, dim]），返回 (float32 均值向量, token 数)。"""
    np_dtype, torch_dtype = DTYPE_MAP.get(dtype_name, DTYPE_MAP["bf16"])
    raw = np.fromfile(path, dtype=np_dtype)
    if raw.size == 0 or raw.size % dim != 0:
        raise ValueError(f"{path}: size={raw.size} 不是 {dim} 的整数倍")
    t = torch.from_numpy(raw).view(torch_dtype).float().reshape(-1, dim)
    return t.mean(dim=0), t.shape[0]


def discover(root):
    tp_dirs = sorted(
        d for d in os.listdir(root)
        if d.startswith("pp") and os.path.isdir(os.path.join(root, d))
    )
    if not tp_dirs:
        raise SystemExit(f"{root} 下没找到 pp00_tp* 目录")
    base_tp = tp_dirs[0]
    samples = sorted(
        d for d in os.listdir(os.path.join(root, base_tp))
        if d.startswith("sample")
    )
    layers = sorted(
        int(d.split("_")[1])
        for d in os.listdir(os.path.join(root, base_tp, samples[0]))
        if d.startswith("layer_")
    )
    return tp_dirs, samples, layers


def find_head_files(root, sample, layer):
    """返回 {head: bin_path} 与 k 的 bin_path（k 在任意 tp 下取第一个）。"""
    heads = {}
    k_path = None
    for tp in sorted(os.listdir(root)):
        if not tp.startswith("pp"):
            continue
        d = os.path.join(root, tp, sample, f"layer_{layer:03d}")
        if not os.path.isdir(d):
            continue
        for fn in os.listdir(d):
            if fn.startswith("q_head") and fn.endswith(".bin"):
                heads[int(fn[6:8])] = os.path.join(d, fn)
            elif fn == "k.bin" and k_path is None:
                k_path = os.path.join(d, fn)
    return heads, k_path


def cosine_matrix(x):
    xn = F.normalize(x, dim=1)
    return (xn @ xn.T).clamp(-1.0, 1.0)


def upper_values(m):
    idx = torch.triu_indices(m.shape[0], m.shape[1], offset=1)
    return m[idx[0], idx[1]]


def nanstd(x, dim=0):
    m = torch.nanmean(x, dim=dim, keepdim=True)
    return torch.sqrt(torch.nanmean((x - m) ** 2, dim=dim))


def write_matrix_csv(path, mat, ids):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([""] + ids)
        for i, rid in enumerate(ids):
            w.writerow([rid] + [f"{float(v):.8f}" for v in mat[i]])


def layer_stats_csv(path, arr):
    """arr: [S, L, H, D] -> 每个 (layer, head) 的跨样本统计。"""
    S, L, H, _ = arr.shape
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "layer", "head", "mean_norm", "std_norm",
            "mean_cosine", "min_cosine", "std_cosine",
            "mean_rel_l2", "max_rel_l2",
        ])
        for l in range(L):
            for h in range(H):
                x = arr[:, l, h, :]                       # [S, D]
                norms = x.norm(dim=1)
                cos = upper_values(cosine_matrix(x)) if S > 1 else torch.tensor([1.0])
                if S > 1:
                    diff = x[:, None, :] - x[None, :, :]
                    rel = diff.norm(dim=-1) / norms[:, None].clamp_min(1e-6)
                    rel_vals = upper_values(rel)
                else:
                    rel_vals = torch.tensor([0.0])
                w.writerow([
                    l, h,
                    f"{float(norms.mean()):.6f}", f"{float(norms.std()):.6f}",
                    f"{float(cos.mean()):.8f}", f"{float(cos.min()):.8f}",
                    f"{float(cos.std()):.8f}",
                    f"{float(rel_vals.mean()):.6f}", f"{float(rel_vals.max()):.6f}",
                ])


def k_stats_csv(path, arr):
    """arr: [S, L, D]"""
    S, L, _ = arr.shape
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "layer", "mean_norm", "std_norm",
            "mean_cosine", "min_cosine", "std_cosine",
            "mean_rel_l2", "max_rel_l2",
        ])
        for l in range(L):
            x = arr[:, l, :]
            norms = x.norm(dim=1)
            cos = upper_values(cosine_matrix(x)) if S > 1 else torch.tensor([1.0])
            if S > 1:
                diff = x[:, None, :] - x[None, :, :]
                rel = diff.norm(dim=-1) / norms[:, None].clamp_min(1e-6)
                rel_vals = upper_values(rel)
            else:
                rel_vals = torch.tensor([0.0])
            w.writerow([
                l,
                f"{float(norms.mean()):.6f}", f"{float(norms.std()):.6f}",
                f"{float(cos.mean()):.8f}", f"{float(cos.min()):.8f}",
                f"{float(cos.std()):.8f}",
                f"{float(rel_vals.mean()):.6f}", f"{float(rel_vals.max()):.6f}",
            ])


def split_analysis(out, samples, layers, heads, q, k, split):
    """按维度切分（如前64/后64）分别计算样本间相似度。"""
    S, L, H, D = q.shape
    if split <= 0 or 2 * split != D:
        print(f"[warn] split_dims={split} 不适用于 dim={D}，跳过", flush=True)
        return
    segs = [("front", slice(0, split)), ("back", slice(split, D))]
    lines = [f"split_dims={split}: dims 0..{split - 1} / {split}..{D - 1}", ""]

    for name, sl in segs:
        for tag, arr in (("q", q), ("k", k)):
            flat = arr[..., sl].reshape(S, -1)
            cos = cosine_matrix(flat)
            vals = upper_values(cos)
            write_matrix_csv(
                os.path.join(out, f"split_{name}_cosine_{tag}.csv"), cos, samples
            )
            lines.append(
                f"{tag} {name:5s}: cos mean={float(vals.mean()):.8f} "
                f"min={float(vals.min()):.8f} max={float(vals.max()):.8f} "
                f"std={float(vals.std()):.8f}"
            )
        for hi, h in enumerate(heads):
            x = q[:, :, hi, sl].reshape(S, -1)
            cc = upper_values(cosine_matrix(x))
            lines.append(
                f"  q head{h} {name:5s}: mean={float(cc.mean()):.8f} "
                f"min={float(cc.min()):.8f}"
            )
        lines.append("")

    rows = []
    for li, l in enumerate(layers):
        row = [l]
        for tag, arr in (("q", q), ("k", k)):
            for _, sl in segs:
                x = arr[:, li][..., sl].reshape(S, -1)
                row.append(float(upper_values(cosine_matrix(x)).mean()))
        rows.append(row)
    with open(os.path.join(out, "split_dims_layer_stats.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer", "q_front_cos", "q_back_cos", "k_front_cos", "k_back_cos"])
        for row in rows:
            w.writerow([row[0]] + [f"{v:.8f}" for v in row[1:]])

    def worst(col, k=5):
        return sorted(((r[col], r[0]) for r in rows))[:k]

    lines.append("q 后64维最不一致的层:")
    lines += [f"  layer_{l:03d}: {c:.8f}" for c, l in worst(2)]
    lines.append("q 前64维最不一致的层:")
    lines += [f"  layer_{l:03d}: {c:.8f}" for c, l in worst(1)]
    lines.append("k 后64维最不一致的层:")
    lines += [f"  layer_{l:03d}: {c:.8f}" for c, l in worst(4)]
    lines.append("k 前64维最不一致的层:")
    lines += [f"  layer_{l:03d}: {c:.8f}" for c, l in worst(3)]

    Lrows = len(rows)
    if Lrows:
        av = lambda i: sum(r[i] for r in rows) / Lrows
        lines += [
            "",
            f"layer-average q: front={av(1):.8f} back={av(2):.8f} gap={av(1) - av(2):+.8f}",
            f"layer-average k: front={av(3):.8f} back={av(4):.8f} gap={av(3) - av(4):+.8f}",
        ]

    text = "\n".join(lines)
    with open(os.path.join(out, f"split{split}_summary.txt"), "w") as f:
        f.write(text + "\n")
    print(text, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/data1/minimax_m31_indexer_qk_norm")
    ap.add_argument("--out", default="")
    ap.add_argument("--samples", default="", help="只处理这些 sample，如 000,001")
    ap.add_argument("--from-npz", default="", help="复用已有 means_per_sample.npz，跳过读原始 bin")
    ap.add_argument(
        "--split-dims", type=int, default=0,
        help="额外按维度切分统计相似度，如 64 表示前64维/后64维",
    )
    args = ap.parse_args()

    root = args.root
    out = args.out or os.path.join(root, "analysis")
    os.makedirs(out, exist_ok=True)

    if args.from_npz:
        z = np.load(args.from_npz)
        q_means = torch.from_numpy(z["q"]).float()
        k_means = torch.from_numpy(z["k"]).float()
        samples = [str(x) for x in z["samples"]]
        layers = [int(x) for x in z["layers"]]
        heads = [int(x) for x in z["heads"]]
        S, L, H, dim = q_means.shape
        dtype_name = "cached"
        print(
            f"[info] reuse {args.from_npz}: samples={S} layers={L} "
            f"heads={heads} dim={dim}",
            flush=True,
        )
    else:
        tp_dirs, samples, layers = discover(root)
        if args.samples:
            wanted = {f"sample{s.strip()}" for s in args.samples.split(",")}
            samples = [s for s in samples if s in wanted]
        print(f"[info] samples={len(samples)} layers={len(layers)} tp_dirs={tp_dirs}", flush=True)

        first_meta = read_meta(os.path.join(root, tp_dirs[0], samples[0], f"layer_{layers[0]:03d}"))
        dtype_name = first_meta.get("dtype", "bf16")
        dim = int(first_meta.get("idx_head_dim", 128))
        print(f"[info] dtype={dtype_name} dim={dim}", flush=True)

        # 发现 head 集合
        head_set = set()
        for l in layers:
            hs, _ = find_head_files(root, samples[0], l)
            head_set.update(hs)
        heads = sorted(head_set)
        H = len(heads)
        L = len(layers)
        S = len(samples)
        print(f"[info] heads={heads}", flush=True)

        q_means = torch.full((S, L, H, dim), float("nan"))
        k_means = torch.full((S, L, dim), float("nan"))

        for si, sample in enumerate(samples):
            for li, l in enumerate(layers):
                head_files, k_path = find_head_files(root, sample, l)
                for hi, h in enumerate(heads):
                    p = head_files.get(h)
                    if p is None:
                        continue
                    vec, _ = token_mean(p, dim, dtype_name)
                    q_means[si, li, hi] = vec
                if k_path is not None:
                    vec, _ = token_mean(k_path, dim, dtype_name)
                    k_means[si, li] = vec
            print(f"[done] {sample} ({si + 1}/{S})", flush=True)

    # 保存每条样本的 token-mean
    if not args.from_npz:
        np.savez_compressed(
            os.path.join(out, "means_per_sample.npz"),
            q=q_means.numpy(),
            k=k_means.numpy(),
            samples=np.array(samples),
            layers=np.array(layers),
            heads=np.array(heads),
        )

    # 样本间对比
    q_flat = q_means.reshape(S, -1)
    k_flat = k_means.reshape(S, -1)
    q_cos = cosine_matrix(q_flat)
    k_cos = cosine_matrix(k_flat)
    write_matrix_csv(os.path.join(out, "pairwise_cosine_q.csv"), q_cos, samples)
    write_matrix_csv(os.path.join(out, "pairwise_cosine_k.csv"), k_cos, samples)

    # 相对 L2：||xi-xj|| / mean(||xi||,||xj||)
    qn = q_flat.norm(dim=1)
    q_rel = (q_flat[:, None, :] - q_flat[None, :, :]).norm(dim=-1) / (
        0.5 * (qn[:, None] + qn[None, :])
    ).clamp_min(1e-6)
    write_matrix_csv(os.path.join(out, "pairwise_rel_l2_q.csv"), q_rel, samples)

    q_vals = upper_values(q_cos)
    k_vals = upper_values(k_cos)

    # 逐层统计
    layer_stats_csv(os.path.join(out, "layer_head_stats_q.csv"), q_means)
    k_stats_csv(os.path.join(out, "layer_k_stats.csv"), k_means)

    # 10 条样本平均
    q_mean = torch.nanmean(q_means, dim=0)
    k_mean = torch.nanmean(k_means, dim=0)
    q_std = nanstd(q_means, dim=0)
    k_std = nanstd(k_means, dim=0)
    np.savez_compressed(
        os.path.join(out, "final_mean.npz"),
        q_mean=q_mean.numpy(), q_std=q_std.numpy(),
        k_mean=k_mean.numpy(), k_std=k_std.numpy(),
        layers=np.array(layers), heads=np.array(heads),
    )

    if args.split_dims:
        split_analysis(out, samples, layers, heads, q_means, k_means, args.split_dims)

    # 逐层 cross-sample cosine 的极值层
    per_layer_cos = []
    for l in range(L):
        x = q_means[:, l].reshape(S, -1)
        per_layer_cos.append((float(upper_values(cosine_matrix(x)).mean()), l))
    per_layer_cos.sort()

    lines = [
        f"samples={S} layers={L} heads={H} dim={dim} dtype={dtype_name}",
        "",
        f"q global pairwise cosine : mean={float(q_vals.mean()):.8f} "
        f"min={float(q_vals.min()):.8f} max={float(q_vals.max()):.8f} std={float(q_vals.std()):.8f}",
        f"k global pairwise cosine : mean={float(k_vals.mean()):.8f} "
        f"min={float(k_vals.min()):.8f} max={float(k_vals.max()):.8f} std={float(k_vals.std()):.8f}",
        f"q global rel-L2         : mean={float(upper_values(q_rel).mean()):.6f} "
        f"max={float(upper_values(q_rel).max()):.6f}",
        "",
        "least similar (layer, mean cross-sample cosine of q):",
    ]
    for c, l in per_layer_cos[:5]:
        lines.append(f"  layer_{l:03d}: {c:.8f}")
    lines += [
        "",
        "most similar:",
    ]
    for c, l in per_layer_cos[-5:]:
        lines.append(f"  layer_{l:03d}: {c:.8f}")
    lines += [
        "",
        f"per-sample means : {os.path.join(out, 'means_per_sample.npz')}",
        f"10-sample mean   : {os.path.join(out, 'final_mean.npz')}",
    ]

    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
