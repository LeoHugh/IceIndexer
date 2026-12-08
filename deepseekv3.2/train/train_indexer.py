#!/usr/bin/env python3
"""在 sglang 里跑 DSA indexer warm-up 训练的驱动脚本。

流程：设置环境变量 → 启动 sgl.Engine（TP 子进程通过 sitecustomize 装上 hook）
      → 逐条序列做 prefill（max_new_tokens=1）→ 训练全部在 hook 里完成。

chunked prefill（--chunk，默认 8192）：每个块训练一次，K 侧反向推迟到序列最后一块；
每次 generate 前把序列长度写入 <out>/_cur_seq.json，hook 据此判断最后一块。

主干 full attention：设置 SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD >= 序列长度，
DSA backend 的 set_dsa_prefill_impl 会置 use_mha=True，prefill 走 MHA_ONE_SHOT（FA3 dense 因果注意力），
不经过稀疏 kernel。

数据：jsonl，每行 {"input_ids": [...]} 或 {"text": "..."}；
      超过 --max-len 的文档切成多段，短于 --min-len 的段丢弃。

示例：
  python train_indexer.py --model /models/DeepSeek-V3.2 --data long.jsonl \
      --out /ckpt/indexer_warmup --tp 8 --max-len 32768 --min-len 8192 \
      --center-file centers.npz --bands all --accum 4 --lr 1e-4
"""

import argparse
import dataclasses
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, nargs="+", help="一个或多个 jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=32768)
    ap.add_argument("--min-len", type=int, default=4096)
    ap.add_argument("--max-samples", type=int, default=0, help="0 = 全部")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    # 训练超参
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-center", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--bands", default="all", help='all | none | "16:32"')
    ap.add_argument("--center-file", default=None)
    ap.add_argument("--layers", default="all")
    ap.add_argument("--min-pos", type=int, default=0)
    ap.add_argument("--row-frac", type=float, default=1.0)
    ap.add_argument("--matmul", default="fp32", choices=["fp32", "tf32", "bf16"],
                    help="score 矩阵乘精度：bf16 = bf16 输入 + fp32 输出，最快；tf32 次之")
    ap.add_argument("--proj", default="fp32", choices=["fp32", "bf16"])
    ap.add_argument("--q-chunk", type=int, default=128, help="FlashKL 的 query 块行数")
    ap.add_argument("--key-block", type=int, default=2048, help="FlashKL 的 key 块大小")
    # torch profiler：跑在 scheduler 子进程内部，不做外部注入
    ap.add_argument("--profile-at", type=int, default=-1,
                    help="在第 N 条序列（从 0 计）的 prefill step 上启动 profiler；-1 关闭")
    ap.add_argument("--profile-dir", default=None, help="trace 输出目录，--profile-at >= 0 时必填")
    ap.add_argument("--profile-steps", type=int, default=1,
                    help="抓多少个 prefill step（1 step = 1 个 chunk，实际覆盖约 N+1 个 chunk）")
    ap.add_argument("--exact-kl", action="store_true")
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--no-train", action="store_true", help="不装训练 hook，只跑 MHA dense 前向（可用来探测显存上限）")
    ap.add_argument("--no-check", action="store_true", help="关闭每层前 2 条序列的自检（重算 p·v 对比 FA3 输出）")
    ap.add_argument("--no-offload", action="store_true", help="影子参数 / Adam 状态常驻 GPU（61 层约 13.6GB，96GB 卡不建议）")
    ap.add_argument("--no-mem-log", action="store_true")
    # sglang
    ap.add_argument(
        "--mem-frac",
        type=float,
        default=None,
        help="mem_fraction_static；不设则用 sglang 默认值。KV pool 只需略大于 --max-len，其余显存留给激活与训练",
    )
    ap.add_argument("--kv-cache-dtype", default="auto",
                    help="建议 auto（bf16）：chunked 模式下前缀 key 从 KV cache 读，fp8 会给目标概率带来量化误差")
    ap.add_argument("--chunk", type=int, default=8192, help="chunked_prefill_size；<=0 关闭（整条一次 prefill）")
    ap.add_argument("--kbuf-device", default="cuda", choices=["cuda", "cpu"],
                    help="indexer K / dK 跨块缓存的位置；训练层多且序列很长时用 cpu")
    ap.add_argument(
        "--watchdog-timeout",
        type=float,
        default=3600,
        help="scheduler watchdog 超时秒数；sglang 默认 300s，初始化 JIT 编译 + DeepGEMM 预热会超过它导致被 SIGQUIT",
    )
    ap.add_argument("--ckpt", default=None, help="FP8 权重所在 HF checkpoint 目录，默认等于 --model")
    ap.add_argument(
        "--enforce-disable-flashinfer-allreduce-fusion",
        action="store_true",
        help="透传给 ServerArgs：强制关闭 FlashInfer 的 allreduce fusion",
    )
    return ap.parse_args()


def load_segments(paths, model, max_len, min_len):
    tok = None
    segs = []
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
                for st in range(0, len(ids), max_len):
                    seg = ids[st : st + max_len]
                    if len(seg) >= min_len:
                        segs.append(seg)
    return segs


def _write_seq_len(path, idx, n):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"seq": idx, "len": n}, f)
    os.replace(tmp, path)  # 原子替换，TP 子进程不会读到半个文件


def main():
    a = parse_args()
    if a.profile_at >= 0 and not a.profile_dir:
        raise SystemExit("--profile-at 需要同时指定 --profile-dir")
    os.makedirs(a.out, exist_ok=True)

    segs = load_segments(a.data, a.model, a.max_len, a.min_len)
    rng = random.Random(a.seed)
    order = []
    for _ in range(a.epochs):
        ep = list(range(len(segs)))
        rng.shuffle(ep)
        order += ep
    if a.max_samples > 0:
        order = order[: a.max_samples]
    total_steps = len(order) // max(1, a.accum)
    if total_steps == 0 and not a.no_train:
        raise SystemExit(f"样本数 {len(order)} 不足一个 optimizer step（accum={a.accum}）")
    print(f"segments={len(segs)} sequences={len(order)} total_steps={total_steps}", flush=True)

    env = {
        "INDEXER_TRAIN_OUT_DIR": a.out,
        "INDEXER_TRAIN_ENABLE": "0" if a.no_train else "1",
        "INDEXER_TRAIN_CHECK": "0" if a.no_check else "1",
        "INDEXER_TRAIN_CKPT": a.ckpt or a.model,
        "INDEXER_TRAIN_BANDS": a.bands,
        "INDEXER_TRAIN_LAYERS": a.layers,
        "INDEXER_TRAIN_LR": str(a.lr),
        "INDEXER_TRAIN_LR_CENTER": str(a.lr_center),
        "INDEXER_TRAIN_WD": str(a.wd),
        "INDEXER_TRAIN_WARMUP": str(a.warmup),
        "INDEXER_TRAIN_TOTAL_STEPS": str(total_steps),
        "INDEXER_TRAIN_ACCUM": str(a.accum),
        "INDEXER_TRAIN_CLIP": str(a.clip),
        # 与数据过滤阈值一致，保证每条序列都参与训练（step 计数与 total_steps 对齐）
        "INDEXER_TRAIN_MIN_SEQ": str(a.min_len),
        "INDEXER_TRAIN_MIN_POS": str(a.min_pos),
        "INDEXER_TRAIN_ROW_FRAC": str(a.row_frac),
        "INDEXER_TRAIN_SEED": str(a.seed),
        "INDEXER_TRAIN_MATMUL": a.matmul,
        "INDEXER_TRAIN_PROJ": a.proj,
        "INDEXER_TRAIN_Q_CHUNK": str(a.q_chunk),
        "INDEXER_TRAIN_KEY_BLOCK": str(a.key_block),
        "INDEXER_TRAIN_KBUF_DEVICE": a.kbuf_device,
        "INDEXER_TRAIN_MAX_LEN": str(a.max_len),
        "INDEXER_TRAIN_SEQ_FILE": os.path.join(a.out, "_cur_seq.json"),
        "INDEXER_TRAIN_PREFILL_CHUNK": str(a.chunk),
        "INDEXER_TRAIN_EXACT_KL": "1" if a.exact_kl else "0",
        "INDEXER_TRAIN_SAVE_EVERY": str(a.save_every),
        "INDEXER_TRAIN_OFFLOAD": "0" if a.no_offload else "1",
        "INDEXER_TRAIN_MEM_LOG": "0" if a.no_mem_log else "1",
        # 主干走 MHA dense（FA3）：阈值 >= 最长序列，set_dsa_prefill_impl 才会置 use_mha=True
        "SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD": str(a.max_len + 64),
        # 稀疏路径的相关开关保持关闭（训练时不应走到稀疏路径）
        "SGLANG_ENABLE_DSA_Q8KV8_BORN_FP8_Q": "0",
        "SGLANG_ENABLE_DSA_Q8KV8_QPREP_OVERLAP": "0",
    }
    # use_mha 还要求 sum_seq_lens <= get_max_chunk_capacity()（默认 128K）
    if a.max_len + 64 > 128 * 1024:
        env["SGLANG_MAX_KV_CHUNK_CAPACITY"] = str(a.max_len + 64)
    if a.center_file:
        env["INDEXER_TRAIN_CENTER_FILE"] = a.center_file
    if a.resume:
        env["INDEXER_TRAIN_RESUME"] = a.resume
    os.environ.update(env)
    # 主路径必须用原版 indexer；不能同时采集
    for k in ("INDEXER_QK_CENTER_FILE", "INDEXER_QK_OUT_DIR"):
        os.environ.pop(k, None)
    os.environ["PYTHONPATH"] = HERE + os.pathsep + os.environ.get("PYTHONPATH", "")
    # hook 内临时张量的尺寸随训练块变化，开启 expandable segments 减少显存碎片（CUDA graph 已关闭）
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    sys.path.insert(0, HERE)
    with open(os.path.join(a.out, "run_config.json"), "w") as f:
        json.dump({"args": vars(a), "env": env}, f, indent=2)

    import dsa_indexer_train  # fork 启动子进程时，父进程里先装好

    dsa_indexer_train.install()

    import sglang as sgl
    from sglang.srt.server_args import ServerArgs

    want = dict(
        model_path=a.model,
        tp_size=a.tp,
        trust_remote_code=True,
        disable_cuda_graph=True,
        disable_piecewise_cuda_graph=True,
        enable_piecewise_cuda_graph=False,
        enable_torch_compile=False,
        enable_dp_attention=False,
        disable_radix_cache=True,
        chunked_prefill_size=a.chunk if a.chunk > 0 else -1,
        max_prefill_tokens=max(a.chunk, 16384) if a.chunk > 0 else max(a.max_len + 64, 16384),
        context_length=a.max_len + 64,
        max_running_requests=1,
        kv_cache_dtype=a.kv_cache_dtype,
        disable_overlap_schedule=True,
        random_seed=a.seed,
        skip_server_warmup=True,
        watchdog_timeout=a.watchdog_timeout,
        enforce_disable_flashinfer_allreduce_fusion=True,
    )
    try:
        fields = {f.name for f in dataclasses.fields(ServerArgs)}
    except TypeError:  # 新版 sglang 的 ServerArgs 是 msgspec Struct，不是 dataclass
        import msgspec

        fields = {f.name for f in msgspec.structs.fields(ServerArgs)}
    if a.mem_frac is not None:
        want["mem_fraction_static"] = a.mem_frac
    kwargs = {k: v for k, v in want.items() if k in fields}
    dropped = sorted(set(want) - set(kwargs))
    if dropped:
        print(f"[train_indexer] 当前 sglang 的 ServerArgs 没有这些字段，已忽略：{dropped}", flush=True)
    if a.profile_dir:
        # 必须在 Engine 初始化前设，scheduler 子进程通过 fork 继承
        os.makedirs(a.profile_dir, exist_ok=True)
        os.environ["SGLANG_TORCH_PROFILER_DIR"] = a.profile_dir
    engine = sgl.Engine(**kwargs)

    seq_file = os.environ["INDEXER_TRAIN_SEQ_FILE"]
    t0 = time.time()
    try:
        for i, si in enumerate(order):
            ids = segs[si]
            ts = time.time()
            if a.profile_at >= 0 and i == a.profile_at:
                # profile_by_stage=True 时 profiler 在下一个 prefill step 才真正开始，
                # 抓满 num_steps 后自动停止并落盘（每个 TP rank 一份），无需手动 stop_profile。
                engine.start_profile(
                    output_dir=a.profile_dir,
                    profile_by_stage=True,
                    num_steps=a.profile_steps,
                    activities=["CPU", "GPU"],
                    with_stack=False,
                    record_shapes=False,
                    profile_id="idx128k",
                )
                print(f"[train_indexer] profiler armed at seq {i}, traces -> {a.profile_dir}", flush=True)
            _write_seq_len(seq_file, i, len(ids))  # hook 据此判断哪一块是最后一块
            # max_new_tokens=0：只跑 prefill。训练只在 prefill 里发生，decode 没意义；
            # 而且 INDEXER_TRAIN_SKIP_MODEL_INDEXER=1 时 indexer K cache 已不分配，
            # 一旦进入 decode 的稀疏注意力就会越界。
            engine.generate(input_ids=ids, sampling_params={"max_new_tokens": 0, "temperature": 0.0})
            print(
                f"[{i + 1}/{len(order)}] len={len(ids)} {time.time() - ts:.1f}s "
                f"(elapsed {(time.time() - t0) / 60:.1f} min)",
                flush=True,
            )
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()