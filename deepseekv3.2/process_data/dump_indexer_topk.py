#!/usr/bin/env python3
"""离线起 DeepSeek-V3.2 的 sglang Engine，逐题抓取 DSA indexer top-k 选择并独立落盘。

特性：
- 支持 AA-LCR 目录（自动复用 run_aa_lcr_bench.py 拼装 documents + question）或 jsonl；
- 每道题独立落盘到 <out>/qid_{qid}/layerXXX.npz，题与题之间彻底清空 GPU/CPU 缓存，绝不叠加；
- 主进程通过 <out>/_current_sample.json 向 TP worker 同步当前 qid 与真实 seq_len；
- 除了按 --raw-stride 采样的正文行，强制全采每题末尾 --tail-tokens（默认 256）个 Question token。

用法示例（原版 / 离线 64 维各跑一遍，换 --model 和 --out 即可）：
  python dump_indexer_topk.py \
      --model /data1/DeepSeek-V3.2 \
      --data /home/user1/.cache/modelscope/datasets/evalscope--AA-LCR/snapshots/master \
      --out /home/user1/sglang/aalcr_topk_orig \
      --max-samples 5 --layers 0,10,20,30,45,60 \
      --bin 256 --q-stride 16 --raw-stride 1024 --tail-tokens 256

  # 用训练后的 indexer 权重（自动关闭 indexer fusion）：
  python dump_indexer_topk.py ... \
      --indexer-load-dir /home/user1/ckpt/indexer_128K/ckpt/step000100
  # 等价于 export INDEXER_LOAD_DIR=... SGLANG_DISABLE_DSA_INDEXER_FUSION=1
"""

from __future__ import annotations

import argparse
import atexit
import functools
import glob
import importlib.abc
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_TARGET_MODULES = ("sglang.srt.layers.attention.dsa.dsa_indexer",)
_TARGET_CLASS = "Indexer"

_INSTALLED = False
_ATEXIT_REGISTERED = False
_PATCHED = set()
_HOOKED_LAYERS = set()
_CFG = None
_AGG = {}   # layer -> GPU 聚合状态（仅当前题）
_RAW = {}   # layer -> list[{"pos": cpu int32, "idx": cpu int32}]（仅当前题）
_CUR_QID = None
_CUR_SEQ_LEN = None
_DIRTY = False
_TP_RANK = None
_WARNED = set()


# --------------------------------------------------------------------------- utils
def _log(msg):
    print(f"[dump_indexer_topk] {msg}", flush=True)


def _warn_once(key, msg):
    if key not in _WARNED:
        _WARNED.add(key)
        _log("WARNING: " + msg)


def _env_int(name, default):
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _config():
    global _CFG
    if _CFG is not None:
        return _CFG
    layers = os.environ.get("INDEXER_TOPK_LAYERS", "all").strip().lower()
    thrs = tuple(
        sorted(
            int(x)
            for x in os.environ.get("INDEXER_TOPK_THRESHOLDS", "64,256,1024,4096,16384").split(",")
            if x.strip()
        )
    )
    _CFG = {
        "out": os.environ.get("INDEXER_TOPK_OUT_DIR"),
        "bin": max(1, _env_int("INDEXER_TOPK_BIN", 256)),
        "q_stride": max(1, _env_int("INDEXER_TOPK_Q_STRIDE", 16)),
        "raw_stride": max(0, _env_int("INDEXER_TOPK_RAW_STRIDE", 1024)),
        "tail_tokens": max(0, _env_int("INDEXER_TOPK_TAIL_TOKENS", 256)),
        "sink": max(0, _env_int("INDEXER_TOPK_SINK", 128)),
        "layers": None if layers in ("", "all") else {int(x) for x in layers.split(",") if x.strip()},
        "thresholds": thrs,
    }
    return _CFG


def _meta_path(out_dir):
    return os.path.join(out_dir, "_current_sample.json")


def _write_meta(out_dir, qid, seq_len, idx):
    os.makedirs(out_dir, exist_ok=True)
    path = _meta_path(out_dir)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump({"qid": str(qid), "seq_len": int(seq_len), "idx": int(idx)}, f)
    os.replace(tmp, path)


def _read_meta(out_dir):
    path = _meta_path(out_dir)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _tp_rank():
    global _TP_RANK
    if _TP_RANK is not None:
        return _TP_RANK
    rank = 0
    try:
        from sglang.srt.distributed import get_tp_group

        rank = int(get_tp_group().rank_in_group)
    except Exception:
        try:
            import torch.distributed as dist

            if dist.is_initialized():
                rank = int(dist.get_rank())
        except Exception:
            pass
    _TP_RANK = rank
    return rank


def _find_forward_batch(args, kwargs):
    for item in list(args) + list(kwargs.values()):
        if item is not None and item.__class__.__name__ == "ForwardBatch":
            return item
    return None


def _first_topk_tensor(output):
    import torch

    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)):
        for item in output:
            if torch.is_tensor(item) and item.dim() == 2:
                return item
    return None


def _is_last_target_layer(layer):
    cfg = _config()
    if cfg["layers"] is not None:
        return layer == max(cfg["layers"])
    return bool(_HOOKED_LAYERS) and layer == max(_HOOKED_LAYERS)


def _prefix_len(fb, qpos):
    pl = getattr(fb, "extend_prefix_lens_cpu", None)
    if pl is not None and len(pl) >= 1:
        return int(pl[0])
    return int(qpos[0].item())


# --------------------------------------------------------------------------- 逐题状态与聚合
def _sync_sample_if_needed(prefix, fallback_len):
    global _CUR_QID, _CUR_SEQ_LEN, _DIRTY
    cfg = _config()
    if _CUR_QID is not None and prefix > 0:
        return
    meta = _read_meta(cfg["out"])
    if meta is None:
        if _CUR_QID is None:
            _CUR_QID = "0"
            _CUR_SEQ_LEN = int(fallback_len)
        return
    new_qid = str(meta["qid"])
    new_len = int(meta["seq_len"])
    if new_qid != _CUR_QID:
        if _DIRTY:
            _flush()
        _AGG.clear()
        _RAW.clear()
        _DIRTY = False
        _CUR_QID = new_qid
        _CUR_SEQ_LEN = new_len


def _state_for(layer, device, seq_len):
    import torch

    cfg = _config()
    nb = math.ceil(seq_len / cfg["bin"])
    st = _AGG.get(layer)
    if st is not None and st["nb"] == nb and st["heat"].device == device:
        return st
    st = {
        "nb": nb,
        "heat": torch.zeros(nb * nb, dtype=torch.int64, device=device),
        "local": torch.zeros(len(cfg["thresholds"]), nb, dtype=torch.int64, device=device),
        "dsum": torch.zeros(nb, dtype=torch.int64, device=device),
        "dcnt": torch.zeros(nb, dtype=torch.int64, device=device),
        "nsel": torch.zeros(nb, dtype=torch.int64, device=device),
        "sink": torch.zeros(nb, dtype=torch.int64, device=device),
    }
    _AGG[layer] = st
    return st


def _capture(indexer, fb, output):
    global _DIRTY
    import torch

    cfg = _config()
    if not cfg["out"]:
        return
    layer = int(getattr(indexer, "layer_id", -1))
    if cfg["layers"] is not None and layer not in cfg["layers"]:
        return
    if _tp_rank() != 0:
        return

    picks = _first_topk_tensor(output)
    if picks is None or picks.dim() != 2:
        return
    pos = getattr(fb, "positions", None)
    if pos is None or not torch.is_tensor(pos) or pos.numel() == 0:
        _warn_once(("pos", layer), f"layer {layer}: forward_batch.positions 不可用，跳过")
        return
    n = min(int(pos.numel()), int(picks.shape[0]))
    if n <= 0:
        return
    picks = picks[:n]
    qpos = pos.reshape(-1)[:n].to(torch.int64)

    prefix = _prefix_len(fb, qpos)
    _sync_sample_if_needed(prefix, fallback_len=prefix + n)
    seq_len = int(_CUR_SEQ_LEN or (prefix + n))

    # 1) 原始 picks 采样：正文按 raw_stride 采样 + 末尾 tail_tokens（Question 区）强制全采
    raw_mask = torch.zeros(n, dtype=torch.bool, device=qpos.device)
    if cfg["raw_stride"] > 0:
        raw_mask |= (qpos % cfg["raw_stride"] == 0)
    if cfg["tail_tokens"] > 0:
        tail_start = max(0, seq_len - cfg["tail_tokens"])
        raw_mask |= (qpos >= tail_start)
    raw_rows = torch.nonzero(raw_mask, as_tuple=False).reshape(-1)
    if raw_rows.numel():
        _RAW.setdefault(layer, []).append(
            {
                "pos": qpos.index_select(0, raw_rows).to(torch.int32).cpu(),
                "idx": picks.index_select(0, raw_rows).to(torch.int32).cpu(),
            }
        )
        _DIRTY = True

    # 2) 按 q_stride 采样做二维热力图与局部性统计
    qs = cfg["q_stride"]
    if qs > 1:
        sel = torch.nonzero(qpos % qs == 0, as_tuple=False).reshape(-1)
        qpos_s = qpos.index_select(0, sel) if sel.numel() > 0 else None
        picks_s = picks.index_select(0, sel) if sel.numel() > 0 else None
    else:
        qpos_s, picks_s = qpos, picks

    if qpos_s is not None:
        st = _state_for(layer, picks_s.device, seq_len)
        nb, bin_size = st["nb"], cfg["bin"]
        thrs = cfg["thresholds"]

        picks64 = picks_s.to(torch.int64)
        valid = picks64 >= 0
        qb = torch.clamp(qpos_s // bin_size, 0, nb - 1)
        kb = torch.clamp(picks64.clamp_min(0) // bin_size, 0, nb - 1)
        dist = qpos_s.unsqueeze(1) - picks64

        flat = qb.unsqueeze(1) * nb + kb
        invalid = torch.full_like(flat, nb * nb)
        flat = torch.where(valid, flat, invalid)
        st["heat"].add_(torch.bincount(flat.reshape(-1), minlength=nb * nb + 1)[: nb * nb])

        nvalid = valid.sum(dim=1)
        st["nsel"].index_add_(0, qb, nvalid)
        st["dcnt"].index_add_(0, qb, nvalid)
        st["dsum"].index_add_(0, qb, (dist.clamp_min(0) * valid).sum(dim=1))
        st["sink"].index_add_(0, qb, ((picks64 < cfg["sink"]) & valid).sum(dim=1))
        for i, thr in enumerate(thrs):
            st["local"][i].index_add_(0, qb, ((dist <= thr) & valid).sum(dim=1))
        _DIRTY = True

    # 3) 当前题最后一块的最后目标层：立即落盘并释放当前题缓存
    if _is_last_target_layer(layer) and (prefix + n >= seq_len):
        _flush()
        _AGG.clear()
        _RAW.clear()


def _flush():
    global _DIRTY
    if not _DIRTY or _CUR_QID is None:
        return
    import numpy as np
    import torch

    cfg = _config()
    if not cfg["out"] or not _AGG:
        return
    qid_dir = os.path.join(cfg["out"], f"qid_{_CUR_QID}")
    os.makedirs(qid_dir, exist_ok=True)
    seq_len = int(_CUR_SEQ_LEN or 0)
    for layer, st in sorted(_AGG.items()):
        nb = st["nb"]
        heat = st["heat"].reshape(nb, nb).cpu().numpy().astype(np.int32)
        payload = {
            "qid": np.asarray(_CUR_QID),
            "heat": heat,
            "bin": np.int64(cfg["bin"]),
            "seq_len": np.int64(seq_len),
            "kbins": np.int64(nb),
            "q_stride": np.int64(cfg["q_stride"]),
            "tail_tokens": np.int64(cfg["tail_tokens"]),
            "thresholds": np.asarray(cfg["thresholds"], dtype=np.int64),
            "local": st["local"].cpu().numpy().astype(np.int64),
            "dsum": st["dsum"].cpu().numpy(),
            "dcnt": st["dcnt"].cpu().numpy(),
            "nsel": st["nsel"].cpu().numpy().astype(np.int64),
            "sink": st["sink"].cpu().numpy().astype(np.int64),
            "sink_size": np.int64(cfg["sink"]),
        }
        raw = _RAW.get(layer)
        if raw:
            payload["raw_pos"] = torch.cat([r["pos"] for r in raw]).numpy().astype(np.int32)
            payload["raw_idx"] = torch.cat([r["idx"] for r in raw]).numpy().astype(np.int32)
        path = os.path.join(qid_dir, f"layer{layer:03d}.npz")
        tmp = path + f".tmp{os.getpid()}.npz"
        np.savez_compressed(tmp, **payload)
        os.replace(tmp, path)
    _DIRTY = False
    _log(f"qid={_CUR_QID} (len={seq_len}): flushed {len(_AGG)} layers -> {qid_dir}")


# --------------------------------------------------------------------------- hook
def _hook(indexer, args, kwargs, output):
    try:
        fb = _find_forward_batch(args, kwargs)
        if fb is None or output is None:
            return
        fm = getattr(fb, "forward_mode", None)
        if fm is None or not getattr(fm, "is_extend_without_speculative", lambda: False)():
            return
        if int(getattr(fb, "batch_size", 1) or 1) != 1:
            _warn_once("bs", f"batch_size={getattr(fb, 'batch_size', None)}，跳过（需要 --max-running-requests 1）")
            return
        _capture(indexer, fb, output)
    except Exception as exc:
        _warn_once(("cap", id(exc)), f"capture failed: {exc!r}")


def _attach(indexer):
    global _ATEXIT_REGISTERED
    if getattr(indexer, "_indexer_topk_attached", False):
        return
    indexer._indexer_topk_attached = True
    layer = int(getattr(indexer, "layer_id", -1))
    cfg = _config()
    if layer >= 0 and (cfg["layers"] is None or layer in cfg["layers"]):
        _HOOKED_LAYERS.add(layer)
    indexer.register_forward_hook(_hook, with_kwargs=True)
    if not _ATEXIT_REGISTERED:
        atexit.register(_flush)
        _ATEXIT_REGISTERED = True
    if _tp_rank() == 0:
        _log(f"hooked layer {layer}")


def _patch(module):
    cls = getattr(module, _TARGET_CLASS, None)
    if cls is None or getattr(cls, "_indexer_topk_patched", False):
        return
    cls._indexer_topk_patched = True
    orig_init = cls.__init__

    @functools.wraps(orig_init)
    def __init__(self, *args, __orig=orig_init, **kwargs):
        __orig(self, *args, **kwargs)
        try:
            _attach(self)
        except Exception as exc:
            _log(f"attach failed: {exc!r}")

    cls.__init__ = __init__
    _log(f"patched {module.__name__}.{_TARGET_CLASS}")


class _Loader(importlib.abc.Loader):
    def __init__(self, inner):
        self._inner = inner

    def create_module(self, spec):
        return self._inner.create_module(spec)

    def exec_module(self, module):
        self._inner.exec_module(module)
        try:
            _patch(module)
        except Exception as exc:
            _log(f"patch failed: {exc!r}")


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in _TARGET_MODULES or fullname in _PATCHED:
            return None
        spec = None
        for finder in sys.meta_path:
            if finder is self:
                continue
            fs = getattr(finder, "find_spec", None)
            if fs is None:
                continue
            spec = fs(fullname, path, target)
            if spec is not None:
                break
        if spec is None or spec.loader is None:
            return None
        _PATCHED.add(fullname)
        spec.loader = _Loader(spec.loader)
        return spec


def install():
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True
    sys.meta_path.insert(0, _Finder())
    for name in _TARGET_MODULES:
        module = sys.modules.get(name)
        if module is not None:
            try:
                _patch(module)
            except Exception as exc:
                _log(f"patch failed: {exc!r}")


# --------------------------------------------------------------------------- 数据加载（AA-LCR / jsonl）
def is_aa_lcr_dir(path):
    return os.path.isdir(path) and os.path.exists(os.path.join(path, "AA-LCR_Dataset.csv"))


def load_samples(data_path, model_path, qids_str, offset, limit, max_len):
    """返回 list[(qid_str, input_ids)]。"""
    if is_aa_lcr_dir(data_path):
        bench_dir = os.path.join(HERE, "run_bench")
        if bench_dir not in sys.path:
            sys.path.insert(0, bench_dir)
        from run_aa_lcr_bench import DocStore, build_prompt, load_questions
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        store = DocStore(data_path)
        rows = load_questions(data_path)
        wanted = {q.strip() for q in qids_str.split(",") if q.strip()}

        out = []
        seen = 0
        for row in rows:
            qid = (row.get("question_id") or "").strip()
            if wanted and qid not in wanted:
                continue
            if seen < offset:
                seen += 1
                continue
            docs, missing = store.read_set(row)
            if missing:
                _log(f"qid={qid} 缺文档 {len(missing)} 个，使用已读到的 {len(docs)} 个")
            if not docs:
                continue
            ids = tok(build_prompt(docs, row["question"]), add_special_tokens=True)["input_ids"]
            if max_len > 0 and len(ids) > max_len:
                _log(f"WARNING: qid={qid} 长度 {len(ids)} > max_len={max_len}，保留末尾 {max_len} token 以保住 Question")
                ids = ids[-max_len:]
            out.append((qid, ids))
            seen += 1
            if limit and len(out) >= limit:
                break
        return out

    # 普通 jsonl
    out = []
    n = 0
    with open(data_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if n < offset:
                n += 1
                continue
            obj = json.loads(line)
            ids = obj.get("input_ids")
            if ids:
                if max_len > 0 and len(ids) > max_len:
                    ids = ids[:max_len]
                qid = str(obj.get("id", obj.get("question_id", n)))
                out.append((qid, ids))
            n += 1
            if limit and len(out) >= limit:
                break
    return out


def _run_engine(a, samples):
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
        context_length=a.context_length,
        max_running_requests=1,
        kv_cache_dtype="fp8_e4m3",
        disable_overlap_schedule=True,
        skip_server_warmup=True,
        watchdog_timeout=3600,
        mem_fraction_static=a.mem_frac,
        enforce_disable_flashinfer_allreduce_fusion=True,
    )
    try:
        fields = {f.name for f in __import__("dataclasses").fields(ServerArgs)}
    except TypeError:
        import msgspec

        fields = {f.name for f in msgspec.structs.fields(ServerArgs)}
    kwargs = {k: v for k, v in want.items() if k in fields}

    engine = sgl.Engine(**kwargs)
    try:
        for i, (qid, ids) in enumerate(samples):
            _write_meta(a.out, qid=qid, seq_len=len(ids), idx=i)
            engine.generate(
                input_ids=ids,
                sampling_params={"max_new_tokens": 1, "temperature": 0.0},
            )
            _log(f"[{i + 1}/{len(samples)}] qid={qid} len={len(ids)} prefill done")
    finally:
        engine.shutdown()


# --------------------------------------------------------------------------- CLI
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="/data1/DeepSeek-V3.2")
    ap.add_argument("--data", required=True, help="AA-LCR 数据集目录 或 含 input_ids 的 jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--qids", default="", help="仅 AA-LCR：指定 question_id（逗号分隔，留空按顺序取）")
    ap.add_argument("--max-samples", type=int, default=5)
    ap.add_argument("--sample-offset", type=int, default=0)
    ap.add_argument("--max-len", type=int, default=0, help="0=不截断（受 context-length - 64 限制）")
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--layers", default="0,10,20,30,45,60", help="all 或逗号分隔，如 0,10,20,30,45,60")
    ap.add_argument("--bin", type=int, default=256, help="热力图桶宽（单题建议 256，保留细条纹）")
    ap.add_argument("--q-stride", type=int, default=16, help="热力图 query 采样步长（单题建议 16）")
    ap.add_argument("--raw-stride", type=int, default=1024, help="正文每 N 个位置落一份原始 top-2048")
    ap.add_argument("--tail-tokens", type=int, default=256, help="每题末尾强制全采的 Question token 数")
    ap.add_argument("--thresholds", default="64,256,1024,4096,16384")
    ap.add_argument("--sink", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--context-length", type=int, default=163840)
    ap.add_argument("--mem-frac", type=float, default=0.93)
    ap.add_argument(
        "--indexer-load-dir",
        default="",
        help="训练后的 indexer ckpt 目录（含 layerXXX.pt）；不给则沿用环境变量 INDEXER_LOAD_DIR。"
        "设置后会自动关掉 DSA indexer fusion（融合 kernel 没有 c_k 注入点）",
    )
    return ap.parse_args()


def main():
    a = parse_args()
    max_len = a.max_len if a.max_len > 0 else (a.context_length - 64)
    samples = load_samples(a.data, a.model, a.qids, a.sample_offset, a.max_samples, max_len)
    if not samples:
        raise SystemExit("没有读到样本")
    os.makedirs(a.out, exist_ok=True)
    _log(f"loaded {len(samples)} samples: {[(q, len(ids)) for q, ids in samples]}")

    env = {
        "INDEXER_TOPK_OUT_DIR": a.out,
        "INDEXER_TOPK_BIN": str(a.bin),
        "INDEXER_TOPK_Q_STRIDE": str(a.q_stride),
        "INDEXER_TOPK_RAW_STRIDE": str(a.raw_stride),
        "INDEXER_TOPK_TAIL_TOKENS": str(a.tail_tokens),
        "INDEXER_TOPK_THRESHOLDS": a.thresholds,
        "INDEXER_TOPK_SINK": str(a.sink),
        "INDEXER_TOPK_LAYERS": a.layers,
    }
    os.environ.update(env)
    os.environ["PYTHONPATH"] = HERE + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    sys.path.insert(0, HERE)

    # 可选：用 warm-up 训练后的 indexer 权重替换原版权重（dsa_indexer_load）
    load_dir = a.indexer_load_dir or os.environ.get("INDEXER_LOAD_DIR", "")
    if load_dir:
        load_dir = os.path.abspath(os.path.expanduser(load_dir))
        if not os.path.isdir(load_dir):
            raise SystemExit(f"indexer ckpt 目录不存在: {load_dir}")
        os.environ["INDEXER_LOAD_DIR"] = load_dir
        # 融合 kernel 把 norm+rope 做在一起，没有 c_k 的注入点，必须关掉
        os.environ["SGLANG_DISABLE_DSA_INDEXER_FUSION"] = "1"
        import dsa_indexer_load

        dsa_indexer_load.install()
        n_ckpt = len(glob.glob(os.path.join(load_dir, "layer*.pt")))
        _log(f"indexer ckpt -> {load_dir} ({n_ckpt} layer*.pt), DSA indexer fusion disabled")

    install()
    _run_engine(a, samples)


if __name__ == "__main__":
    main()