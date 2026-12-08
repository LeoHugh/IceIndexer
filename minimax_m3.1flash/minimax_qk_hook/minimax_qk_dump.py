"""MiniMax-M3.1 indexer q/k 采集 hook（外部注入，不修改 sglang 源码）。

采集阶段（M3_QK_STAGE）
----------------------
norm（默认）：`MiniMaxM3Attention._index_qk_norm()` 的输出，即
    GemmaRMSNorm 之后、indexer RoPE 之前 的 q / k。
    idx_q: [tokens, n_idx_heads_local * 128]（内部按 [tokens, H, 128] 落盘）
    idx_k: [tokens, 128]（单头，TP 间复制）
    为拿到这个中间量，hook 会强制该层走非融合的 Python norm 路径：
      - 置 _use_fused_qknorm_rope = False
      - 置 _combined_qknorm_ok   = False
    数值等价，但 prefill 会略慢（本来也要求 --disable-cuda-graph）。

post_rope：`MiniMaxSparseAttnBackend.forward_extend/forward_decode` 的
    idx_q / idx_k 入参，即 norm+RoPE 之后、sparse ops 之前的张量。

为什么 norm 阶段必须强制非融合
------------------------------
M3.1 的 norm+RoPE 默认走融合 kernel（minimax_qknorm_rope），RoPE 在 CUDA kernel
内部完成，Python 侧只能看到最终结果，无法拆分出 pre-RoPE 值。

环境变量
--------
M3_QK_OUT_DIR        必填；不设置则整个 hook 完全不参与
M3_QK_STAGE          norm(默认) / post_rope
M3_QK_ONLY_PREFILL   默认 1，只采 prefill
M3_QK_LAYERS         可选，如 "0,30,59"
M3_QK_CAST           可选 bf16(默认) / fp16 / fp32
M3_QK_TP_DEDUP       默认 1：同一 idx head 的多个 replica rank 只保留一个
M3_QK_WRITE_K_FROM   k 只在哪个 tp rank 上写，默认 0（k 在 TP 间复制）

产物布局
--------
<out>/pp00_tp00/sample_000/layer_003/
    meta.json               # 层号 / tp/pp / head_rank / shape / dtype / stage
    q_head00.bin            # 追加写入的原始字节
    q_head00.jsonl          # 每个 chunk 一行：offset / nbytes / seq_start / seq_end
    k.bin / k.jsonl

同一 layer 的多个 chunk 按到达顺序追加；jsonl 里记录了绝对位置区间
[seq_start, seq_end)，合并时按 seq_start 排序即可。
"""

from __future__ import annotations

import functools
import importlib.abc
import json
import os
import sys

_BACKEND_MODULE = "sglang.srt.layers.attention.minimax_sparse_backend"
_MODEL_MODULE = "sglang.srt.models.minimax_m3"

_INSTALLED = False
_PATCHED_MODULES = set()
_HANDLES = {}
_OFFSETS = {}
_META_WRITTEN = set()
_RANKS = {}
_WARNED = set()


# --------------------------------------------------------------------------- utils
def _env(name, default=None):
    return os.environ.get(name, default)


def _int_env(name, default):
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _stage():
    return _env("M3_QK_STAGE", "norm").strip().lower()


def _ranks():
    if _RANKS:
        return _RANKS
    pp = tp = 0
    resolved = False
    try:
        # 注意：sglang.srt.distributed 只导出了 get_tp_group，
        # get_pp_group 在 distributed.parallel_state 里。
        from sglang.srt.distributed import get_tp_group
        from sglang.srt.distributed.parallel_state import get_pp_group

        tp = int(get_tp_group().rank_in_group)
        pp = int(get_pp_group().rank_in_group)
        resolved = True
    except Exception:
        try:
            import torch.distributed as dist

            if dist.is_initialized():
                tp = int(dist.get_rank())
                resolved = True
        except Exception:
            pass
    _RANKS.update(pp=pp, tp=tp, resolved=resolved)
    if _env("M3_QK_OUT_DIR"):
        print(
            f"[minimax_qk_dump] rank tp={tp} pp={pp} resolved={resolved} pid={os.getpid()}",
            flush=True,
        )
    return _RANKS


def _safe(name):
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in str(name))


def _raw_bytes(tensor, cast):
    import torch

    t = tensor.detach().to(device="cpu").contiguous()
    if cast == "bf16":
        t = t.to(torch.bfloat16)
        # numpy 没有 bfloat16，按同位宽的 uint16 落地，meta 里记录 bf16
        return t.view(torch.uint16).numpy().tobytes()
    if cast == "fp16":
        return t.to(torch.float16).numpy().tobytes()
    return t.to(torch.float32).numpy().tobytes()


def _append_bytes(path, raw):
    h = _HANDLES.get(path)
    if h is None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        h = open(path, "wb")
        _HANDLES[path] = h
        _OFFSETS[path] = 0
    off = _OFFSETS[path]
    h.write(raw)
    h.flush()
    _OFFSETS[path] = off + len(raw)
    return off, len(raw)


def _append_jsonl(path, record):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _ensure_meta(base_dir, **info):
    path = os.path.join(base_dir, "meta.json")
    if path in _META_WRITTEN:
        return
    _META_WRITTEN.add(path)
    os.makedirs(base_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)


def _cpu_list(fb, name):
    """forward_batch 上的 CPU 长度列表；tensor/list 都兼容。"""
    value = getattr(fb, name, None)
    if value is None:
        return None
    try:
        return [int(x) for x in value]
    except Exception:
        return None


def _request_ids(fb):
    rids = getattr(fb, "rids", None)
    if rids:
        return [str(r) for r in rids]
    req_pool = getattr(fb, "req_pool_indices", None)
    try:
        return [f"req{int(x)}" for x in req_pool]
    except Exception:
        return ["req0"]


def _is_decode_or_idle(fb):
    try:
        return fb.forward_mode.is_decode_or_idle()
    except Exception:
        return False


def _request_slices(fb, total_rows, mode):
    """返回 [(rid, start, n_rows), ...]；按请求在 batch 中的顺序切行。"""
    rids = _request_ids(fb)
    n_req = len(rids)
    if mode == "extend":
        ext_n = _cpu_list(fb, "extend_seq_lens_cpu")
        ext_p = _cpu_list(fb, "extend_prefix_lens_cpu")
        seq_cpu = _cpu_list(fb, "seq_lens_cpu")
        if ext_n and len(ext_n) == n_req:
            ns = ext_n
        else:
            ns = [total_rows // max(n_req, 1)] * n_req
        if ext_p and len(ext_p) == n_req:
            starts = ext_p
        elif seq_cpu and len(seq_cpu) == n_req:
            starts = [seq_cpu[i] - ns[i] for i in range(n_req)]
        else:
            starts = [0] * n_req
    else:
        seq_cpu = _cpu_list(fb, "seq_lens_cpu")
        ns = [1] * n_req
        starts = (
            [seq_cpu[i] - 1 for i in range(n_req)]
            if seq_cpu and len(seq_cpu) == n_req
            else [0] * n_req
        )

    out = []
    offset = 0
    for i, rid in enumerate(rids):
        n_i = int(ns[i])
        if n_i <= 0:
            continue
        out.append((rid, int(starts[i]), n_i, offset))
        offset += n_i
    return out


def _plan(layer_like, mode, layer_id=None):
    """公共过滤与 rank/头信息；返回 None 表示本 rank 不写。"""
    out_dir = _env("M3_QK_OUT_DIR")
    if not out_dir:
        return None
    if _env("M3_QK_ONLY_PREFILL", "1") == "1" and mode == "decode":
        return None

    ranks = _ranks()
    if not ranks.get("resolved", True):
        # 拿不到 tp rank 时绝不能都按 rank0 写，否则多 rank 会互相覆盖
        if "rank_unresolved" not in _WARNED:
            _WARNED.add("rank_unresolved")
            print(
                "[minimax_qk_dump] ERROR: tp rank unresolved, refuse to write",
                flush=True,
            )
        return None

    if layer_id is None:
        layer_id = getattr(layer_like, "layer_id", -1)
    layer_id = int(layer_id)
    if layer_id < 0:
        # 之前出现过的坑：层号取不到会写进 layer_-01，导致所有层数据混在一起
        print(
            "[minimax_qk_dump] WARNING: layer_id not resolved, skip dump",
            flush=True,
        )
        return None
    want_layers = _env("M3_QK_LAYERS")
    if want_layers and str(layer_id) not in {s.strip() for s in want_layers.split(",")}:
        return None

    pp_rank, tp_rank = ranks["pp"], ranks["tp"]
    replica_size = int(getattr(layer_like, "idx_replica_size", 1) or 1)
    head_rank = getattr(layer_like, "idx_head_rank", None)
    if head_rank is None:
        head_rank = tp_rank // max(replica_size, 1)
    head_rank = int(head_rank)

    keep_q = True
    if _env("M3_QK_TP_DEDUP", "1") == "1" and replica_size > 1:
        keep_q = tp_rank % replica_size == 0
    keep_k = tp_rank == _int_env("M3_QK_WRITE_K_FROM", 0)
    if not (keep_q or keep_k):
        return None

    return dict(
        out_dir=out_dir,
        layer_id=layer_id,
        pp_rank=pp_rank,
        tp_rank=tp_rank,
        replica_size=replica_size,
        head_rank=head_rank,
        keep_q=keep_q,
        keep_k=keep_k,
        cast=_env("M3_QK_CAST", "bf16"),
    )


def _write_one(cfg, rid, base_dir, meta, q_t, k_t, start_i, n_i, stage):
    _ensure_meta(base_dir, stage=stage, **meta)
    if cfg["keep_q"] and q_t is not None:
        q_name = f"q_head{cfg['head_rank']:02d}"
        q_off, q_nbytes = _append_bytes(
            os.path.join(base_dir, q_name + ".bin"), _raw_bytes(q_t, cfg["cast"])
        )
        _append_jsonl(
            os.path.join(base_dir, q_name + ".jsonl"),
            {
                "kind": "q",
                "stage": stage,
                "head": cfg["head_rank"],
                "head_start": meta.get("idx_head_start"),
                "seq_start": start_i,
                "seq_end": start_i + n_i,
                "n_tokens": n_i,
                "offset": q_off,
                "nbytes": q_nbytes,
                "dtype": cfg["cast"],
                "shape": list(q_t.shape),
            },
        )
    if cfg["keep_k"] and k_t is not None:
        k_off, k_nbytes = _append_bytes(
            os.path.join(base_dir, "k.bin"), _raw_bytes(k_t, cfg["cast"])
        )
        _append_jsonl(
            os.path.join(base_dir, "k.jsonl"),
            {
                "kind": "k",
                "stage": stage,
                "seq_start": start_i,
                "seq_end": start_i + n_i,
                "n_tokens": n_i,
                "offset": k_off,
                "nbytes": k_nbytes,
                "dtype": cfg["cast"],
                "shape": list(k_t.shape),
            },
        )


# --------------------------------------------------------------------------- stage: norm
def _dump_norm(module):
    """在 _index_qk_norm 之后调用：idx_q/idx_k 为 pre-RoPE、post-RMSNorm。"""
    # MiniMaxM3Attention 本身没有 layer_id，真实层号挂在 self.attn(RadixAttention) 上
    attn = getattr(module, "attn", None)
    layer_id = getattr(attn, "layer_id", None)
    if layer_id is None:
        layer_id = getattr(module, "layer_id", -1)
    cfg = _plan(module, "extend", layer_id=layer_id)
    if cfg is None:
        return
    fb = getattr(module, "_m3_dbg_fb", None)
    if fb is None or _is_decode_or_idle(fb):
        return

    idx_q = getattr(module, "_m3_dbg_norm_q", None)
    idx_k = getattr(module, "_m3_dbg_norm_k", None)
    module._m3_dbg_norm_q = None
    module._m3_dbg_norm_k = None
    if idx_q is None:
        return

    import torch  # noqa: F401

    n_heads = int(getattr(module, "num_idx_heads", 0) or 1)
    head_dim = int(getattr(module, "idx_head_dim", idx_q.shape[-1]))
    head_start = cfg["head_rank"] * n_heads

    # [T, H*D] -> [T, H, D]
    q3 = idx_q.detach().reshape(-1, n_heads, head_dim)
    k2 = idx_k.detach().reshape(-1, head_dim) if idx_k is not None else None

    for rid, start_i, n_i, row_off in _request_slices(fb, q3.shape[0], "extend"):
        base_dir = os.path.join(
            cfg["out_dir"],
            f"pp{cfg['pp_rank']:02d}_tp{cfg['tp_rank']:02d}",
            _safe(rid),
            f"layer_{cfg['layer_id']:03d}",
        )
        meta = dict(
            layer_id=cfg["layer_id"],
            mode="extend",
            pp_rank=cfg["pp_rank"],
            tp_rank=cfg["tp_rank"],
            idx_head_rank=cfg["head_rank"],
            idx_head_start=head_start,
            n_idx_heads_local=n_heads,
            idx_head_dim=head_dim,
            idx_replica_size=cfg["replica_size"],
            dtype=cfg["cast"],
            layout="q:[T,H,D] k:[T,D]",
            pid=os.getpid(),
        )
        q_t = q3[row_off : row_off + n_i]
        k_t = k2[row_off : row_off + n_i] if k2 is not None else None
        _write_one(cfg, rid, base_dir, meta, q_t, k_t, start_i, n_i, "pre_rope_post_norm")


# --------------------------------------------------------------------------- stage: post_rope
def _dump_post_rope(mode, layer, fb, idx_q, idx_k):
    if idx_q is None or idx_q.numel() == 0:
        return
    if _env("M3_QK_ONLY_PREFILL", "1") == "1" and mode == "decode":
        return

    cfg = _plan(layer, mode)
    if cfg is None:
        return

    ranks = cfg
    n_heads = int(idx_q.shape[1]) if idx_q.dim() == 3 else 0
    head_dim = int(idx_q.shape[-1])
    head_start = cfg["head_rank"] * max(n_heads, 1)

    for rid, start_i, n_i, row_off in _request_slices(fb, idx_q.shape[0], mode):
        base_dir = os.path.join(
            cfg["out_dir"],
            f"pp{ranks['pp_rank']:02d}_tp{ranks['tp_rank']:02d}",
            _safe(rid),
            f"layer_{cfg['layer_id']:03d}",
        )
        meta = dict(
            layer_id=cfg["layer_id"],
            mode=mode,
            pp_rank=cfg["pp_rank"],
            tp_rank=cfg["tp_rank"],
            idx_head_rank=cfg["head_rank"],
            idx_head_start=head_start,
            n_idx_heads_local=n_heads,
            idx_head_dim=head_dim,
            idx_replica_size=cfg["replica_size"],
            dtype=cfg["cast"],
            layout="q:[T,H,D] k:[T,1,D]",
            pid=os.getpid(),
        )
        q_t = idx_q[row_off : row_off + n_i]
        k_t = idx_k[row_off : row_off + n_i] if idx_k is not None else None
        _write_one(cfg, rid, base_dir, meta, q_t, k_t, start_i, n_i, "post_norm_post_rope")


# --------------------------------------------------------------------------- patch
def _contig(t):
    """fused_store_kv_index 要求 k/v 连续；非融合路径下 v 是 qkv 缓冲的切片。"""
    if t is None:
        return None
    try:
        return t if t.is_contiguous() else t.contiguous()
    except Exception:
        return t


def _wrap_backend(orig, mode):
    @functools.wraps(orig)
    def wrapper(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        if _stage() == "post_rope":
            try:
                _dump_post_rope(
                    mode,
                    layer,
                    forward_batch,
                    kwargs.get("idx_q"),
                    kwargs.get("idx_k"),
                )
            except Exception as exc:  # 采集失败绝不能影响推理
                print(f"[minimax_qk_dump] dump failed: {exc!r}", flush=True)
        # norm 阶段强制了非融合 qk_norm，main v 会变成 [T,1,128] 的跨步视图；
        # fused_store_kv_index 只接受连续张量，这里兜底拷贝（已连续时是 no-op）。
        k = _contig(k)
        v = _contig(v)
        kwargs["idx_q"] = _contig(kwargs.get("idx_q"))
        kwargs["idx_k"] = _contig(kwargs.get("idx_k"))
        if kwargs.get("idx_v") is not None:
            kwargs["idx_v"] = _contig(kwargs.get("idx_v"))
        return orig(self, q, k, v, layer, forward_batch, save_kv_cache, **kwargs)

    return wrapper


def _wrap_norm(orig):
    @functools.wraps(orig)
    def wrapper(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        try:
            if isinstance(out, (tuple, list)) and len(out) >= 2:
                self._m3_dbg_norm_q, self._m3_dbg_norm_k = out[0], out[1]
                _dump_norm(self)
        except Exception as exc:
            print(f"[minimax_qk_dump] norm dump failed: {exc!r}", flush=True)
        return out

    return wrapper


def _wrap_prepare(orig):
    @functools.wraps(orig)
    def wrapper(self, *args, **kwargs):
        # forward_prepare(positions, hidden_states, forward_batch)
        fb = kwargs.get("forward_batch")
        if fb is None and len(args) >= 3:
            fb = args[2]
        self._m3_dbg_fb = fb
        return orig(self, *args, **kwargs)

    return wrapper


def _patch(module):
    stage = _stage()

    if module.__name__ == _BACKEND_MODULE:
        cls = getattr(module, "MiniMaxSparseAttnBackend", None)
        if cls is None or getattr(cls, "_m3_qk_patched", False):
            return
        cls._m3_qk_patched = True
        cls.forward_extend = _wrap_backend(cls.forward_extend, "extend")
        cls.forward_decode = _wrap_backend(cls.forward_decode, "decode")
        print("[minimax_qk_dump] patched MiniMaxSparseAttnBackend", flush=True)
        return

    if module.__name__ == _MODEL_MODULE:
        cls = getattr(module, "MiniMaxM3Attention", None)
        if cls is None or getattr(cls, "_m3_qk_meta_patched", False):
            return
        cls._m3_qk_meta_patched = True
        orig_init = cls.__init__

        @functools.wraps(orig_init)
        def __init__(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            try:
                attn = getattr(self, "attn", None)
                if attn is not None and hasattr(self, "idx_replica_size"):
                    # backend 拿到的 layer 就是 RadixAttention，把 idx 头信息挂上去
                    attn._m3_idx_head_rank = self.idx_head_rank
                    attn._m3_idx_replica_size = self.idx_replica_size
                if stage == "norm" and getattr(self, "is_sparse_attention_layer", False):
                    # 强制走非融合的 Python norm 路径，才能拿到 pre-RoPE 中间量
                    self._use_fused_qknorm_rope = False
                    self._combined_qknorm_ok = False
            except Exception:
                pass

        cls.__init__ = __init__

        if stage == "norm":
            cls._index_qk_norm = _wrap_norm(cls._index_qk_norm)
            cls.forward_prepare = _wrap_prepare(cls.forward_prepare)
        print("[minimax_qk_dump] patched MiniMaxM3Attention", flush=True)


# --------------------------------------------------------------------------- import hook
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
            print(f"[minimax_qk_dump] patch failed: {exc!r}", flush=True)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in (_BACKEND_MODULE, _MODEL_MODULE):
            return None
        if fullname in _PATCHED_MODULES:
            return None
        spec = None
        for finder in sys.meta_path:
            if finder is self:
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                break
        if spec is None or spec.loader is None:
            return None
        _PATCHED_MODULES.add(fullname)
        spec.loader = _Loader(spec.loader)
        return spec


def install():
    """在每个 sglang 进程里调用一次（sitecustomize.py 会自动做）。"""
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True
    sys.meta_path.insert(0, _Finder())
    for name in (_BACKEND_MODULE, _MODEL_MODULE):
        module = sys.modules.get(name)
        if module is not None:
            try:
                _patch(module)
            except Exception as exc:
                print(f"[minimax_qk_dump] patch failed: {exc!r}", flush=True)
