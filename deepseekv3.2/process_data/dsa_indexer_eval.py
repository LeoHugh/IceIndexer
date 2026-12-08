"""在线评测（chunked prefill 版）：query 位置在 [POS_LO, POS_HI] 区间内，三种 top-k 选择的
token 召回率与 attention 总分。

三种选择（k 默认 2048）：
  full —— 主干 dense 注意力概率 p 的 top-k（p = 128 个头的 softmax 平均，与训练目标一致）
  dsa  —— 原版 indexer 打分的 top-k（不替换 RoPE 频带、不加载训练权重）
  ours —— 训练后的 indexer（ckpt/stepXXXXXX/layerXXX.pt）；若只给 --center-file，
           则为「原版权重 + 离线中心」的不训练基线

每个 (layer, query 位置 t) 记录：
  recall_dsa / recall_ours : |B ∩ A_full| / k              token 召回率（与 full top-k 的重合比例）
  score_full               : Σ_{s∈A_full} p_{t,s}           full top-k 覆盖的 attention 总分（上限）
  score_dsa / score_ours   : Σ_{s∈B} p_{t,s}                该 indexer 的 top-k 覆盖的 attention 总分

为什么可以开 chunked prefill（评测不需要梯度）：
  - full：DSA 的 MHA one-shot 路径在有 prefix 时，会把「前缀 + 当前块」的全部 latent 从 KV cache 取出、
    解压后一起送进 attn_mha（见 forward_normal_prepare 的 mha_one_shot 分支）。hook 拿到的 k 覆盖整条前缀，
    q 只是当前块，直接可以算出当前块 query 的完整注意力概率。
  - dsa / ours：每个块用本块的 x 算出两套 indexer 的 k，追加到逐层缓存里；本块的采样 query
    与缓存中的全部 key 打分、取 top-k。
  这样 MoE 等激活只按块大小（默认 4096）分配，mem-fraction-static 可以开大，KV 池足以放下 10 万级 token。

前置条件：每个 batch 只有一条请求、关闭 radix cache、关闭 CUDA graph；
SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD >= 最长序列（否则走稀疏 MLA 路径，会被 attn_mqa 保护直接报错）。
"""

from __future__ import annotations

import functools
import importlib.abc
import json
import os
import sys

_TARGET_MODULE = "sglang.srt.models.deepseek_v2"
_TARGET_CLASS = "DeepseekV2AttentionMLA"

_INSTALLED = False
_PATCHED_MODULES = set()
_SHADOWS = {}  # layer_id -> {"dsa": ShadowIndexer, "ours": ShadowIndexer}（常驻 CPU）
_KCACHE = {}  # layer_id -> {"len": int, "dsa": Tensor[cap, D], "ours": Tensor[cap, D]}
_CHECKED = {}  # layer_id -> 已做自检的块数
_WARNED = set()
_OUT_FH = {}
_PICK_FH = {}
_VARIANTS = ("dsa", "ours")  # 可用 INDEXER_EVAL_VARIANTS 收窄（如只跑 dsa）


def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except Exception:
        return default


def _log(msg):
    print(f"[dsa_indexer_eval] {msg}", flush=True)


def _warn_once(key, msg):
    if key not in _WARNED:
        _WARNED.add(key)
        _log("WARNING: " + msg)


def _write(rec):
    fh = _OUT_FH.get("fh")
    if fh is None:
        d = os.environ["INDEXER_EVAL_OUT_DIR"]
        os.makedirs(d, exist_ok=True)
        fh = open(os.path.join(d, f"eval_rank{os.getpid()}.jsonl"), "a", buffering=1)
        _OUT_FH["fh"] = fh
    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _write_picks(rec):
    """落盘某个 (layer, query 位置) 的 top-k 绝对位置（仅 tp_rank 0）。"""
    fh = _PICK_FH.get("fh")
    if fh is None:
        d = os.environ["INDEXER_EVAL_OUT_DIR"]
        os.makedirs(d, exist_ok=True)
        fh = open(os.path.join(d, f"picks_rank{os.getpid()}.jsonl"), "a", buffering=1)
        _PICK_FH["fh"] = fh
    fh.write(json.dumps(rec) + "\n")


# =============================================================================
# 影子 indexer：原版 / 训练后，常驻 CPU
# =============================================================================
def _get_shadows(indexer, layer_id, ckpt_dir):
    import torch

    from dsa_indexer_train_core import ShadowIndexer

    key = int(layer_id)
    if key in _SHADOWS:
        return _SHADOWS[key]
    cpu = torch.device("cpu")

    # dsa：原版 indexer —— 关掉频带替换（ShadowIndexer 默认会按 INDEXER_TRAIN_BANDS 替换）
    sh_dsa = ShadowIndexer(indexer, layer_id, cpu)
    sh_dsa.dims = torch.empty(0, dtype=torch.long)
    sh_dsa.centers_ready = True
    shadows = {"dsa": sh_dsa}

    # ours：训练产物（权重 + c_q / c_k + 替换维度都来自 checkpoint）；
    #       没有 ckpt 时退化为「原版权重 + 离线 center」，即不做训练的基线。
    if "ours" in _VARIANTS:
        sh_ours = ShadowIndexer(indexer, layer_id, cpu)
        path = os.path.join(ckpt_dir, f"layer{layer_id:03d}.pt") if ckpt_dir else None
        if path:
            if not os.path.exists(path):
                raise RuntimeError(f"layer {layer_id}: 找不到 {path}")
            ck = torch.load(path, map_location="cpu", weights_only=False)
            missing, unexpected = sh_ours.load_state_dict(ck["shadow"], strict=False)
            sh_ours.centers_ready = True
            _log(
                f"layer {layer_id}: loaded {path} (step {ck.get('step')}, replaced_dims={sh_ours.dims.numel()}, "
                f"missing={list(missing)}, unexpected={list(unexpected)})"
            )
        else:
            if not sh_ours.centers_ready:
                raise RuntimeError(
                    f"layer {layer_id}: 未提供 --ckpt，且离线 center 文件没有该层数据（检查 --center-file / --bands）"
                )
            _log(
                f"layer {layer_id}: offline centers (no training), replaced_dims={sh_ours.dims.numel()}, "
                f"file={os.environ.get('INDEXER_TRAIN_CENTER_FILE')}"
            )
        shadows["ours"] = sh_ours

    _SHADOWS[key] = shadows
    return shadows


def _kcache_for(layer_id, prefix, need, D, cfg):
    """取该层的 indexer key 缓存。prefix==0 表示新请求，重置；否则长度必须与 prefix 吻合。"""
    import torch

    st = _KCACHE.get(layer_id)
    if prefix == 0:
        cap = max(need, cfg["max_len"])
        if st is None or st["dsa"].shape[0] < cap:
            dev = torch.device(cfg["kcache_device"])
            st = {name: torch.empty(cap, D, dtype=torch.float32, device=dev) for name in _VARIANTS}
            _KCACHE[layer_id] = st
        st["len"] = 0
        return st
    if st is None or st["len"] != prefix:
        return None
    if st["dsa"].shape[0] < need:  # 序列比 max_len 长：扩容
        for name in _VARIANTS:
            new = st[name].new_empty(need, D)
            new[: st["len"]] = st[name][: st["len"]]
            st[name] = new
    return st


def _rows_in_chunk(prefix, Tq, cfg):
    """本块内落在 [lo, hi] 且与 lo 对齐 stride 的绝对位置。"""
    lo = max(cfg["pos_lo"], cfg["topk"] - 1)
    hi = min(cfg["pos_hi"], prefix + Tq - 1)
    start = max(lo, prefix)
    if start > hi:
        return []
    stride = cfg["row_stride"]
    start = lo + -(-(start - lo) // stride) * stride  # 向上对齐
    return list(range(start, hi + 1, stride))


# =============================================================================
# 一个 prefill 块的评测
# =============================================================================
def _run_chunk(mla, attn, layer_id, q, k, v, out_ref, stash, prefix, cfg):
    import torch

    from dsa_indexer_train_core import all_reduce_, attn_tp, plain_hidden

    dev = q.device
    Tq = int(q.shape[0])
    Hl = int(attn.tp_q_head_num)
    Dqk = int(attn.head_dim)
    Dv = int(attn.v_head_dim)
    scale = float(attn.scaling)
    f32 = torch.float32
    pdt = cfg["pdt"]
    hc, rc, idc = cfg["head_chunk"], cfg["row_chunk"], cfg["idx_head_chunk"]
    group, tp, tp_rank = attn_tp()
    H_total = Hl * tp
    k_sel = cfg["topk"]

    x, q_lora, _ = stash
    x = plain_hidden(x)
    if x.shape[0] != Tq or q_lora.shape[0] != Tq:
        _warn_once(("len", layer_id), f"layer {layer_id}: indexer 输入长度与 q 不一致，跳过")
        return
    qh = q.reshape(Tq, Hl, Dqk)
    kh = k.reshape(prefix + Tq, Hl, Dqk)  # 绝对位置 0 .. prefix+Tq-1
    vh = v.reshape(prefix + Tq, Hl, Dv)

    shadows = _get_shadows(mla.indexer, layer_id, cfg["ckpt"])
    D = shadows["dsa"].D
    st = _kcache_for(layer_id, prefix, prefix + Tq, D, cfg)
    if st is None:
        _warn_once(
            ("kcache", layer_id),
            f"layer {layer_id}: indexer key 缓存长度与 prefix={prefix} 不符（漏掉了前面的块？），跳过该请求",
        )
        return

    rows_abs = _rows_in_chunk(prefix, Tq, cfg)
    R = len(rows_abs)
    if R:
        rows_abs_t = torch.tensor(rows_abs, dtype=torch.long, device=dev)
        rows_loc_t = rows_abs_t - prefix

    # ---- 1) 两套 indexer：追加本块的 key；为本块采样行算 q / w
    pos_chunk = torch.arange(prefix, prefix + Tq, device=dev)
    Q_rows, W_rows = {}, {}
    for name in _VARIANTS:
        sh = shadows[name]
        sh.to(dev)
        xp = x.to(pdt)
        k_pre = sh.k_normalize(torch.nn.functional.linear(xp, sh.wk.to(pdt)).float())
        K_new = sh.forward_k(k_pre, pos_chunk)
        st[name][prefix : prefix + Tq] = K_new.to(st[name].device)
        if R:
            w_all = torch.nn.functional.linear(xp, sh.weights_proj.to(pdt)).float()
            W_rows[name] = sh.scale_w(w_all.index_select(0, rows_loc_t))  # [R, Hi]
            Q_rows[name] = sh.forward_q(
                sh.project_q(q_lora.index_select(0, rows_loc_t), pdt), rows_abs_t
            )  # [R, Hi, D]
        del xp, k_pre, K_new
        sh.to("cpu")
    st["len"] = prefix + Tq

    # 自检只在有 prefix 的块上做：能同时验证 k 是否按绝对位置拼好了整段前缀
    if prefix > 0 and _CHECKED.get(layer_id, 0) < cfg["check_chunks"]:
        _self_check(qh, kh, vh, out_ref, prefix, Tq, Hl, Dv, scale, rows_abs, layer_id, hc)
        _CHECKED[layer_id] = _CHECKED.get(layer_id, 0) + 1
    if not R:
        return

    b_max = rows_abs[-1] + 1
    ar = torch.arange(b_max, device=dev)

    # ---- 2) indexer top-k（各变体）
    picks = {}
    for name in _VARIANTS:
        sh = shadows[name]
        K = st[name][:b_max].to(dev)
        out = torch.empty(R, k_sel, dtype=torch.long, device=dev)
        for c0 in range(0, R, rc):
            c1 = min(c0 + rc, R)
            rows = rows_abs_t[c0:c1]
            b = rows_abs[c1 - 1] + 1
            Q, W = Q_rows[name][c0:c1], W_rows[name][c0:c1]
            I = torch.zeros(c1 - c0, b, dtype=f32, device=dev)
            for j0 in range(0, sh.H, idc):
                j1 = min(j0 + idc, sh.H)
                A = torch.einsum("rjd,sd->rjs", Q[:, j0:j1], K[:b]).clamp_min_(0)
                I.add_(torch.einsum("rjs,rj->rs", A, W[:, j0:j1]))
                del A
            I.masked_fill_(~(ar[:b].unsqueeze(0) <= rows.unsqueeze(1)), float("-inf"))
            out[c0:c1] = I.topk(k_sel, dim=-1).indices
            del I
        picks[name] = out
        del K
    del Q_rows, W_rows

    # 只关心「选了哪些位置」时：落盘 top-k 绝对位置，直接跳过昂贵的主干概率重算
    if cfg["dump_picks"] and tp_rank == 0:
        for name in _VARIANTS:
            idxs = picks[name].tolist()
            for r, t in enumerate(rows_abs):
                _write_picks(
                    {
                        "layer": layer_id,
                        "pos": t,
                        "ctx": prefix + Tq,
                        "k": k_sel,
                        "variant": name,
                        "idx": idxs[r],
                    }
                )
        del idxs
    if cfg["skip_full"]:
        return

    # ---- 3) 主干 dense 概率 → full top-k、召回率与总分
    cols = {f"score_{name}": [] for name in _VARIANTS}
    cols["score_full"] = []
    for name in _VARIANTS:
        cols[f"recall_{name}"] = []
    for c0 in range(0, R, rc):
        c1 = min(c0 + rc, R)
        rows = rows_abs_t[c0:c1]
        b = rows_abs[c1 - 1] + 1
        m = ar[:b].unsqueeze(0) <= rows.unsqueeze(1)  # [Rc, b]
        Qs = qh.index_select(0, rows_loc_t[c0:c1]).float()  # [Rc, Hl, Dqk]
        P = torch.zeros(c1 - c0, b, dtype=f32, device=dev)
        for h0 in range(0, Hl, hc):
            h1 = min(h0 + hc, Hl)
            Kc = kh[:b, h0:h1].float()  # [b, hc, Dqk]
            lg = torch.einsum("rhd,shd->hrs", Qs[:, h0:h1], Kc).mul_(scale)
            lg.masked_fill_(~m.unsqueeze(0), float("-inf"))
            P.add_(torch.softmax(lg, dim=-1).sum(0))
            del Kc, lg
        del Qs
        P.div_(H_total)
        all_reduce_(P, group, tp)  # 全部 128 个头的平均概率

        idx_full = P.topk(k_sel, dim=-1).indices
        in_full = torch.zeros_like(P, dtype=torch.bool).scatter_(1, idx_full, True)
        cols["score_full"].append(P.gather(1, idx_full).sum(-1))
        for name in _VARIANTS:
            idx = picks[name][c0:c1]
            cols[f"score_{name}"].append(P.gather(1, idx).sum(-1))
            cols[f"recall_{name}"].append(in_full.gather(1, idx).float().mean(-1))
        del P, idx_full, in_full, m

    if tp_rank != 0:
        return
    cols = {key: torch.cat(val).tolist() for key, val in cols.items()}
    for r, t in enumerate(rows_abs):
        rec = {"layer": layer_id, "pos": t, "ctx": prefix + Tq, "k": k_sel}
        rec.update({key: vals[r] for key, vals in cols.items()})
        _write(rec)


def _self_check(qh, kh, vh, out_ref, prefix, Tq, Hl, Dv, scale, rows_abs, layer_id, hc):
    """用重算的概率乘 v，与 FA3 的实际输出对比：验证 q / k / v / scaling 与绝对位置对齐都正确。"""
    import torch

    if out_ref is None:
        return
    dev = qh.device
    loc = [t - prefix for t in rows_abs[:4]] or list(range(max(0, Tq - 4), Tq))
    loc_t = torch.tensor(loc, dtype=torch.long, device=dev)
    rows = loc_t + prefix
    b = int(rows.max().item()) + 1
    m = torch.arange(b, device=dev).unsqueeze(0) <= rows.unsqueeze(1)
    O_ref = out_ref.reshape(Tq, Hl, Dv).index_select(0, loc_t).float()  # [r, Hl, Dv]
    Qs = qh.index_select(0, loc_t).float()
    diff, ref, rowsum = 0.0, 0.0, 0.0
    for h0 in range(0, Hl, hc):
        h1 = min(h0 + hc, Hl)
        lg = torch.einsum("rhd,shd->hrs", Qs[:, h0:h1], kh[:b, h0:h1].float()).mul_(scale)
        lg.masked_fill_(~m.unsqueeze(0), float("-inf"))
        p = torch.softmax(lg, dim=-1)
        o = torch.einsum("hrs,shd->rhd", p, vh[:b, h0:h1].float())
        diff = max(diff, (o - O_ref[:, h0:h1]).abs().max().item())
        ref = max(ref, O_ref[:, h0:h1].abs().max().item())
        rowsum = max(rowsum, (p.sum(-1) - 1).abs().max().item())
    _log(
        f"layer {layer_id}: 自检 prefix={prefix} Tq={Tq} 重算 p·v 与 FA3 输出 "
        f"max_abs_diff={diff:.3e} (ref_max={ref:.3e})，|Σp-1| max={rowsum:.2e}"
    )


# =============================================================================
# hook 入口
# =============================================================================
def _fb_from(args, kwargs):
    return args[3] if len(args) > 3 else kwargs.get("forward_batch")


def _prefix_len(fb, positions, Tq):
    pl = getattr(fb, "extend_prefix_lens_cpu", None)
    if pl is not None and len(pl) == 1:
        return int(pl[0])
    if positions is not None and positions.numel() == Tq:
        return int(positions.reshape(-1)[0].item())
    return None


def _hook_attention(mla, attn, layer_id, args, kwargs, output, cfg):
    import torch

    from dsa_indexer_train_core import _STASH, is_plain_extend

    stash = _STASH.pop(layer_id, None)
    if stash is None:
        return None
    fb = _fb_from(args, kwargs)
    if fb is None or not is_plain_extend(fb):
        return None
    bs = getattr(fb, "batch_size", None)
    if bs is not None and int(bs) != 1:
        _warn_once("bs", f"batch_size={bs}，跳过（请设置 --max-running-requests 1）")
        return None

    q, k = args[0], args[1]
    v = args[2] if len(args) > 2 else kwargs.get("v")
    Tq = int(q.shape[0])
    positions = stash[2] if stash[2] is not None else getattr(fb, "positions", None)
    prefix = _prefix_len(fb, positions, Tq)
    if prefix is None:
        _warn_once(("prefix", layer_id), f"layer {layer_id}: 无法确定 prefix 长度，跳过")
        return None
    if int(k.shape[0]) != prefix + Tq:
        _warn_once(
            ("klen", layer_id),
            f"layer {layer_id}: attn_mha 的 k 长度 {k.shape[0]} != prefix {prefix} + 块长 {Tq}"
            "（没有走 MHA one-shot 的整段前缀路径），跳过",
        )
        _KCACHE.pop(layer_id, None)
        return None
    if positions is not None:
        pos = positions.reshape(-1)
        if int(pos[0].item()) != prefix or int(pos[-1].item()) != prefix + Tq - 1:
            _warn_once(("pos", layer_id), f"layer {layer_id}: positions 与 prefix 不连续，跳过")
            _KCACHE.pop(layer_id, None)
            return None
    if q.dtype not in (torch.bfloat16, torch.float16, torch.float32) or k.dtype not in (
        torch.bfloat16, torch.float16, torch.float32
    ):
        raise RuntimeError(f"attn_mha 的 q/k 是 {q.dtype}/{k.dtype}，无法还原主干概率")

    out_ref = output[0] if isinstance(output, (tuple, list)) else output
    # 退出 inference mode：影子参数要是普通张量（与训练一致）
    with torch.inference_mode(False), torch.no_grad():
        _run_chunk(mla, attn, layer_id, q, k, v, out_ref, stash, prefix, cfg)
    return None


def _mqa_guard(layer_id, args, kwargs):
    """评测层的 prefill 不应走稀疏 MLA 路径（attn_mqa）。"""
    from dsa_indexer_train_core import _STASH, is_plain_extend

    fb = _fb_from(args, kwargs)
    if fb is None or not is_plain_extend(fb) or layer_id not in _STASH:
        return None
    _STASH.pop(layer_id, None)
    raise RuntimeError(
        f"layer {layer_id}: prefill 走了稀疏 MLA 路径（attn_mqa）而不是 MHA one-shot。"
        "请确认 SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD >= 序列长度，"
        "且序列长度 <= SGLANG_MAX_KV_CHUNK_CAPACITY（默认 128K）。"
    )


def install_on_mla(mla):
    import torch

    if getattr(mla, "_dsa_eval_installed", False):
        return
    mla._dsa_eval_installed = True

    cfg = {
        "dump_picks": os.environ.get("INDEXER_EVAL_DUMP_PICKS", "0") == "1",
        "skip_full": os.environ.get("INDEXER_EVAL_SKIP_FULL", "0") == "1",
        "topk": _env_int("INDEXER_EVAL_TOPK", 2048),
        "pos_lo": _env_int("INDEXER_EVAL_POS_LO", 16384),
        "pos_hi": _env_int("INDEXER_EVAL_POS_HI", 51200),
        "row_stride": _env_int("INDEXER_EVAL_ROW_STRIDE", 512),
        "row_chunk": _env_int("INDEXER_EVAL_ROW_CHUNK", 16),
        "head_chunk": _env_int("INDEXER_EVAL_HEAD_CHUNK", 4),
        "idx_head_chunk": _env_int("INDEXER_EVAL_IDX_HEAD_CHUNK", 8),
        "max_len": _env_int("INDEXER_EVAL_MAX_LEN", 51264),
        "check_chunks": _env_int("INDEXER_EVAL_CHECK_CHUNKS", 2),
        "kcache_device": os.environ.get("INDEXER_EVAL_KCACHE_DEVICE", "cuda"),
        "ckpt": os.environ.get("INDEXER_EVAL_CKPT") or None,
        "pdt": torch.float32,
    }

    layer_id = int(getattr(mla, "layer_id", -1))
    layers = os.environ.get("INDEXER_EVAL_LAYERS", "all").strip().lower()
    if layers not in ("", "all") and layer_id not in {int(s) for s in layers.split(",") if s.strip()}:
        return

    indexer = getattr(mla, "indexer", None)
    attn = getattr(mla, "attn_mha", None)
    if indexer is None or attn is None:
        return

    from dsa_indexer_train_core import on_indexer_pre

    indexer.register_forward_pre_hook(
        lambda m, a, k: on_indexer_pre(layer_id, a, k), with_kwargs=True
    )
    attn.register_forward_hook(
        lambda m, a, k, o: _hook_attention(mla, m, layer_id, a, k, o, cfg), with_kwargs=True
    )
    attn_mqa = getattr(mla, "attn_mqa", None)
    if attn_mqa is not None:
        attn_mqa.register_forward_pre_hook(
            lambda m, a, k: _mqa_guard(layer_id, a, k), with_kwargs=True
        )
    _log(f"hooked layer {layer_id}")


# =============================================================================
# import hook
# =============================================================================
def _patch(module):
    cls = getattr(module, _TARGET_CLASS, None)
    if cls is None or getattr(cls, "_dsa_eval_patched", False):
        return
    cls._dsa_eval_patched = True
    orig_init = cls.__init__

    @functools.wraps(orig_init)
    def __init__(self, *args, __orig=orig_init, **kwargs):
        __orig(self, *args, **kwargs)
        from dsa_indexer_eval import install_on_mla

        install_on_mla(self)

    cls.__init__ = __init__
    _log(f"patched {module.__name__}.{_TARGET_CLASS}")


class _Loader(importlib.abc.Loader):
    def __init__(self, inner):
        self._inner = inner

    def create_module(self, spec):
        return self._inner.create_module(spec)

    def exec_module(self, module):
        self._inner.exec_module(module)
        _patch(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != _TARGET_MODULE or fullname in _PATCHED_MODULES:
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
        _PATCHED_MODULES.add(fullname)
        spec.loader = _Loader(spec.loader)
        return spec


def install():
    global _INSTALLED, _VARIANTS
    if _INSTALLED or not os.environ.get("INDEXER_EVAL_OUT_DIR"):
        return
    _INSTALLED = True
    want = os.environ.get("INDEXER_EVAL_VARIANTS", "").strip()
    if want:
        vs = tuple(v.strip() for v in want.split(",") if v.strip())
        bad = [v for v in vs if v not in ("dsa", "ours")]
        if bad:
            raise ValueError(f"INDEXER_EVAL_VARIANTS 含未知变体: {bad}（仅支持 dsa / ours）")
        _VARIANTS = vs
    sys.meta_path.insert(0, _Finder())
    module = sys.modules.get(_TARGET_MODULE)
    if module is not None:
        _patch(module)