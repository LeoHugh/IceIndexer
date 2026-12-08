"""把离线统计的 indexer pre-RoPE 均值注入 MiniMax-M3.1 的 indexer。

注入位置：`MiniMaxM3Attention._index_qk_norm()` 之后、`index_rotary_emb` 之前，
即与 dump 出来的 "pre_rope_post_norm" 同一语义。

规则：只覆盖每个 head 的前 `M3_QK_INJECT_DIMS` 维（默认 64），
其余维度仍按在线投影/归一化计算；RoPE 照常在注入之后应用。

常量来源：analyze_indexer_qk.py 产出的 final_mean.npz
  q_mean [L, H, D]、k_mean [L, D]

环境变量：
  M3_QK_MEAN         必填，final_mean.npz 路径；未设置则整个注入不生效
  M3_QK_INJECT_DIMS  默认 64
  M3_QK_INJECT_LOG   默认 1，打印注入配置

为什么必须在 __init__ 里关掉融合：
  M3.1 默认把 norm+RoPE 融进一个 CUDA kernel，Python 侧看不到中间结果，
  也没有注入点；关掉后走 `_index_qk_norm` + `index_rotary_emb` 分解路径。
"""

from __future__ import annotations

import functools
import importlib.abc
import os
import sys

_TARGET_MODULE = "sglang.srt.models.minimax_m3"
_TARGET_CLASS = "MiniMaxM3Attention"
_BACKEND_MODULE = "sglang.srt.layers.attention.minimax_sparse_backend"
_BACKEND_CLASS = "MiniMaxSparseAttnBackend"

_INSTALLED = False
_PATCHED = set()

_QM = None
_KM = None
_DIMS = None
_CACHE = {}


def _dims():
    global _DIMS
    if _DIMS is None:
        _DIMS = int(os.environ.get("M3_QK_INJECT_DIMS", "64"))
    return _DIMS


def _mean():
    global _QM, _KM
    if _QM is None:
        import numpy as np
        import torch

        path = os.environ["M3_QK_MEAN"]
        z = np.load(path)
        _QM = torch.from_numpy(z["q_mean"]).float()
        _KM = torch.from_numpy(z["k_mean"]).float()
        if os.environ.get("M3_QK_INJECT_LOG", "1") == "1":
            print(
                f"[m3_qk_inject] loaded {path}: q={tuple(_QM.shape)} k={tuple(_KM.shape)} "
                f"dims={_dims()}",
                flush=True,
            )
    return _QM, _KM


def _constants(layer_id, head_start, n_heads, device, dtype):
    key = (layer_id, head_start, n_heads, str(device), str(dtype))
    if key in _CACHE:
        return _CACHE[key]
    qm, km = _mean()
    if layer_id < 0 or layer_id >= qm.shape[0]:
        _CACHE[key] = None
        return None
    n = _dims()
    h_end = min(head_start + n_heads, qm.shape[1])
    cq = qm[layer_id, head_start:h_end, :n].to(device=device, dtype=dtype)
    ck = km[layer_id, :n].to(device=device, dtype=dtype)
    _CACHE[key] = (cq, ck)
    return _CACHE[key]


def _inject(module, idx_q, idx_k):
    layer_id = getattr(getattr(module, "attn", None), "layer_id", None)
    if layer_id is None:
        return idx_q, idx_k
    layer_id = int(layer_id)
    if layer_id < 0:
        return idx_q, idx_k

    n = _dims()
    if idx_q.shape[-1] < n or idx_k.shape[-1] < n:
        return idx_q, idx_k

    head_start = int(getattr(module, "idx_head_rank", 0) or 0)
    n_heads = idx_q.shape[-2] if idx_q.dim() == 3 else 1
    consts = _constants(layer_id, head_start, n_heads, idx_q.device, idx_q.dtype)
    if consts is None:
        return idx_q, idx_k
    cq, ck = consts

    # 只覆盖前 n 维，后 n..D 保持在线计算结果；clone 避免改动上游 buffer
    q = idx_q.clone()
    k = idx_k.clone()
    if q.dim() == 3:
        q[..., :n] = cq[:, :n].unsqueeze(0)
    else:
        q[..., :n] = cq[0, :n]
    k[..., :n] = ck[:n]
    return q, k


def _wrap_norm(orig):
    @functools.wraps(orig)
    def wrapper(self, idx_q, idx_k):
        q, k = orig(self, idx_q, idx_k)
        return _inject(self, q, k)

    return wrapper


def _contig(t):
    """融合 kernel 的 store_kv_index 只接受连续张量。"""
    import torch

    if t is None or not torch.is_tensor(t):
        return t
    return t if t.is_contiguous() else t.contiguous()


def _wrap_backend(orig):
    @functools.wraps(orig)
    def wrapper(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        # 关掉融合 qk_norm 后，main v 会变成 packed QKV 的跨步视图
        # （stride#0=1536），fused_store_kv_index 要求行连续，这里兜底拷贝。
        kwargs["idx_q"] = _contig(kwargs.get("idx_q"))
        kwargs["idx_k"] = _contig(kwargs.get("idx_k"))
        if kwargs.get("idx_v") is not None:
            kwargs["idx_v"] = _contig(kwargs.get("idx_v"))
        return orig(
            self, q, _contig(k), _contig(v), layer, forward_batch,
            save_kv_cache, **kwargs,
        )

    return wrapper


def _patch_backend(module):
    cls = getattr(module, _BACKEND_CLASS, None)
    if cls is None or getattr(cls, "_m3_qk_inject_backend_patched", False):
        return
    cls._m3_qk_inject_backend_patched = True
    cls.forward_extend = _wrap_backend(cls.forward_extend)
    cls.forward_decode = _wrap_backend(cls.forward_decode)
    print(
        f"[m3_qk_inject] patched {module.__name__}.{_BACKEND_CLASS} (contiguous)",
        flush=True,
    )


def _patch(module):
    if module.__name__ == _BACKEND_MODULE:
        _patch_backend(module)
        return
    cls = getattr(module, _TARGET_CLASS, None)
    if cls is None or getattr(cls, "_m3_qk_inject_patched", False):
        return
    cls._m3_qk_inject_patched = True

    orig_init = cls.__init__

    @functools.wraps(orig_init)
    def __init__(self, *args, __orig=orig_init, **kwargs):
        __orig(self, *args, **kwargs)
        try:
            # 关掉融合 kernel，让 _index_qk_norm 成为可注入的 Python 中间点
            self._use_fused_qknorm_rope = False
            self._combined_qknorm_ok = False
        except Exception:
            pass

    cls.__init__ = __init__
    if hasattr(cls, "_index_qk_norm"):
        cls._index_qk_norm = _wrap_norm(cls._index_qk_norm)
    print(
        f"[m3_qk_inject] patched {module.__name__}.{_TARGET_CLASS} "
        f"dims={_dims()}",
        flush=True,
    )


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
        if fullname not in (_TARGET_MODULE, _BACKEND_MODULE) or fullname in _PATCHED:
            return None
        spec = None
        for finder in sys.meta_path:
            if finder is self:
                continue
            find_spec = getattr(finder, "find_spec", None)
            if find_spec is None:
                continue
            spec = find_spec(fullname, path, target)
            if spec is not None:
                break
        if spec is None or spec.loader is None:
            return None
        _PATCHED.add(fullname)
        spec.loader = _Loader(spec.loader)
        return spec


def install():
    global _INSTALLED
    if _INSTALLED or not os.environ.get("M3_QK_MEAN"):
        return
    _INSTALLED = True
    sys.meta_path.insert(0, _Finder())
    for name in (_TARGET_MODULE, _BACKEND_MODULE):
        module = sys.modules.get(name)
        if module is not None:
            _patch(module)
