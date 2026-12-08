"""把 warm-up 训练好的 DSA indexer 注入推理路径。

训练产物（train_indexer.py 的输出）是每个可训层一个文件：
    <INDEXER_LOAD_DIR>/layer{layer_id:03d}.pt
含 shadow 权重 + 优化器状态 + meta：
    shadow: wq_b.weight [H*D, q_lora_rank]
            wk.weight [D, hidden]、weights_proj.weight [H, hidden]
            k_norm_weight [D]（LayerNorm 时还有 k_norm_bias）
            c_q [H, nd]、c_k [nd]
    meta:   dims（被替换成常数的 RoPE 维度）、bands、norm_eps、is_rms、is_neox_style

这里做三件事（每个 MLA 层首次前向时执行一次，避开 load_weights 覆盖）：
  1. 用训练后的 wq_b / wk / weights_proj / k_norm 覆盖推理模块的权重；
  2. 把 c_q / c_k 注册为 buffer，并在 RoPE 之前把对应维度替换成常数
     （与训练时 ShadowIndexer._override 一致：k_norm 之后、rope 之前）；
  3. 把融合 kernel 版的 K 写入换成等价的非融合实现——融合 kernel 把 norm+rope
     做在一起，中间没有注入点，不替换的话 c_k 会被静默忽略。

前置条件（不满足直接报错，避免静默用错权重）：
  - INDEXER_LOAD_DIR 指向 ckpt/stepXXXXXX；
  - SGLANG_DISABLE_DSA_INDEXER_FUSION=1，让 q/k 走 rotary_emb 而不是融合 kernel；
  - PYTHONPATH 含本目录（sitecustomize 自动 install）。
"""

from __future__ import annotations

import functools
import importlib.abc
import os
import sys

_TARGET_MODULE = "sglang.srt.models.deepseek_v2"
_TARGET_CLASS = "DeepseekV2AttentionMLA"

_INSTALLED = False
_PATCHED_MODULES = set()


def _linear_cls():
    import torch
    from torch import nn

    class _Bf16Linear(nn.Module):
        """替换 FP8 量化的 ReplicatedLinear：持有训练得到的 bf16 权重，
        forward 返回 (output, None)，与 ReplicatedLinear 的调用约定一致。"""

        def __init__(self, weight):
            super().__init__()
            self.weight = nn.Parameter(weight.detach().clone(), requires_grad=False)

        def forward(self, x):
            if isinstance(x, tuple):
                x = x[2] if len(x) >= 3 else x[0]
            return nn.functional.linear(x.to(self.weight.dtype), self.weight), None

    return _Bf16Linear


def _rope_cls():
    from torch import nn

    class _CenterRope(nn.Module):
        """包一层 rotary_emb：调用前把 rope 维度的值换成训练得到的常数。"""

        def __init__(self, inner, dims, c_q, c_k):
            super().__init__()
            self.inner = inner
            self.dims = dims
            self.c_q = c_q
            self.c_k = c_k

        def __getattr__(self, name):
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self.inner, name)

        def _assign(self, x, c):
            out = x.clone()
            out[..., self.dims] = c.to(device=x.device, dtype=x.dtype)
            return out

        def override_q(self, q):
            # K-only 路径（_get_k_bf16）传进来的 q 是空壳，不能被 c_q 覆盖。
            if q.dim() < 3:
                return q
            return self._assign(q, self.c_q)

        def override_k(self, k):
            return self._assign(k, self.c_k)

        def forward(self, positions, q, k):
            return self.inner(positions, self.override_q(q), self.override_k(k))

    return _CenterRope


def _load_layer(path):
    import torch

    if not os.path.exists(path):
        return None
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["shadow"]
    return {
        "step": int(ck.get("step", -1)),
        "wq_b": sd["wq_b"].float(),
        "wk": sd["wk"].float(),
        "weights_proj": sd["weights_proj"].float(),
        "k_norm_weight": sd["k_norm_weight"].float(),
        "k_norm_bias": sd["k_norm_bias"].float() if "k_norm_bias" in sd else None,
        "c_q": sd["c_q"].float(),
        "c_k": sd["c_k"].float(),
        "dims": (ck.get("meta") or {}).get("dims") or [],
    }


def _cast(w, like, dtype=None):
    return w.to(device=like.device, dtype=dtype or like.dtype)


def _apply_layer(indexer, ck):
    """把训练权重写进推理 indexer，并装上 center 注入。返回训练 step。"""
    import torch

    Linear = _linear_cls()
    dev = next(indexer.parameters()).device

    # wq_b / wk 原模块是 FP8 block 量化，塞 bf16 权重会和 quant method 冲突，直接换层。
    indexer.wq_b = Linear(_cast(ck["wq_b"], indexer.wq_b.weight, torch.bfloat16))
    if hasattr(indexer, "wk"):
        indexer.wk = Linear(_cast(ck["wk"], indexer.wk.weight, torch.bfloat16))

    # weights_proj 本身是 bf16、k_norm 是 fp32/bf16，原地覆盖即可。
    with torch.no_grad():
        indexer.weights_proj.weight.copy_(_cast(ck["weights_proj"], indexer.weights_proj.weight))
        indexer.k_norm.weight.copy_(_cast(ck["k_norm_weight"], indexer.k_norm.weight))
        bias = getattr(indexer.k_norm, "bias", None)
        if ck["k_norm_bias"] is not None and bias is not None:
            bias.copy_(_cast(ck["k_norm_bias"], bias))

    dims = torch.tensor(ck["dims"], dtype=torch.long, device=dev)
    c_q = ck["c_q"].to(dev)
    c_k = ck["c_k"].to(dev)
    indexer.register_buffer("center_dims", dims, persistent=False)
    indexer.register_buffer("q_center", c_q, persistent=False)
    indexer.register_buffer("k_center", c_k, persistent=False)

    CenterRope = _rope_cls()
    indexer.rotary_emb = CenterRope(indexer.rotary_emb, dims, c_q, c_k)

    _patch_fused_k_store(indexer)
    return ck["step"], dims.numel()


def _patch_fused_k_store(indexer):
    """用纯 torch 版本替换 Indexer._fused_k_prepare_and_store 的实例绑定。"""
    import types

    import torch

    from sglang.srt.layers.attention.dsa import dsa_indexer as M

    def _impl(self, key_raw, positions, forward_batch, layer_id, act_quant,
              out_cache_loc=None):
        key = self.k_norm(key_raw)
        if not self.skip_rope:
            R = self.rope_head_dim
            k_rope = self.rotary_emb.override_k(key[..., :R])
            dummy = torch.empty_like(k_rope)
            _, k_rope = self.rotary_emb.inner(positions, dummy, k_rope)
            self._update_rope_guarded(key[..., :R], k_rope)
        if self.fused_indexer_hadamard:
            key = M.rotate_activation(key)
        self._store_index_k_cache(
            forward_batch, layer_id, key, act_quant=act_quant,
            out_cache_loc=out_cache_loc,
        )

    indexer._fused_k_prepare_and_store = types.MethodType(_impl, indexer)


def install_on_mla(mla):
    if getattr(mla, "_dsa_load_installed", False):
        return
    mla._dsa_load_installed = True

    indexer = getattr(mla, "indexer", None)
    layer_id = int(getattr(mla, "layer_id", -1))
    if indexer is None:
        return

    path = os.path.join(os.environ["INDEXER_LOAD_DIR"], f"layer{layer_id:03d}.pt")
    if not os.path.exists(path):
        return  # 该层没参与训练，保持原权重

    if getattr(indexer, "use_dsa_indexer_fusion", False):
        raise RuntimeError(
            f"layer {layer_id}: 融合 indexer 路径没有 c_q/c_k 的注入点；"
            "请设置 SGLANG_DISABLE_DSA_INDEXER_FUSION=1 后重启"
        )

    handle = None

    def _hook(module, _args, _kwargs):
        nonlocal handle
        if handle is not None:
            handle.remove()
        step, nd = _apply_layer(indexer, _load_layer(path))
        print(
            f"[dsa_indexer_load] layer {layer_id}: loaded ckpt step {step}, "
            f"center dims={nd}",
            flush=True,
        )

    handle = indexer.register_forward_pre_hook(_hook, with_kwargs=True)


def _patch(module):
    cls = getattr(module, _TARGET_CLASS, None)
    if cls is None or getattr(cls, "_dsa_load_patched", False):
        return
    cls._dsa_load_patched = True
    orig_init = cls.__init__

    @functools.wraps(orig_init)
    def __init__(self, *args, __orig=orig_init, **kwargs):
        __orig(self, *args, **kwargs)
        from dsa_indexer_load import install_on_mla

        install_on_mla(self)

    cls.__init__ = __init__
    print(f"[dsa_indexer_load] patched {module.__name__}.{_TARGET_CLASS}", flush=True)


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
            find_spec = getattr(finder, "find_spec", None)
            if find_spec is None:
                continue
            spec = find_spec(fullname, path, target)
            if spec is not None:
                break
        if spec is None or spec.loader is None:
            return None
        _PATCHED_MODULES.add(fullname)
        spec.loader = _Loader(spec.loader)
        return spec


def install():
    global _INSTALLED
    if _INSTALLED or not os.environ.get("INDEXER_LOAD_DIR"):
        return
    _INSTALLED = True
    sys.meta_path.insert(0, _Finder())
    module = sys.modules.get(_TARGET_MODULE)
    if module is not None:
        _patch(module)
