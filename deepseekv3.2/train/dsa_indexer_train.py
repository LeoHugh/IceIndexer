"""DSA indexer warm-up 训练：轻量入口（只负责把 hook 装进 sglang）。

本文件会在每个 Python 进程启动时被 sitecustomize 导入，所以这里不 import torch。
真正的训练逻辑在 dsa_indexer_train_core.py，等模型构建时才会被导入。

做法：
  在 sglang.srt.models.deepseek_v2 被 import 时，给 DeepseekV2AttentionMLA.__init__ 打补丁，
  每构建一个 MLA 层就调用 dsa_indexer_train_core.install_on_mla(self)，在该层注册三个 hook：
    1. indexer.forward_pre_hook   ：截获 x / q_lora / positions（indexer 的原始输入）
    2. attn_mha.forward_hook      ：主干走 MHA dense 路径（FA3），截获 FA3 实际使用的 q / k，
                                    计算主干注意力概率 p、影子 indexer 的分布，做 KL，backward，更新参数；
                                    主干输出不修改
    3. attn_mqa.forward_pre_hook  ：保护——训练序列若走了稀疏 MLA 路径则直接报错
  第二阶段（INDEXER_TRAIN_STAGE=2）：prefill 走 sglang 原生稀疏 MLA；attn_mqa 的 forward-pre-hook
    把 topk_indices 换成影子 indexer（第一阶段权重初始化）选出的 top-k，交给原生稀疏 kernel，
    并在 S_t 上做 KL 训练 indexer。

环境变量见 dsa_indexer_train_core._Cfg；必填 INDEXER_TRAIN_OUT_DIR，不设则完全不生效。
"""

from __future__ import annotations

import functools
import importlib.abc
import os
import sys

_TARGET_MODULE = "sglang.srt.models.deepseek_v2"
_TARGET_CLASS = "DeepseekV2AttentionMLA"
_KV_POOL_MODULE = "sglang.srt.mem_cache.kv_cache_configurator"

_INSTALLED = False
_PATCHED_MODULES = set()


def _skip_model_indexer() -> bool:
    return os.environ.get("INDEXER_TRAIN_SKIP_MODEL_INDEXER", "1") != "0"


def _patch(module):
    cls = getattr(module, _TARGET_CLASS, None)
    if cls is None or getattr(cls, "_dsa_train_patched", False):
        return
    cls._dsa_train_patched = True
    orig_init = cls.__init__

    @functools.wraps(orig_init)
    def __init__(self, *args, __orig=orig_init, **kwargs):
        __orig(self, *args, **kwargs)
        # 安装失败必须报错：否则训练会静默地不发生
        from dsa_indexer_train_core import install_on_mla

        install_on_mla(self)

    cls.__init__ = __init__
    print(f"[dsa_indexer_train] patched {module.__name__}.{_TARGET_CLASS}", flush=True)


def _patch_kv_pool(module):
    """训练期模型自带 indexer 被跳过，index K cache 永远不读也不写。

    KV pool 本来就有 skip_topk_layers 语义：这些层只分配 0 行的占位 buffer
    （IndexKeyCache）。这里让所有层都按 skip 处理，直接省掉这块显存。
    """
    if getattr(module, "_dsa_train_pool_patched", False) or not _skip_model_indexer():
        return
    module._dsa_train_pool_patched = True
    module._should_elide_dsa_index_k = lambda *args, **kwargs: True
    module.dsa_layer_skips_topk = lambda config, layer_id: True
    print(
        "[dsa_indexer_train] patched DSA KV pool: index-K cache elided", flush=True
    )


_PATCHERS = {_TARGET_MODULE: _patch, _KV_POOL_MODULE: _patch_kv_pool}


class _Loader(importlib.abc.Loader):
    def __init__(self, inner):
        self._inner = inner

    def create_module(self, spec):
        return self._inner.create_module(spec)

    def exec_module(self, module):
        self._inner.exec_module(module)
        _PATCHERS[module.__name__](module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in _PATCHERS or fullname in _PATCHED_MODULES:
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
    """每个进程调用一次（sitecustomize 自动调用；fork 场景驱动脚本也会调用）。"""
    global _INSTALLED
    if _INSTALLED or not os.environ.get("INDEXER_TRAIN_OUT_DIR"):
        return
    _INSTALLED = True
    sys.meta_path.insert(0, _Finder())
    for name, patcher in _PATCHERS.items():
        module = sys.modules.get(name)
        if module is not None:  # 已被提前 import，直接补打
            patcher(module)