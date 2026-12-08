"""让每个 Python 解释器（含 sglang 的 TP / PP 子进程）自动装上 hook。

用法：把本目录加入 PYTHONPATH。
  - 设置 INDEXER_QK_OUT_DIR    → 安装 q/k 采集 hook（dsa_qk_dump，旧功能）
  - 设置 INDEXER_TRAIN_OUT_DIR → 安装 indexer warm-up 训练 hook（dsa_indexer_train）
两者都没设置时零开销。训练时不要同时开启采集。
"""

import os

if os.environ.get("INDEXER_QK_OUT_DIR"):
    try:
        import dsa_qk_dump

        dsa_qk_dump.install()
    except Exception as exc:  # 采集失败绝不能阻断 server 启动
        print(f"[dsa_qk_dump] install failed: {exc!r}", flush=True)

if os.environ.get("INDEXER_TRAIN_OUT_DIR"):
    # 训练 hook 安装失败要直接暴露，否则训练会静默地不发生
    import dsa_indexer_train

    dsa_indexer_train.install()

if os.environ.get("INDEXER_EVAL_OUT_DIR"):
    # 只做前向统计（原版 / 离线注入 / 全量 top-k 对比），不改参数
    import dsa_indexer_eval

    dsa_indexer_eval.install()

if os.environ.get("INDEXER_LOAD_DIR"):
    # 推理：把 warm-up 训好的 indexer 权重与 c_q/c_k 注入（失败同样要暴露）
    import dsa_indexer_load

    dsa_indexer_load.install()

if os.environ.get("INDEXER_TOPK_OUT_DIR"):
    # 采集 indexer 实际选中的 top-k 位置（dump_indexer_topk.py 的 worker 侧）
    import dump_indexer_topk

    dump_indexer_topk.install()
