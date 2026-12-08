"""让每个 Python 解释器（含 sglang 的 TP/PP 子进程）自动装上 MiniMax indexer q/k 采集 hook。

用法：把本目录加入 PYTHONPATH，并设置 M3_QK_OUT_DIR。
未设置 M3_QK_OUT_DIR 时零开销。
"""

import os

if os.environ.get("M3_QK_OUT_DIR"):
    try:
        import minimax_qk_dump

        minimax_qk_dump.install()
    except Exception as exc:  # 采集失败绝不能阻断 server 启动
        print(f"[minimax_qk_dump] install failed: {exc!r}", flush=True)
