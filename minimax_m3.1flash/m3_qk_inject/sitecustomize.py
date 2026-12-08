"""通过 PYTHONPATH 注入 m3_qk_inject（仅当设置了 M3_QK_MEAN 时生效）。"""

import os

if os.environ.get("M3_QK_MEAN"):
    try:
        import m3_qk_inject

        m3_qk_inject.install()
    except Exception as exc:  # 不阻断启动，但要让问题可见
        print(f"[m3_qk_inject] install failed: {exc!r}", flush=True)
