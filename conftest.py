"""pytest 一開始先執行這個檔：在 import jax 之前設定 GPU 記憶體用多少配多少。

JAX 預設第一個運算時就佔走大部分顯示卡記憶體；設 XLA_PYTHON_CLIENT_PREALLOCATE=false
改成用到才配。用 setdefault：外面已經指定的話照外面的。
"""
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
