"""process 開頭的啟動設定，寫在一處：命令列層（train、quant、eval）跟腳本開頭都呼叫 configure_process。

要在 JAX 第一個運算之前呼叫：JAX 第一個運算時就照設定佔 GPU 記憶體，之後再設沒有效果。
漏了不會算錯，只影響記憶體跟輸出。
"""
import os
import sys


def configure_process() -> None:
    """- XLA_PYTHON_CLIENT_PREALLOCATE=false：GPU 記憶體用多少配多少，不一開始就佔走大部分（外面已經指定時照外面的）。
    - 終端機輸出逐行刷新：導到檔案或 pipe 時也每行馬上出現，跑很久的訓練看得到進度。"""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(line_buffering=True)
