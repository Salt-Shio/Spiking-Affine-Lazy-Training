"""salt：在 FPGA 上跑的 SNN 的訓練端 library。

salt 的每個模組用自己的 logger（logging.getLogger(__name__)）產生訊息，不開檔、不決定印到哪；
這裡在最上層掛 NullHandler，用的人沒設定 logging 時不印。印到終端機、log 檔由用的人掛出口。
"""
import logging

logging.getLogger(__name__).addHandler(logging.NullHandler())
