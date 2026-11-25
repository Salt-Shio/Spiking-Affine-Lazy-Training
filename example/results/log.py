"""log：一次執行的訊息同時印到終端機、寫進結果資料夾的 <入口名>.log，兩邊同樣的內容、同樣的格式。

salt、example 的每個模組用自己的 logger 產生訊息，不決定印到哪。入口建好結果資料夾後用 log_to 掛上這兩個出口，
結束或出錯時拿掉：Python 的 log 設定整個程式只有一份，不拿掉的話，腳本連跑兩次時第二次的訊息會同時寫進
兩次的 log 檔。
"""
import contextlib
import logging
import os
from collections.abc import Iterator

_FORMAT = "%(asctime)s %(levelname)s %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_OWN_LOGGERS = ("salt", "example")

_logger = logging.getLogger(__name__)


@contextlib.contextmanager
def log_to(log_path: str | os.PathLike) -> Iterator[None]:
    """with 區塊裡的訊息印到終端機（stderr）、附加寫進 log_path。每行開頭是時間跟等級，例：

        2026-11-10 14:05:12 INFO epoch 41/60 loss 0.0087 ...

    - salt、example 的訊息印 info 以上；其他套件（JAX…）只印 warning 以上，免得細節訊息塞滿 log。
    - 其他套件用 Python warnings 發的警告也轉進 log，不然只出現在終端機。
    - 區塊裡出錯時，把 traceback 寫進 log，再原樣丟出。
    - 離開區塊時拿掉兩個出口，logger 的等級改回進來之前的值。
    log 檔用附加模式：續練時接在同一個檔後面。
    """
    formatter = logging.Formatter(_FORMAT, _DATE_FORMAT)
    handlers = [logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")]
    root = logging.getLogger()
    previous_levels = {name: logging.getLogger(name).level for name in ("", *_OWN_LOGGERS)}
    for handler in handlers:
        handler.setFormatter(formatter)
        root.addHandler(handler)
    root.setLevel(logging.WARNING)
    for name in _OWN_LOGGERS:
        logging.getLogger(name).setLevel(logging.INFO)
    logging.captureWarnings(True)
    try:
        yield
    except BaseException:
        _logger.exception("執行出錯")
        raise
    finally:
        logging.captureWarnings(False)
        for handler in handlers:
            root.removeHandler(handler)
            handler.close()
        for name, level in previous_levels.items():
            logging.getLogger(name).setLevel(level)
