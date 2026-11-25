"""example/results/log.py：log 掛上、拿掉出口。

1. 印什麼：salt、example 的 info 進 log 檔；其他套件的 info 不進、warning 進；Python warnings 進；每行開頭時間跟等級。
2. 拿掉：離開後的訊息不進剛才的檔；連跑兩次各自的檔只有自己的訊息；logger 等級改回原本的值。
3. 出錯：traceback 寫進 log 檔，錯誤原樣丟出，出口照樣拿掉。
"""
import logging
import re
import warnings

import pytest

from example.results.log import log_to


def _lines(path):
    return path.read_text(encoding="utf-8").splitlines()


# ---------- 1. 印什麼 ----------

def test_what_goes_into_the_log(tmp_path):
    path = tmp_path / "toy.log"
    with log_to(path):
        logging.getLogger("salt.run.capacity").info("容量放大")
        logging.getLogger("example.train").info("epoch 1/60")
        logging.getLogger("jax._src.xla_bridge").info("其他套件的細節")
        logging.getLogger("jax._src.xla_bridge").warning("其他套件的警告")
        warnings.warn("用 warnings 發的警告", UserWarning)
    text = path.read_text(encoding="utf-8")
    assert "容量放大" in text and "epoch 1/60" in text
    assert "其他套件的細節" not in text
    assert "其他套件的警告" in text
    assert "用 warnings 發的警告" in text
    assert re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d INFO 容量放大", _lines(path)[0])


# ---------- 2. 拿掉 ----------

def test_handlers_removed_after_block(tmp_path):
    root = logging.getLogger()
    handlers_before = list(root.handlers)
    levels_before = [logging.getLogger(name).level for name in ("", "salt", "example")]
    first, second = tmp_path / "first.log", tmp_path / "second.log"
    with log_to(first):
        logging.getLogger("example.eval").info("第一次")
    logging.getLogger("example.eval").info("兩次之間")
    with log_to(second):
        logging.getLogger("example.eval").info("第二次")
    assert [line.split(" ", 3)[3] for line in _lines(first)] == ["第一次"]
    assert [line.split(" ", 3)[3] for line in _lines(second)] == ["第二次"]
    assert root.handlers == handlers_before
    assert [logging.getLogger(name).level for name in ("", "salt", "example")] == levels_before


# ---------- 3. 出錯 ----------

def test_error_traceback_written_and_reraised(tmp_path):
    path = tmp_path / "toy.log"
    handlers_before = list(logging.getLogger().handlers)
    with pytest.raises(RuntimeError, match="壞掉了"):
        with log_to(path):
            raise RuntimeError("壞掉了")
    text = path.read_text(encoding="utf-8")
    assert "ERROR 執行出錯" in text
    assert "Traceback" in text and "RuntimeError: 壞掉了" in text
    assert logging.getLogger().handlers == handlers_before
