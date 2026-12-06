"""example/eval_metrics.py：從逐筆結果算統計。

1. 準確率：手算的例子；全對、全錯。
2. 報錯：形狀不同、不是一維、沒有樣本、不是整數。
"""
import numpy as np
import pytest

from example.eval_metrics import accuracy


# ---------- 1. 準確率 ----------

def test_accuracy_hand_example():
    assert accuracy([3, 1, 2], [3, 7, 2]) == pytest.approx(2 / 3)
    assert accuracy(np.asarray([0, 1, 2, 3], dtype=np.int32), np.asarray([0, 1, 2, 3], dtype=np.int64)) == 1.0
    assert accuracy([5, 5], [4, 6]) == 0.0
    assert isinstance(accuracy([1], [1]), float)


# ---------- 2. 報錯 ----------

@pytest.mark.parametrize("preds, labels, error, match", [
    ([1, 2], [1, 2, 3], ValueError, "同樣長度的一維陣列"),
    ([[1, 2]], [[1, 2]], ValueError, "同樣長度的一維陣列"),
    (np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), ValueError, "沒有樣本"),
    ([0.0, 1.0], [0, 1], TypeError, "preds 要是整數陣列"),
    ([0, 1], [0.0, 1.0], TypeError, "labels 要是整數陣列"),
])
def test_accuracy_errors(preds, labels, error, match):
    with pytest.raises(error, match=match):
        accuracy(preds, labels)
