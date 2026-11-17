"""salt/checks.py：建立設定、規格時的欄位檢查。

1. check_int：收 int，不收 bool、float、numpy 整數；下限、上下限。
2. check_number：收 int、float，不收 bool、字串；下限含不含、上限；無限大、NaN。
"""
import math

import numpy as np
import pytest

from salt.checks import check_int, check_number


# ---------- 1. check_int ----------

@pytest.mark.parametrize("value, low, high", [(1, 1, None), (5, 1, 5), (0, 0, None)])
def test_int_accepted(value, low, high):
    check_int("n", value, low, high)


@pytest.mark.parametrize("value", [True, 1.0, "1", np.int64(1)])
def test_int_wrong_type(value):
    with pytest.raises(TypeError, match="n 要是 int"):
        check_int("n", value, 0)


@pytest.mark.parametrize("value, low, high, message", [
    (0, 1, None, "n 要 ≥ 1，拿到 0"),
    (6, 1, 5, "n 要在 1 ~ 5，拿到 6"),
])
def test_int_out_of_range(value, low, high, message):
    with pytest.raises(ValueError, match=message):
        check_int("n", value, low, high)


# ---------- 2. check_number ----------

@pytest.mark.parametrize("value, low, low_inclusive, high", [
    (1, 1, True, None),          # int 也收；含下限
    (1.5, 1, True, None),
    (0.001, 0, False, None),
    (100, 0, False, 100),        # 含上限
])
def test_number_accepted(value, low, low_inclusive, high):
    check_number("x", value, low, low_inclusive=low_inclusive, high=high)


@pytest.mark.parametrize("value", [True, "1.0", None])
def test_number_wrong_type(value):
    with pytest.raises(TypeError, match="x 要是數字"):
        check_number("x", value, 0, low_inclusive=True)


@pytest.mark.parametrize("value, low, low_inclusive, high, message", [
    (0.5, 1, True, None, "x 要 ≥ 1，拿到 0.5"),
    (0, 0, False, None, "x 要 > 0，拿到 0"),
    (0, 0, False, 100, "x 要在 0（不含）~ 100，拿到 0"),
    (100.5, 0, False, 100, "x 要在 0（不含）~ 100"),
    (math.nan, 1, True, None, "x 要 ≥ 1，拿到 nan"),
    (math.inf, 1, True, None, "x 要是有限值"),
])
def test_number_out_of_range(value, low, low_inclusive, high, message):
    with pytest.raises(ValueError, match=message):
        check_number("x", value, low, low_inclusive=low_inclusive, high=high)
