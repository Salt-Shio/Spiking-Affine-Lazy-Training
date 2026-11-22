"""salt/quantize/measure.py 的 bits_needed：裝得下最大、最小值的有號暫存器最少要幾位。

n 位的範圍是 −2^(n−1) ~ 2^(n−1) − 1，例如 12 位是 −2048 ~ 2047；最少 2 位。
跑網路量寬度的部分接在量化轉換整條路裡測（test_quantize.py）。
"""
import pytest

from salt.quantize.measure import bits_needed


@pytest.mark.parametrize("v_min, v_max, bits", [
    (-300, 1100, 12),   # 系統架構.md 第 6 項的例子
    (0, 2047, 12),
    (0, 2048, 13),
    (-2048, 0, 12),
    (-2049, 0, 13),
    (0, 0, 2),          # 沒有動過也要 2 位（暫存器寬度的下限）
    (-2, 1, 2),
    (-3, 0, 3),
    (0, 2, 3),
])
def test_bits_needed(v_min, v_max, bits):
    assert bits_needed(v_min, v_max) == bits
