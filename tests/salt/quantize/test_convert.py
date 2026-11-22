"""salt/quantize/convert.py：一層的轉換，權重 → 權重碼、衰減 → 查表、門檻 → 整數。

基準例子（系統架構.md 第 6 項的數字）：fc 3 個輸入 → 2 顆，tau 16、v_th 1；weight_bits 7（碼 −63 ~ 63）、per_channel、
截斷百分位 100、f_a 6、f_V 0。權重 [[0.237, −0.63, 0.1], [1.575, 0.125, −0.1]]：
上限 T 0.63、1.575 → 縮放倍率 0.01、0.025 → 權重碼 [[24, −63, 10], [63, 5, −4]]；門檻 1 ÷ s = 100、40；
衰減表 (15/16)^Δt × 64 四捨五入：60、56、53、…，第 75 格是 1，第 76 格四捨五入是 0 不存。每個測試只改一處。
1. 權重：per_tensor、截斷百分位的線性內插、卡在正中間的捨入、上限 0 的 channel（當成上限 1）。
2. 衰減表：tau 1、正中間的碼留著、夾在 2^f_a − 1、tau 大到不衰減。
3. 門檻：f_V、不 fire 的層。
4. 檢查：權重形狀、NaN。
"""
import numpy as np
import pytest

from salt.layers.conv import ConvConfig
from salt.layers.fc import FCConfig
from salt.quant_params import MeasuredRegister, QuantSpec
from salt.quantize.convert import convert_layer

WEIGHTS = [[0.237, -0.63, 0.1], [1.575, 0.125, -0.1]]


def _layer(n_inputs=3, neurons=2, **changes):
    fields = dict(neurons=neurons, tau=16.0, fires=True, v_th=1.0, alpha=2.0, init_k=1.0)
    fields.update(changes)
    return FCConfig(**fields).build((n_inputs,))


def _spec(**changes):
    fields = dict(weight_bits=7, granularity="per_channel", clip_percentile=100.0, f_a=6, f_V=0,
                  round_mode="round", overflow_mode="wrap", register=MeasuredRegister(extra_bits=0))
    fields.update(changes)
    return QuantSpec(**fields)


def _convert(weights=WEIGHTS, layer=None, **spec_changes):
    weights = np.asarray(weights, dtype=np.float32)
    if layer is None:
        layer = _layer(n_inputs=weights.shape[1], neurons=weights.shape[0])
    return convert_layer(layer, weights, _spec(**spec_changes))


def test_reference_example():
    converted = _convert()
    assert converted.weight_codes.tolist() == [[24, -63, 10], [63, 5, -4]]
    assert converted.scales.dtype == np.float32
    np.testing.assert_allclose(converted.scales, [0.01, 0.025], rtol=1e-6)
    assert converted.v_th.tolist() == [100, 40]
    assert converted.decay_table[:3].tolist() == [60, 56, 53]
    assert len(converted.decay_table) == 75
    assert converted.decay_table[-1] == 1   # (15/16)^75 × 64 ≈ 0.506 → 1；第 76 格 ≈ 0.474 → 0


def test_conv_layer():
    """conv 的權重表也是 (channel 數, 權重位置數)：2 個輸出 channel、1 × 2 × 2 個權重位置。"""
    layer = ConvConfig(channels=2, kernel=2, stride=1, padding=0, tau=16.0, fires=True, v_th=1.0, alpha=2.0,
                       init_k=1.0).build((1, 3, 3))
    converted = _convert([[0.237, -0.63, 0.1, 0.0], [1.575, 0.125, -0.1, 0.0]], layer=layer)
    assert converted.weight_codes.tolist() == [[24, -63, 10, 0], [63, 5, -4, 0]]
    assert converted.v_th.tolist() == [100, 40]


# ---------- 1. 權重 ----------

def test_per_tensor():
    """整層一個上限 1.575 → 縮放倍率都是 0.025：0.237 ÷ 0.025 = 9.48 → 9，−0.63 → −25.2 → −25；門檻都是 40。"""
    converted = _convert(granularity="per_tensor")
    assert converted.weight_codes.tolist() == [[9, -25, 4], [63, 5, -4]]
    assert converted.scales[0] == converted.scales[1]
    np.testing.assert_allclose(converted.scales, [0.025, 0.025], rtol=1e-6)
    assert converted.v_th.tolist() == [40, 40]


def test_clip_percentile_interpolates():
    """絕對值 0、0.42、0.84、2.0 的第 50 百分位是中間兩個的平均 0.63 → 縮放倍率 0.01；超過 0.63 的夾到 ±63。"""
    converted = _convert([[0.0, 0.42, -0.84, 2.0]], clip_percentile=50.0)
    np.testing.assert_allclose(converted.scales, [0.01], rtol=1e-6)
    assert converted.weight_codes.tolist() == [[0, 42, -63, 63]]


def test_rounds_half_away_from_zero():
    """上限 63/64 → 縮放倍率剛好 1/64：權重 ±2.5/64 → ±3、0.5/64 → 1，門檻 2.5/64 → 3。
    numpy 的逢五取偶會給 ±2、0、2。"""
    layer = _layer(n_inputs=4, neurons=1, v_th=2.5 / 64)
    converted = _convert([[63 / 64, 2.5 / 64, -2.5 / 64, 0.5 / 64]], layer=layer)
    assert converted.scales.tolist() == [1 / 64]
    assert converted.weight_codes.tolist() == [[63, 3, -3, 1]]
    assert converted.v_th.tolist() == [3]


def test_zero_channel():
    """整個 channel 都是 0：碼全是 0，縮放倍率用上限 1 算（1 ÷ 63），門檻 1 ÷ (1/63) = 63；另一個 channel 不受影響。"""
    converted = _convert([[0.0, 0.0, 0.0], [0.63, 0.1, -0.2]])
    assert converted.weight_codes.tolist() == [[0, 0, 0], [63, 10, -20]]
    np.testing.assert_allclose(converted.scales, [1 / 63, 0.01], rtol=1e-6)
    assert converted.v_th.tolist() == [63, 100]


def test_zero_limit_from_percentile():
    """絕對值 0、0、0、0.4 的第 50 百分位是 0：上限當成 1，縮放倍率 1/63；0.4 在 ±1 之內不夾，
    0.4 × 63 = 25.2 → 25，不會被夾成 0 消失。"""
    converted = _convert([[0.0, 0.0, 0.0, 0.4]], clip_percentile=50.0)
    assert converted.weight_codes.tolist() == [[0, 0, 0, 25]]
    np.testing.assert_allclose(converted.scales, [1 / 63], rtol=1e-6)


# ---------- 2. 衰減表 ----------

def _decay_table(tau, f_a):
    return _convert([[0.5]], layer=_layer(n_inputs=1, neurons=1, tau=tau), f_a=f_a).decay_table


def test_tau_one_has_empty_table():
    """tau 1：每 ms 衰減成 0，表深度 0。"""
    table = _decay_table(1.0, 6)
    assert table.shape == (0,)


def test_code_at_half_is_kept():
    """tau 2、f_a 1：Δt 1 是 0.5 × 2 = 1；Δt 2 是 0.25 × 2 = 0.5，往離 0 的方向進成 1，留著；Δt 3 是 0.25 → 0。"""
    assert _decay_table(2.0, 1).tolist() == [1, 1]


def test_code_capped_below_one():
    """tau 1000、f_a 6：Δt 1 是 0.999 × 64 = 63.94，四捨五入 64 存不下（只有小數位元），夾到 63。"""
    table = _decay_table(1000.0, 6)
    assert table[0] == 63
    assert table.max() == 63
    assert table[-1] == 1


def test_tau_too_large():
    with pytest.raises(ValueError, match="衰減表會無限長"):
        _decay_table(1e17, 6)


# ---------- 3. 門檻 ----------

def test_threshold_scales_with_f_V():
    """f_V 2：門檻 × 4 → 400、160；權重碼不變。"""
    converted = _convert(f_V=2)
    assert converted.v_th.tolist() == [400, 160]
    assert converted.weight_codes.tolist() == [[24, -63, 10], [63, 5, -4]]


def test_non_firing_layer_has_no_threshold():
    layer = _layer(fires=False, v_th=None, alpha=None)
    assert _convert(layer=layer).v_th is None


# ---------- 4. 檢查 ----------

def test_weight_shape():
    with pytest.raises(ValueError, match=r"weights 的形狀要是 \(channel 數, 權重位置數\) \(2, 4\)，拿到 \(2, 3\)"):
        _convert(layer=_layer(n_inputs=4))


def test_weights_not_finite():
    with pytest.raises(ValueError, match=r"weights\[1, 2\] 是 nan，要是有限值"):
        _convert([[0.1, 0.2, 0.3], [0.1, 0.2, np.nan]])
