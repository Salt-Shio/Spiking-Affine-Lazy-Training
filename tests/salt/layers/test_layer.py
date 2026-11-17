"""salt/layers/layer.py、layer_types.py：conv、fc 共用的部分。

1. 兩種層都有的設定欄位（tau、fires、v_th、alpha、init_k、name）：conv、fc 各跑一次。
2. 初始權重：形狀、範圍 ±init_k ÷ √(權重位置數)、同一把 key 同一組。
3. 神經元編號跟座標互換：conv 是 channel × H × W + y × W + x，fc 是第幾顆。
4. 種類名對照表。
"""
import math

import jax
import numpy as np
import pytest

from salt.layers.conv import ConvConfig
from salt.layers.fc import FCConfig
from salt.layers.layer import init_weights, ravel_neurons, unravel_neurons
from salt.layers.layer_types import LAYER_TYPES

COMMON = dict(tau=16.0, fires=True, v_th=1.0, alpha=2.0, init_k=5.0)


def _conv(**changes) -> ConvConfig:
    fields = dict(channels=8, kernel=3, stride=2, padding=1, **COMMON)
    fields.update(changes)
    return ConvConfig(**fields)


def _fc(**changes) -> FCConfig:
    fields = dict(neurons=10, **COMMON)
    fields.update(changes)
    return FCConfig(**fields)


BOTH = pytest.mark.parametrize("make", [_conv, _fc], ids=["conv", "fc"])


# ---------- 1. 兩種層都有的設定欄位 ----------

@BOTH
@pytest.mark.parametrize("changes", [
    dict(tau=1),                                       # 下限，int 也收
    dict(fires=False, v_th=None, alpha=None),          # 不 fire 的層不寫 v_th、alpha
    dict(name="out"),
])
def test_common_settings_accepted(make, changes):
    make(**changes)


@BOTH
@pytest.mark.parametrize("changes, message", [
    (dict(tau=0.5), "tau 要 ≥ 1"),
    (dict(tau=math.inf), "tau 要是有限值"),
    (dict(v_th=0.0), "v_th 要 > 0"),
    (dict(alpha=-1.0), "alpha 要 > 0"),
    (dict(init_k=0.0), "init_k 要 > 0"),
    (dict(v_th=None), "會 fire 的層要寫 v_th、alpha"),
    (dict(alpha=None), "會 fire 的層要寫 v_th、alpha"),
    (dict(fires=False), "不 fire 的層不寫 v_th、alpha"),
    (dict(fires=False, v_th=None), "不 fire 的層不寫 v_th、alpha"),
    (dict(name=""), "name 不能是空字串"),
])
def test_common_settings_bad_values(make, changes, message):
    with pytest.raises(ValueError, match=message):
        make(**changes)


@BOTH
@pytest.mark.parametrize("changes, message", [
    (dict(tau="16"), "tau 要是數字"),
    (dict(tau=True), "tau 要是數字"),
    (dict(fires=1), "fires 要是 bool"),
    (dict(name=3), "name 要是字串"),
])
def test_common_settings_bad_types(make, changes, message):
    with pytest.raises(TypeError, match=message):
        make(**changes)


@BOTH
def test_equal_configs_are_equal_and_hash_the_same(make):
    """設定、層是 jit 的固定參數：內容一樣的兩份要相等、hash 一樣，才會用同一份編譯結果。"""
    assert make() == make()
    assert hash(make()) == hash(make())
    assert make() != make(tau=8.0)


# ---------- 2. 初始權重 ----------

@pytest.mark.parametrize("layer, shape", [
    (_conv().build((2, 34, 34)), (8, 18)),
    (_fc().build((16, 9, 9)), (10, 1296)),
])
def test_init_weights_shape_and_range(layer, shape):
    weights = np.asarray(init_weights(layer, jax.random.key(0)))
    limit = 5.0 / math.sqrt(shape[1])
    assert weights.shape == shape
    assert weights.dtype == np.float32
    assert np.abs(weights).max() <= limit
    assert np.abs(weights).max() > 0.9 * limit   # 不是全擠在 0 附近


def test_init_weights_same_key_same_weights():
    layer = _conv().build((2, 34, 34))
    first = np.asarray(init_weights(layer, jax.random.key(0)))
    np.testing.assert_array_equal(first, np.asarray(init_weights(layer, jax.random.key(0))))
    assert not np.array_equal(first, np.asarray(init_weights(layer, jax.random.key(1))))


# ---------- 3. 神經元編號跟座標互換 ----------

def test_conv_neuron_coords():
    """conv1 輸出 8×17×17：channel 1、y 2、x 3 是 1 × 289 + 2 × 17 + 3 = 326。"""
    layer = _conv().build((2, 34, 34))
    assert [int(c) for c in unravel_neurons(layer, 326)] == [1, 2, 3]
    assert int(ravel_neurons(layer, (1, 2, 3))) == 326
    assert [int(c) for c in unravel_neurons(layer, 2311)] == [7, 16, 16]


def test_neuron_coords_round_trip():
    layer = _conv().build((2, 34, 34))
    ids = np.arange(8 * 17 * 17)
    np.testing.assert_array_equal(ravel_neurons(layer, unravel_neurons(layer, ids)), ids)


def test_fc_neuron_coords():
    layer = _fc().build((16, 9, 9))
    assert [int(c) for c in unravel_neurons(layer, 4)] == [4]
    assert int(ravel_neurons(layer, (4,))) == 4


def test_neuron_coords_out_of_range():
    layer = _conv().build((2, 34, 34))
    with pytest.raises(ValueError):
        unravel_neurons(layer, 2312)
    with pytest.raises(ValueError):
        ravel_neurons(layer, (8, 0, 0))


# ---------- 4. 種類名對照表 ----------

def test_layer_types_table():
    assert LAYER_TYPES == {"conv": ConvConfig, "fc": FCConfig}
