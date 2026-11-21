"""salt/layers/fc.py：fc 層的設定、接上輸入形狀、建佇列。

例子：輸入 2×2（攤平成 4 個來源），事件（時間, 來源）(2, 3)、(2, 0)、(5, 3)，後面一格空位。
整層一列：Δt 2、0、3（第一筆跟 0 比），權重位置就是來源 3、0、3，事件編號 0、1、2；空位的 Δt、權重位置是 0。
1. 設定：fc 自己的欄位（兩種層都有的欄位在 test_layer.py）。
2. 接上輸入形狀：任何形狀都攤平。
3. 建佇列：例子、空位事件、沒有事件、不讀佇列容量。
"""
import numpy as np
import pytest

from salt.events import make_input_events
from salt.layers.fc import FCConfig, FCLayer

COMMON = dict(tau=16.0, fires=False, init_k=5.0)


def _config(**changes) -> FCConfig:
    fields = dict(neurons=10, **COMMON)
    fields.update(changes)
    return FCConfig(**fields)


def _ints(values) -> list:
    return np.asarray(values).tolist()


# ---------- 1. 設定 ----------

@pytest.mark.parametrize("changes, error, message", [
    (dict(neurons=0), ValueError, "neurons 要 ≥ 1"),
    (dict(neurons=10.0), TypeError, "neurons 要是 int"),
])
def test_config_rejected(changes, error, message):
    with pytest.raises(error, match=message):
        _config(**changes)


# ---------- 2. 接上輸入形狀 ----------

@pytest.mark.parametrize("input_shape, weight_shape", [((16, 9, 9), (10, 1296)), ((7,), (10, 7)), ([2, 2], (10, 4))])
def test_shapes(input_shape, weight_shape):
    layer = _config().build(input_shape)
    assert layer.input_shape == tuple(input_shape)
    assert layer.output_shape == (10,)
    assert layer.weight_shape == weight_shape


@pytest.mark.parametrize("input_shape, error, message", [
    ((), ValueError, "fc 的輸入形狀至少要一維"),
    ((3, 0), ValueError, "輸入形狀的每一維 要 ≥ 1"),
    ((3, 2.0), TypeError, "輸入形狀的每一維 要是 int"),
])
def test_bad_input_shape(input_shape, error, message):
    with pytest.raises(error, match=message):
        _config().build(input_shape)


def test_layer_needs_fc_config():
    with pytest.raises(TypeError, match="config 要是 FCConfig"):
        FCLayer(config="fc", input_shape=(4,))


# ---------- 3. 建佇列 ----------

@pytest.mark.parametrize("pad_time, pad_source", [(0, 0), (1, 99), (2 ** 31 - 1, -3)])
def test_example(pad_time, pad_source):
    layer = _config().build((2, 2))
    queue, needed = layer.build_queue(make_input_events([2, 2, 5, pad_time], [3, 0, 3, pad_source], 3, (2, 2)), 1)
    assert _ints(queue.delta_t) == [[2, 0, 3, 0]]
    assert _ints(queue.weight_index) == [[3, 0, 3, 0]]
    assert _ints(queue.event_index) == [[0, 1, 2, 3]]
    assert _ints(queue.n_real) == [3]
    assert needed is None


def test_no_events():
    layer = _config().build((4,))
    queue, _ = layer.build_queue(make_input_events([5, 6], [1, 2], 0, (4,)), 1)
    assert _ints(queue.delta_t) == [[0, 0]]
    assert _ints(queue.n_real) == [0]


def test_queue_columns_not_read():
    """整串輸入都進這一列，佇列長度就是輸入事件流的長度：佇列容量給 1 或 8，表都一樣、都是 3 欄。"""
    layer = _config().build((4,))
    events = make_input_events([2, 2, 5], [3, 0, 3], 3, (4,))
    small, _ = layer.build_queue(events, 1)
    large, _ = layer.build_queue(events, 8)
    assert small.n_columns == large.n_columns == 3
    for field in ("delta_t", "weight_index", "event_index", "n_real"):
        assert _ints(getattr(small, field)) == _ints(getattr(large, field))
