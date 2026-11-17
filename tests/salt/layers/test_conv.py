"""salt/layers/conv.py：conv 層的設定、接上輸入形狀、建佇列。

例子 A：輸入 1×3×3，kernel 2、stride 1、padding 0，輸出 2×2（列 = y × 2 + x）。輸入事件（時間, y, x）：
  e0 (1, 0, 0)、e1 (3, 1, 1)、e2 (4, 2, 2)，最後一筆真事件的時間是 4。
  - e0 只在列 0，kernel (0, 0)，權重位置 0。
  - e1 在四列：列 0 kernel (1, 1) 位置 3、列 1 (1, 0) 位置 2、列 2 (0, 1) 位置 1、列 3 (0, 0) 位置 0。
  - e2 只在列 3，kernel (1, 1)，位置 3。
  每列的 Δt：真事件跟前一欄比（第一欄跟 0 比），真事件後補一欄衰減到時間 4：
  - 列 0：e0、e1 → 1、2，補 4 − 3 = 1。列 1、2：e1 → 3，補 1。列 3：e1、e2 → 3、1，補 4 − 4 = 0。
  佇列要幾欄 = 最擠的列 2 筆 + 1 = 3。
例子 B：輸入 2×4×4，kernel 3、stride 2、padding 1，輸出 2×2。事件（時間, c, y, x）：
  e0 (2, 0, 0, 0)、e1 (5, 1, 1, 2)、e2 (5, 0, 3, 3)，最後一筆真事件的時間是 5。
  - e0：列 0，kernel (1, 1)，位置 0 × 9 + 1 × 3 + 1 = 4。
  - e1：y 1 在輸出 y 0（ky 2）、1（ky 0），x 2 只在輸出 x 1（kx 1）→ 列 1 位置 9 + 6 + 1 = 16、列 3 位置 9 + 0 + 1 = 10。
  - e2：y 3 只在輸出 y 1（ky 2；輸出 y 2 超出），x 同理 → 列 3 位置 0 + 6 + 2 = 8。
  - 列 2 沒有事件：真事件數 0，第 0 欄是補的那欄，跟 0 比是 5。
1. 設定：conv 自己的欄位（兩種層都有的欄位在 test_layer.py）。
2. 接上輸入形狀：輸出形狀、權重表形狀、接不上報錯。
3. 建佇列：例子 A、B、放不下、空位事件、沒有事件、跟直接照感受野定義一筆一筆算的比、容量檢查。
4. JAX：jit、vmap。
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from salt.events import make_input_events
from salt.layers.conv import ConvConfig, ConvLayer

COMMON = dict(tau=16.0, fires=True, v_th=1.0, alpha=2.0, init_k=5.0)


def _config(**changes) -> ConvConfig:
    fields = dict(channels=8, kernel=3, stride=2, padding=1, **COMMON)
    fields.update(changes)
    return ConvConfig(**fields)


def _layer_a(channels=1) -> ConvLayer:
    return _config(channels=channels, kernel=2, stride=1, padding=0).build((1, 3, 3))


def _events_a(pad_time=0, pad_source=0):
    """例子 A 的三筆事件，後面一格空位。"""
    return make_input_events([1, 3, 4, pad_time], [0, 4, 8, pad_source], 3, (1, 3, 3))


def _ints(values) -> list:
    return np.asarray(values).tolist()


# ---------- 1. 設定 ----------

@pytest.mark.parametrize("changes", [dict(channels=1, kernel=1, stride=1, padding=0), dict(padding=5)])
def test_config_accepted(changes):
    _config(**changes)


@pytest.mark.parametrize("changes, error, message", [
    (dict(channels=0), ValueError, "channels 要 ≥ 1"),
    (dict(kernel=0), ValueError, "kernel 要 ≥ 1"),
    (dict(stride=0), ValueError, "stride 要 ≥ 1"),
    (dict(padding=-1), ValueError, "padding 要 ≥ 0"),
    (dict(channels=8.0), TypeError, "channels 要是 int"),
    (dict(kernel=True), TypeError, "kernel 要是 int"),
])
def test_config_rejected(changes, error, message):
    with pytest.raises(error, match=message):
        _config(**changes)


# ---------- 2. 接上輸入形狀 ----------

@pytest.mark.parametrize("config, input_shape, output_shape, weight_shape", [
    (_config(), (2, 34, 34), (8, 17, 17), (8, 18)),
    (_config(channels=16), (8, 17, 17), (16, 9, 9), (16, 72)),
    (_config(channels=4, kernel=2, stride=1, padding=0), (3, 5, 7), (4, 4, 6), (4, 12)),
])
def test_shapes(config, input_shape, output_shape, weight_shape):
    layer = config.build(input_shape)
    assert layer.input_shape == input_shape
    assert layer.output_shape == output_shape
    assert layer.weight_shape == weight_shape


def test_input_shape_list_becomes_tuple():
    """config 讀出來的形狀是 list，層裡存成 tuple，層才 hash 得了、當得了 jit 的固定參數。"""
    layer = _config().build([2, 34, 34])
    assert layer.input_shape == (2, 34, 34)
    assert hash(layer) == hash(_config().build((2, 34, 34)))


@pytest.mark.parametrize("input_shape, error, message", [
    ((2312,), ValueError, r"conv 的輸入要是 \(channel, 高, 寬\)"),
    ((0, 3, 3), ValueError, "輸入形狀的每一維 要 ≥ 1"),
    ((1, 3.0, 3), TypeError, "輸入形狀的每一維 要是 int"),
])
def test_bad_input_shape(input_shape, error, message):
    with pytest.raises(error, match=message):
        _config().build(input_shape)


def test_no_output_position():
    with pytest.raises(ValueError, match="沒有位置"):
        _config(kernel=5, padding=0).build((1, 2, 2))


def test_layer_needs_conv_config():
    with pytest.raises(TypeError, match="config 要是 ConvConfig"):
        ConvLayer(config="conv", input_shape=(1, 3, 3))


# ---------- 3. 建佇列 ----------

def test_example_a():
    queue, needed = _layer_a().build_queue(_events_a(), queue_columns=4)
    assert _ints(queue.delta_t) == [[1, 2, 1, 0], [3, 1, 0, 0], [3, 1, 0, 0], [3, 1, 0, 0]]
    assert _ints(queue.event_index) == [[0, 1, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [1, 2, 0, 0]]
    assert _ints(queue.weight_index) == [[0, 3, 0, 0], [2, 0, 0, 0], [1, 0, 0, 0], [0, 3, 0, 0]]
    assert _ints(queue.n_real) == [2, 1, 1, 2]
    assert int(needed) == 3
    assert queue.delta_t.dtype == jnp.int32


def test_example_b():
    layer = _config(channels=2, kernel=3, stride=2, padding=1).build((2, 4, 4))
    events = make_input_events([2, 5, 5], [0, 16 + 4 + 2, 12 + 3], 3, (2, 4, 4))
    queue, needed = layer.build_queue(events, queue_columns=3)
    assert _ints(queue.delta_t) == [[2, 3, 0], [5, 0, 0], [5, 0, 0], [5, 0, 0]]
    assert _ints(queue.event_index) == [[0, 0, 0], [1, 0, 0], [0, 0, 0], [1, 2, 0]]
    assert _ints(queue.weight_index) == [[4, 0, 0], [16, 0, 0], [0, 0, 0], [10, 8, 0]]
    assert _ints(queue.n_real) == [1, 1, 0, 2]
    assert int(needed) == 3


def test_queue_too_small():
    """容量 2 欄：列 0、3 的兩筆真事件剛好放滿，沒位置補那一欄；真事件數、需求照實回報。"""
    queue, needed = _layer_a().build_queue(_events_a(), queue_columns=2)
    assert _ints(queue.delta_t) == [[1, 2], [3, 1], [3, 1], [3, 1]]
    assert _ints(queue.event_index) == [[0, 1], [1, 0], [1, 0], [1, 2]]
    assert _ints(queue.n_real) == [2, 1, 1, 2]
    assert int(needed) == 3


def test_queue_far_too_small():
    """容量 1 欄：每列只放得下第一筆，第二筆丟掉；真事件數照實回報，掃描靠它知道被截掉。"""
    queue, needed = _layer_a().build_queue(_events_a(), queue_columns=1)
    assert _ints(queue.event_index) == [[0], [1], [1], [1]]
    assert _ints(queue.n_real) == [2, 1, 1, 2]
    assert int(needed) == 3


def test_padding_events_ignored():
    """空位的時間、來源是什麼都不影響：輸入事件的空位沒有意義，可能是超出範圍的值。"""
    expected = _layer_a().build_queue(_events_a(), queue_columns=4)
    for pad_time, pad_source in [(0, 0), (2 ** 31 - 1, 8), (-5, -7), (99, 10_000)]:
        queue, needed = _layer_a().build_queue(_events_a(pad_time, pad_source), queue_columns=4)
        for name in ("delta_t", "event_index", "weight_index", "n_real"):
            assert _ints(getattr(queue, name)) == _ints(getattr(expected[0], name)), (pad_time, pad_source, name)
        assert int(needed) == int(expected[1])


def test_no_events():
    """沒有真事件：每列真事件數 0，補的那欄跟 0 比、最後一筆的時間也當 0，Δt 全是 0。"""
    events = make_input_events([7, 9], [3, 5], 0, (1, 3, 3))
    queue, needed = _layer_a().build_queue(events, queue_columns=3)
    assert _ints(queue.delta_t) == [[0, 0, 0]] * 4
    assert _ints(queue.n_real) == [0, 0, 0, 0]
    assert int(needed) == 1


def _expected_rows(times, channels, ys, xs, n_real, input_shape, kernel, stride, padding):
    """照感受野的定義一筆一筆算：輸出位置 (oy, ox) 收 ky = y − oy × stride + padding、kx 同理都在 0 ~ kernel − 1 的事件。
    回傳每列的 [(事件編號, 權重位置), ...]。"""
    _, h_in, w_in = input_shape
    h_out = (h_in + 2 * padding - kernel) // stride + 1
    w_out = (w_in + 2 * padding - kernel) // stride + 1
    rows = [[] for _ in range(h_out * w_out)]
    for j in range(n_real):
        for oy in range(h_out):
            for ox in range(w_out):
                ky, kx = ys[j] - oy * stride + padding, xs[j] - ox * stride + padding
                if 0 <= ky < kernel and 0 <= kx < kernel:
                    rows[oy * w_out + ox].append((j, channels[j] * kernel ** 2 + ky * kernel + kx))
    return rows


@pytest.mark.parametrize("kernel, stride, padding", [
    (3, 2, 1), (2, 1, 0), (1, 1, 0), (3, 1, 2), (2, 3, 0), (5, 2, 2), (4, 3, 1),
])
def test_matches_receptive_field_definition(kernel, stride, padding):
    """亂數事件（同一毫秒好幾筆、後面有空位），跟直接照感受野定義算的每列事件、權重位置、Δt 一樣。"""
    input_shape = (2, 7, 6)
    rng = np.random.default_rng(kernel * 100 + stride * 10 + padding)
    n_real, length = 40, 45
    times = np.sort(rng.integers(0, 30, size=length))
    channels, ys, xs = rng.integers(0, 2, length), rng.integers(0, 7, length), rng.integers(0, 6, length)
    sources = channels * 42 + ys * 6 + xs
    layer = _config(channels=3, kernel=kernel, stride=stride, padding=padding).build(input_shape)
    queue_columns = 60
    queue, needed = layer.build_queue(make_input_events(times, sources, n_real, input_shape), queue_columns)

    expected = _expected_rows(times, channels, ys, xs, n_real, input_shape, kernel, stride, padding)
    last_input_time = int(times[n_real - 1])
    assert int(needed) == max(len(row) for row in expected) + 1
    for r, row in enumerate(expected):
        n = len(row)
        assert int(queue.n_real[r]) == n
        assert _ints(queue.event_index[r, :n]) == [j for j, _ in row]
        assert _ints(queue.weight_index[r, :n]) == [position for _, position in row]
        row_times = [int(times[j]) for j, _ in row]
        delta_t = [t - previous for t, previous in zip(row_times, [0] + row_times[:-1])]
        delta_t.append(last_input_time - (row_times[-1] if row_times else 0))
        delta_t += [0] * (queue_columns - len(delta_t))
        assert _ints(queue.delta_t[r]) == delta_t


@pytest.mark.parametrize("queue_columns, error, message", [
    (None, ValueError, "conv 層要給佇列容量"),
    (0, ValueError, "queue_columns 要 ≥ 1"),
    (4.0, TypeError, "queue_columns 要是 int"),
])
def test_bad_queue_columns(queue_columns, error, message):
    with pytest.raises(error, match=message):
        _layer_a().build_queue(_events_a(), queue_columns)


def test_batch_needs_vmap():
    events = make_input_events([[1, 3], [2, 4]], [[0, 4], [1, 2]], [2, 2], (1, 3, 3))
    with pytest.raises(ValueError, match="一次建一筆樣本的佇列"):
        _layer_a().build_queue(events, queue_columns=4)


# ---------- 4. JAX ----------

def test_jit_and_vmap_match_one_by_one():
    layer = _layer_a()
    batch = make_input_events([[1, 3, 4, 0], [2, 2, 6, 7]], [[0, 4, 8, 0], [4, 3, 1, 5]], [3, 4], (1, 3, 3))
    batched, needed = jax.jit(jax.vmap(lambda events: layer.build_queue(events, 4)))(batch)
    for i in range(2):
        one = make_input_events(batch.times[i], batch.sources[i], batch.n_real_events[i], (1, 3, 3))
        queue, one_needed = layer.build_queue(one, 4)
        for name in ("delta_t", "event_index", "weight_index", "n_real"):
            assert _ints(getattr(batched, name)[i]) == _ints(getattr(queue, name))
        assert int(needed[i]) == int(one_needed)
