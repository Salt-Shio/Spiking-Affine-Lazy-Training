"""salt/layers/extract.py：抽輸出、記軌跡時每一步的時間。

表跟掃描結果都直接寫，不經過建佇列、掃描。沒 fire 的格子 fire_column 填 99：沒意義的值不能被讀到。
例子 A（fc 那種一列的表）：輸入 5 筆，時間 1、2、4、5、5，第 j 欄就是第 j 筆。
  第 3 筆（t = 5）讓神經元 12、5 fire，第 4 筆（t = 5）讓神經元 2 fire，第 0 筆讓神經元 5 fire。
  輸出照觸發事件排、同一筆照神經元編號：(1, 5)、(5, 5)、(5, 12)、(5, 2)。
例子 B（conv 那種兩列、兩個 channel 的表）：神經元編號 = channel × 2 + 列。
  列 0 收第 0、2 筆，列 1 收第 1、2 筆；輸入時間 3、4、6。fire 的格子要用「編號 mod 列數」找到自己那一列。
1. 抽輸出：例子 A、B、容量不夠、沒有 fire、空位、梯度從增益傳回 fire 強度。
2. 每一步的時間：一欄一步、補的那欄跟多掃的步不是真事件、每個 channel 一份。
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from salt.layers.extract import extract_spikes, step_times
from salt.scan.scan_queue import ScanQueue

TIMES_A = jnp.asarray([1, 2, 4, 5, 5], dtype=jnp.int32)
FIRES_A = [(5, 0, 0, 0.1), (12, 3, 3, 0.7), (5, 3, 3, 0.5), (2, 4, 4, 0.9)]   # (神經元, 步, 欄, 增益)


def _queue(event_index, n_real) -> ScanQueue:
    event_index = jnp.asarray(event_index, dtype=jnp.int32)
    zeros = jnp.zeros_like(event_index)
    return ScanQueue(delta_t=zeros, weight_index=zeros, event_index=event_index,
                     n_real=jnp.asarray(n_real, dtype=jnp.int32))


def _scan_grid(n_neurons, n_steps, fires):
    """(神經元, 步, 欄, 增益) 的清單換成 fired、fire_column、spike_gains。"""
    fired = np.zeros((n_neurons, n_steps), dtype=bool)
    fire_column = np.full((n_neurons, n_steps), 99, dtype=np.int32)
    gains = np.zeros((n_neurons, n_steps), dtype=np.float32)
    for neuron, step, column, gain in fires:
        fired[neuron, step], fire_column[neuron, step], gains[neuron, step] = True, column, gain
    return jnp.asarray(fired), jnp.asarray(fire_column), jnp.asarray(gains)


def _extract_a(out_spikes=6):
    fired, fire_column, gains = _scan_grid(13, 5, FIRES_A)
    return extract_spikes(_queue([[0, 1, 2, 3, 4]], [5]), fired, fire_column, gains, TIMES_A, out_spikes)


def _ints(values) -> list:
    return np.asarray(values).tolist()


# ---------- 1. 抽輸出 ----------

def test_example_a():
    stream, n_fired = _extract_a()
    assert _ints(stream.times) == [1, 5, 5, 5, 0, 0]
    assert _ints(stream.sources) == [5, 5, 12, 2, 0, 0]
    np.testing.assert_allclose(stream.gains, [0.1, 0.5, 0.7, 0.9, 0, 0])
    assert int(stream.n_real_events) == 4
    assert int(n_fired) == 4
    assert stream.times.dtype == jnp.int32 and stream.sources.dtype == jnp.int32
    assert stream.gains.dtype == jnp.float32


def test_example_b_uses_own_row():
    queue = _queue([[0, 2], [1, 2]], [2, 2])
    fires = [(1, 0, 0, 1.0), (3, 1, 1, 1.0), (2, 1, 1, 1.0), (0, 0, 0, 1.0)]
    fired, fire_column, gains = _scan_grid(4, 2, fires)
    stream, n_fired = extract_spikes(queue, fired, fire_column, gains, jnp.asarray([3, 4, 6]), 4)
    assert _ints(stream.times) == [3, 4, 6, 6]
    assert _ints(stream.sources) == [0, 1, 2, 3]
    assert int(n_fired) == 4


def test_not_enough_room():
    """容量 2、fire 4 次：事件流只裝 2 筆，fire 次數照實回報 4（需求量），讓容量處理放大重跑。"""
    stream, n_fired = _extract_a(out_spikes=2)
    assert stream.times.shape == (2,)
    assert int(stream.n_real_events) == 2
    assert int(n_fired) == 4


def test_no_fire():
    fired, fire_column, gains = _scan_grid(13, 5, [])
    stream, n_fired = extract_spikes(_queue([[0, 1, 2, 3, 4]], [5]), fired, fire_column, gains, TIMES_A, 3)
    assert _ints(stream.times) == [0, 0, 0]
    assert _ints(stream.sources) == [0, 0, 0]
    assert _ints(stream.gains) == [0, 0, 0]
    assert int(stream.n_real_events) == 0
    assert int(n_fired) == 0


def test_gradient_reaches_fire_strength():
    """下一層把增益乘進權重，梯度要經由增益回到這層 fire 那筆的強度：輸出第 k 筆乘 k + 1 再加總，
    對神經元 5 第 0 步的梯度是 1、神經元 5 第 3 步是 2、神經元 12 第 3 步是 3、神經元 2 第 4 步是 4，其他是 0。"""
    fired, fire_column, gains = _scan_grid(13, 5, FIRES_A)
    queue = _queue([[0, 1, 2, 3, 4]], [5])

    def weighted_sum(spike_gains):
        stream, _ = extract_spikes(queue, fired, fire_column, spike_gains, TIMES_A, 6)
        return jnp.sum(stream.gains * jnp.asarray([1.0, 2.0, 3.0, 4.0, 0.0, 0.0]))

    grad = np.asarray(jax.grad(weighted_sum)(gains))
    expected = np.zeros((13, 5), dtype=np.float32)
    expected[5, 0], expected[5, 3], expected[12, 3], expected[2, 4] = 1, 2, 3, 4
    np.testing.assert_array_equal(grad, expected)


def test_bad_capacity():
    fired, fire_column, gains = _scan_grid(13, 5, [])
    with pytest.raises(ValueError, match="out_spikes 要 ≥ 1"):
        extract_spikes(_queue([[0, 1, 2, 3, 4]], [5]), fired, fire_column, gains, TIMES_A, 0)


# ---------- 2. 每一步的時間 ----------

def test_step_times():
    """兩列、3 欄、兩個 channel、4 步（第 3 步是多掃的）。列 0 前兩欄是第 0、2 筆，第 2 欄是補的那欄；列 1 沒有事件。
    神經元 0、2 用列 0，神經元 1、3 用列 1。"""
    queue = _queue([[0, 2, 0], [0, 0, 0]], [2, 0])
    times, is_real = step_times(queue, jnp.asarray([3, 4, 6], dtype=jnp.int32), n_neurons=4, n_steps=4)
    row0_times, row0_real = [3, 6, 0, 0], [True, True, False, False]
    row1_times, row1_real = [0, 0, 0, 0], [False] * 4
    assert _ints(times) == [row0_times, row1_times, row0_times, row1_times]
    assert _ints(is_real) == [row0_real, row1_real, row0_real, row1_real]
    assert times.dtype == jnp.int32


def test_step_times_when_queue_too_small():
    """真事件數超過欄數（放不下）時，只有表裡有的欄算真事件。"""
    queue = _queue([[0, 1, 2]], [5])
    times, is_real = step_times(queue, jnp.asarray([3, 4, 6, 7, 8]), n_neurons=1, n_steps=3)
    assert _ints(times) == [[3, 4, 6]]
    assert _ints(is_real) == [[True, True, True]]
