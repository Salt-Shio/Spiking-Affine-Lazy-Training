"""salt/scan/scan_queue.py：每顆神經元的權重怎麼從表跟權重表取出來、神經元編號怎麼排。

表是 2 列 × 3 欄，權重表是 2 個 channel × 3 個權重位置：
- 第 0 列：權重位置 0、1、2，真事件 2 筆（第 2 欄是空欄）。
- 第 1 列：權重位置 2、0、1，真事件 1 筆。
神經元編號 = channel × 2 + 列。
"""
import jax.numpy as jnp
import numpy as np

from salt.scan.scan_queue import ScanQueue, per_neuron, take_weights

WEIGHTS = [[0.1, 0.2, 0.4],
           [1.0, 2.0, 4.0]]


def _queue(weight_index=((0, 1, 2), (2, 0, 1)), n_real=(2, 1)) -> ScanQueue:
    weight_index = jnp.asarray(weight_index, dtype=jnp.int32)
    zeros = jnp.zeros_like(weight_index)
    return ScanQueue(delta_t=zeros, weight_index=weight_index, event_index=zeros,
                     n_real=jnp.asarray(n_real, dtype=jnp.int32))


def test_weights_follow_index_and_neuron_order():
    """神經元 0、1 是 channel 0 的第 0、1 列，神經元 2、3 是 channel 1 的。"""
    taken = take_weights(_queue(), jnp.asarray(WEIGHTS, dtype=jnp.float32))
    np.testing.assert_array_equal(np.asarray(taken), np.float32([[0.1, 0.2, 0.0],
                                                                 [0.4, 0.0, 0.0],
                                                                 [1.0, 2.0, 0.0],
                                                                 [4.0, 0.0, 0.0]]))


def test_columns_after_real_events_are_zero_whatever_index():
    """空欄的權重位置填 0、填超出範圍的 99、填 −1，取出來都是 0。"""
    for filler in (0, 99, -1):
        taken = take_weights(_queue(weight_index=((0, 1, filler), (2, filler, filler))),
                             jnp.asarray(WEIGHTS, dtype=jnp.float32))
        assert np.asarray(taken)[:, 2].tolist() == [0.0, 0.0, 0.0, 0.0]
        assert np.asarray(taken)[[1, 3], 1].tolist() == [0.0, 0.0]


def test_real_count_above_columns_takes_all():
    """容量不夠時真事件數會超過欄數：整列都是真事件。"""
    taken = take_weights(_queue(n_real=(5, 3)), jnp.asarray(WEIGHTS, dtype=jnp.float32))
    np.testing.assert_allclose(np.asarray(taken)[0], [0.1, 0.2, 0.4])
    np.testing.assert_allclose(np.asarray(taken)[1], [0.4, 0.1, 0.2])


def test_integer_codes_keep_dtype():
    """整數版拿整數權重碼來取，dtype 不變、空欄是 0。"""
    taken = take_weights(_queue(), jnp.asarray([[1, 2, 4], [-3, 5, 7]], dtype=jnp.int32))
    assert taken.dtype == jnp.int32
    assert np.asarray(taken).tolist() == [[1, 2, 0], [4, 0, 0], [-3, 5, 0], [7, 0, 0]]


def test_per_neuron_repeats_rows_for_each_channel():
    row_values = jnp.asarray([[10, 11], [20, 21]])
    assert np.asarray(per_neuron(row_values, 3)).tolist() == [[10, 11], [20, 21]] * 3
    assert np.asarray(per_neuron(jnp.asarray([7, 8]), 2)).tolist() == [7, 8, 7, 8]
