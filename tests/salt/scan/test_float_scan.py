"""salt/scan/float_scan.py：浮點版掃描。

基準例子：一列（fc）、一個 channel，事件在 0、1、4 ms（Δt = 0、1、3），權重 0.6、0.6、0.9，
tau = 4（每 ms 乘 0.75）、v_th = 1、alpha = 2：
- 欄 0：V = 0.6
- 欄 1：V = 0.6 × 0.75 + 0.6 = 1.05 ≥ 1 → fire，V 歸 0
- 欄 2：V = 0 × 0.75³ + 0.9 = 0.9
1. 手算：基準例子、一步拿好幾欄、一段的第一欄就 fire、空欄、conv 補的那欄、增益、不 fire 的層（不用多掃）、神經元編號。
2. chunk_size：fire 的欄、最後的 V 跟 chunk_size 無關。
3. 步數：上界、多給的步數不改結果、沒掃完時回報的多掃次數。
4. 梯度：替代梯度的公式；兩種強度、最後的 V 對權重的梯度跟手算一樣（chunk_size 1、3）；梯度傳得到增益。
5. 記軌跡：每一步的 V；開不開記軌跡，其他結果都一樣。
6. 設定檢查。
7. JAX：jit、vmap。
"""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import salt.scan.float_scan
from salt.scan.float_scan import atan_spike, float_scan
from salt.scan.scan_queue import ScanQueue

BASE_DELTA_T = [0, 1, 3]
BASE_WEIGHTS = [[0.6, 0.6, 0.9]]
DECAY = 0.75  # tau = 4：1 − 1/4


def _row_queue(delta_t, weight_index=None, n_real=None, event_index=None) -> ScanQueue:
    """一列的表。weight_index、event_index 沒給就是 0、1、2…；n_real 沒給就是欄數。"""
    n_columns = len(delta_t)
    weight_index = range(n_columns) if weight_index is None else weight_index
    event_index = range(n_columns) if event_index is None else event_index
    return ScanQueue(delta_t=jnp.asarray([delta_t], dtype=jnp.int32),
                     weight_index=jnp.asarray([list(weight_index)], dtype=jnp.int32),
                     event_index=jnp.asarray([list(event_index)], dtype=jnp.int32),
                     n_real=jnp.asarray([n_columns if n_real is None else n_real], dtype=jnp.int32))


def _scan(queue, weights, gains=None, *, tau=4.0, v_th=1.0, alpha=2.0, chunk_size=1, extra_steps=0,
          trace=False):
    return float_scan(queue, jnp.asarray(weights, dtype=jnp.float32), gains, tau=tau, v_th=v_th, alpha=alpha,
                      chunk_size=chunk_size, extra_steps=extra_steps, trace=trace)


def _scan_without_fire(queue, weights, gains=None, **settings):
    """不 fire 的層：v_th、alpha、多掃次數都是 None。"""
    return _scan(queue, weights, gains, v_th=None, alpha=None, extra_steps=None, **settings)


def _random_case(seed: int, n_channels=4, n_rows=3, n_columns=40, n_positions=9):
    """亂數的表跟權重，用來比不同設定的結果。真事件數 30 ~ 40，權重 −0.2 ~ 0.8：整個例子 fire 35 次以上，
    也有幾顆神經元不 fire。"""
    rng = np.random.default_rng(seed)
    n_real = rng.integers(30, n_columns + 1, size=n_rows)
    is_real = np.arange(n_columns)[None, :] < n_real[:, None]
    queue = ScanQueue(delta_t=jnp.asarray(np.where(is_real, rng.integers(0, 4, (n_rows, n_columns)), 0),
                                          dtype=jnp.int32),
                      weight_index=jnp.asarray(rng.integers(0, n_positions, (n_rows, n_columns)), dtype=jnp.int32),
                      event_index=jnp.zeros((n_rows, n_columns), dtype=jnp.int32),
                      n_real=jnp.asarray(n_real, dtype=jnp.int32))
    weights = rng.uniform(-0.2, 0.8, (n_channels, n_positions)).astype(np.float32)
    return queue, weights


def _fire_columns(result) -> list[list[int]]:
    """每顆神經元 fire 的欄，照順序。"""
    fired = np.asarray(result.fired)
    columns = np.asarray(result.fire_column)
    return [columns[neuron][fired[neuron]].tolist() for neuron in range(fired.shape[0])]


# ---------- 1. 手算 ----------

def test_base_example_one_column_per_step():
    result = _scan(_row_queue(BASE_DELTA_T), BASE_WEIGHTS)
    assert np.asarray(result.fired).tolist() == [[False, True, False]]
    assert int(result.fire_column[0, 1]) == 1
    np.testing.assert_allclose(np.asarray(result.v_final), [0.9], rtol=1e-6)
    assert np.asarray(result.spike_strength).tolist() == [[0.0, 1.0, 0.0]]
    assert np.asarray(result.step_strength).tolist() == [[0.0, 1.0, 0.0]]
    assert int(result.extra_steps_needed) == 0
    assert result.v_steps is None


def test_base_example_three_columns_per_step():
    """一步拿 3 欄：第 0 步在欄 1 fire，停在那裡；第 1 步從欄 2 開始，吃完；第 2 步沒有欄可吃。
    上界：正的 b 有 3 欄，⌊2.1 ÷ 1⌋ = 2 → 最多 fire 2 次，2 + ⌈1 ÷ 3⌉ = 3 步，減掉 ⌈3 ÷ 3⌉ = 1 是 2。"""
    result = _scan(_row_queue(BASE_DELTA_T), BASE_WEIGHTS, chunk_size=3, extra_steps=2)
    assert np.asarray(result.fired).tolist() == [[True, False, False]]
    assert int(result.fire_column[0, 0]) == 1
    np.testing.assert_allclose(np.asarray(result.v_final), [0.9], rtol=1e-6)
    assert np.asarray(result.step_strength).tolist() == [[1.0, 0.0, 0.0]]
    assert int(result.extra_steps_needed) == 2


def test_fire_at_first_column_of_step():
    """權重 1.5、0.4，一步拿 2 欄：第 0 步的第一欄 V = 1.5 就 fire（這一段的第 0 欄），只吃 1 欄；
    第 1 步從欄 1 開始：V = 0 × 0.75 + 0.4 = 0.4。「沒 fire」跟「在第 0 欄 fire」找位置時都是 0，要分得開。
    上界：正的 b 有 2 欄，⌊1.9 ÷ 1⌋ = 1 → 最多 fire 1 次，1 + ⌈1 ÷ 2⌉ = 2 步，減掉 ⌈2 ÷ 2⌉ = 1 是 1。"""
    result = _scan(_row_queue([0, 1]), [[1.5, 0.4]], chunk_size=2, extra_steps=1)
    assert np.asarray(result.fired).tolist() == [[True, False]]
    assert int(result.fire_column[0, 0]) == 0
    assert np.asarray(result.spike_strength).tolist() == [[1.0, 0.0]]
    assert np.asarray(result.step_strength).tolist() == [[1.0, 0.0]]
    np.testing.assert_allclose(np.asarray(result.v_final), [0.4], rtol=1e-6)
    assert int(result.extra_steps_needed) == 1


def test_empty_columns_add_nothing_whatever_index():
    """容量 5 欄、真事件 3 筆：空欄的權重位置填 0（權重 0.6），也不會加進 V。"""
    result = _scan(_row_queue(BASE_DELTA_T + [0, 0], weight_index=[0, 1, 2, 0, 0], n_real=3), BASE_WEIGHTS)
    assert np.asarray(result.fired).tolist() == [[False, True, False, False, False]]
    np.testing.assert_allclose(np.asarray(result.v_final), [0.9], rtol=1e-6)


def test_column_after_real_events_only_decays():
    """conv 某位置收到 2 筆（0、1 ms），整串輸入最後一筆在 4 ms：補的那欄 Δt = 3，只衰減。
    V：0.2 → 0.2 × 0.75 + 0.3 = 0.45 → 0.45 × 0.75³ = 0.18984375，之後空欄不變。"""
    queue = _row_queue([0, 1, 3, 0, 0], weight_index=[0, 1, 0, 0, 0], n_real=2)
    result = _scan(queue, [[0.2, 0.3]], trace=True)
    after_catch_up = 0.45 * DECAY ** 3
    np.testing.assert_allclose(np.asarray(result.v_steps), [[0.2, 0.45] + [after_catch_up] * 3], rtol=1e-6)
    assert not np.asarray(result.fired).any()


def test_gains_taken_by_event_index():
    """三欄是輸入事件流的第 2、0、1 筆，增益 3、0.5、1：V = 0.1 × 3 + 0.2 × 0.5 + 0.4 × 1 = 0.8。
    沒給增益時是 0.1 + 0.2 + 0.4 = 0.7。"""
    queue = _row_queue([0, 0, 0], event_index=[2, 0, 1])
    gains = jnp.asarray([0.5, 1.0, 3.0], dtype=jnp.float32)
    weights = [[0.1, 0.2, 0.4]]
    with_gains = _scan_without_fire(queue, weights, gains)
    without_gains = _scan_without_fire(queue, weights)
    np.testing.assert_allclose(np.asarray(with_gains.v_final), [0.8], rtol=1e-6)
    np.testing.assert_allclose(np.asarray(without_gains.v_final), [0.7], rtol=1e-6)


def test_layer_without_fire():
    """基準例子不 fire：V = 1.05 × 0.75³ + 0.9 = 1.34296875。不用多掃，多掃次數的需求是 None。"""
    result = _scan_without_fire(_row_queue(BASE_DELTA_T), BASE_WEIGHTS, chunk_size=2)
    np.testing.assert_allclose(np.asarray(result.v_final), [1.05 * DECAY ** 3 + 0.9], rtol=1e-6)
    assert not np.asarray(result.fired).any()
    assert not np.asarray(result.spike_strength).any()
    assert not np.asarray(result.step_strength).any()
    assert result.extra_steps_needed is None


def test_neuron_order_channel_major():
    """2 列 × 2 個 channel，Δt 都是 0、不 fire，最後的 V 就是權重加總。
    第 0 列：權重位置 0、1；第 1 列：權重位置 2（只有 1 筆真事件）。神經元編號 = channel × 2 + 列。"""
    queue = ScanQueue(delta_t=jnp.zeros((2, 2), dtype=jnp.int32),
                      weight_index=jnp.asarray([[0, 1], [2, 0]], dtype=jnp.int32),
                      event_index=jnp.zeros((2, 2), dtype=jnp.int32),
                      n_real=jnp.asarray([2, 1], dtype=jnp.int32))
    result = _scan_without_fire(queue, [[0.1, 0.2, 0.4], [1.0, 2.0, 4.0]])
    np.testing.assert_allclose(np.asarray(result.v_final), [0.3, 0.4, 3.0, 4.0], rtol=1e-6)


# ---------- 2. chunk_size ----------

@pytest.mark.parametrize("seed", [0, 1])
def test_fire_columns_and_final_v_same_for_any_chunk_size(seed):
    queue, weights = _random_case(seed)
    reference = _scan(queue, weights, chunk_size=1)
    assert sum(len(columns) for columns in _fire_columns(reference)) >= 35
    for chunk_size in (2, 3, 7, 40):
        result = _scan(queue, weights, chunk_size=chunk_size, extra_steps=queue.n_columns)
        assert _fire_columns(result) == _fire_columns(reference)
        np.testing.assert_allclose(np.asarray(result.v_final), np.asarray(reference.v_final),
                                   rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(np.asarray(result.step_strength).sum(axis=1),
                                      np.asarray(reference.step_strength).sum(axis=1))


# ---------- 3. 步數 ----------

def test_extra_steps_upper_bound_example():
    """10 欄、chunk_size 5，4 欄權重 0.6、6 欄 −0.1，Δt 都是 0：
    正的 b 有 4 欄，⌊2.4 ÷ 1⌋ = 2 → 最多 fire 2 次，2 + ⌈8 ÷ 5⌉ = 4 步，減掉 ⌈10 ÷ 5⌉ = 2 是 2。
    上界只看權重，不管這次給了幾步。chunk_size 1 時一定是 0。"""
    queue = _row_queue([0] * 10, weight_index=[0, 1, 0, 1, 0, 1, 0, 1, 1, 1])
    weights = [[0.6, -0.1]]
    for extra_steps in (0, 1, 5):
        assert int(_scan(queue, weights, chunk_size=5, extra_steps=extra_steps).extra_steps_needed) == 2
    assert int(_scan(queue, weights, chunk_size=1).extra_steps_needed) == 0


def test_more_steps_than_needed_give_identical_results():
    """多掃次數給到需求、或再多 3 步，結果逐位元相同；多出來的步沒有 fire、強度是 0。"""
    queue, weights = _random_case(2)
    needed = int(_scan(queue, weights, chunk_size=4).extra_steps_needed)
    assert needed > 0
    enough = _scan(queue, weights, chunk_size=4, extra_steps=needed)
    more = _scan(queue, weights, chunk_size=4, extra_steps=needed + 3)
    n_steps = enough.fired.shape[1]
    np.testing.assert_array_equal(np.asarray(more.v_final), np.asarray(enough.v_final))
    np.testing.assert_array_equal(np.asarray(more.fired)[:, :n_steps], np.asarray(enough.fired))
    np.testing.assert_array_equal(np.asarray(more.spike_strength)[:, :n_steps], np.asarray(enough.spike_strength))
    np.testing.assert_array_equal(np.asarray(more.step_strength)[:, :n_steps], np.asarray(enough.step_strength))
    assert _fire_columns(more) == _fire_columns(enough)
    assert not np.asarray(more.fired)[:, n_steps:].any()
    assert not np.asarray(more.step_strength)[:, n_steps:].any()
    assert int(more.extra_steps_needed) == int(enough.extra_steps_needed) == needed


def test_unfinished_scan_asks_for_more_than_given(monkeypatch):
    """上界算少了、真的沒掃完時，回報的多掃次數至少比這次給的多 1。
    把上界換成 0 來造這個情況：基準例子 chunk_size 3、多掃 0 次只有 1 步，欄 1 fire 後欄 2 沒掃到。"""
    monkeypatch.setattr(salt.scan.float_scan, "_extra_steps_upper_bound",
                        lambda b, v_th, chunk_size: jnp.zeros((), dtype=jnp.int32))
    result = _scan(_row_queue(BASE_DELTA_T), BASE_WEIGHTS, chunk_size=3, extra_steps=0)
    assert int(result.extra_steps_needed) == 1
    finished = _scan(_row_queue(BASE_DELTA_T), BASE_WEIGHTS, chunk_size=3, extra_steps=1)
    assert int(finished.extra_steps_needed) == 0


# ---------- 4. 梯度 ----------

def _slope(x: float, alpha: float = 2.0) -> float:
    """替代梯度：alpha/2 ÷ (1 + (π/2 · alpha · x)²)。"""
    return (alpha / 2) / (1 + (math.pi / 2 * alpha * x) ** 2)


@pytest.mark.parametrize("alpha", [2.0, 3.0])
def test_surrogate_forward_and_backward(alpha):
    xs = jnp.asarray([-0.4, -1e-7, 0.0, 0.05, 1.3], dtype=jnp.float32)
    assert np.asarray(atan_spike(xs, alpha)).tolist() == [0.0, 0.0, 1.0, 1.0, 1.0]
    grads = jax.vmap(jax.grad(lambda x: atan_spike(x, alpha)))(xs)
    np.testing.assert_allclose(np.asarray(grads), [_slope(float(x), alpha) for x in xs], rtol=1e-5)


def _hand_gradients() -> dict[str, list[float]]:
    """事件在 0、1、5 ms（Δt = 0、1、4），權重 0.6、0.6、0.9，三種 loss 對三個權重的梯度。

    x0 = 0.6；x1 = 0.75 × 0.6 + 0.6 = 1.05，fire，之後 V = (1 − s1) × x1 = 0；x2 = 0.9，最後的 V 就是 x2。
    - ∂x1/∂w = (a1, 1, 0)，a1 = 0.75
    - fire 後的 V 對 w：(1 − s1) − x1 · slope(x1 − 1) 乘上 ∂x1/∂w，forward 的 s1 = 1，所以是
      −x1 · slope(x1 − 1) · ∂x1/∂w
    - ∂x2/∂w = a2 · (fire 後的 V 對 w) + (0, 0, 1)，a2 = 0.75⁴
    三種 loss：
    - 每一步強度加總的總和 = s0 + s1 + s2：slope(x0 − 1) · (1, 0, 0) + slope(x1 − 1) · ∂x1/∂w + slope(x2 − 1) · ∂x2/∂w
    - fire 那筆的強度的總和 = s1：slope(x1 − 1) · ∂x1/∂w
    - 最後的 V = x2：∂x2/∂w
    """
    a1, a2 = DECAY, DECAY ** 4
    x0, x1, x2 = 0.6, a1 * 0.6 + 0.6, 0.9
    d_x1 = np.array([a1, 1.0, 0.0])
    d_v_after_fire = -x1 * _slope(x1 - 1) * d_x1
    d_x2 = a2 * d_v_after_fire + np.array([0.0, 0.0, 1.0])
    d_step_strength = _slope(x0 - 1) * np.array([1.0, 0.0, 0.0]) + _slope(x1 - 1) * d_x1 + _slope(x2 - 1) * d_x2
    return {"step_strength": d_step_strength.tolist(),
            "spike_strength": (_slope(x1 - 1) * d_x1).tolist(),
            "v_final": d_x2.tolist()}


@pytest.mark.parametrize("field", ["step_strength", "spike_strength", "v_final"])
@pytest.mark.parametrize("chunk_size, extra_steps", [(1, 0), (3, 2)])
def test_gradient_matches_hand(field, chunk_size, extra_steps):
    """chunk_size 3 時第 0 步算 s0 + s1、第 1 步算 s2；fire 那筆跟最後的 V 只看 fire 在哪一欄。
    兩種 chunk_size 都要等於手算，也就跟一步拿幾欄無關。"""
    queue = _row_queue([0, 1, 4])

    def loss(weights):
        return jnp.sum(getattr(_scan(queue, weights, chunk_size=chunk_size, extra_steps=extra_steps), field))

    grads = jax.grad(loss)(jnp.asarray(BASE_WEIGHTS, dtype=jnp.float32))
    np.testing.assert_allclose(np.asarray(grads)[0], _hand_gradients()[field], rtol=1e-5)


def test_gradient_reaches_gains():
    """同 test_gains_taken_by_event_index 的例子（不 fire、Δt 都是 0）：最後的 V = Σ 權重 × 這欄的增益。
    增益第 0 筆給欄 1（權重 0.2）、第 1 筆給欄 2（0.4）、第 2 筆給欄 0（0.1），對增益的梯度是 0.2、0.4、0.1。
    下一層的梯度就是經由增益傳回上一層的替代梯度。"""
    queue = _row_queue([0, 0, 0], event_index=[2, 0, 1])
    weights = [[0.1, 0.2, 0.4]]

    def final_v(gains):
        return _scan_without_fire(queue, weights, gains).v_final[0]

    grads = jax.grad(final_v)(jnp.asarray([0.5, 1.0, 3.0], dtype=jnp.float32))
    np.testing.assert_allclose(np.asarray(grads), [0.2, 0.4, 0.1], rtol=1e-6)


# ---------- 5. 記軌跡 ----------

def test_trace_gives_v_after_each_column():
    """chunk_size 1 時第 k 步就是第 k 欄：0.6、fire 後 0、0.9。"""
    result = _scan(_row_queue(BASE_DELTA_T), BASE_WEIGHTS, trace=True)
    np.testing.assert_allclose(np.asarray(result.v_steps), [[0.6, 0.0, 0.9]], rtol=1e-6)


def test_trace_does_not_change_results():
    """亂數例子（會 fire 好幾次）：開記軌跡只多交每一步的 V，其他結果逐位元相同；
    最後一步的 V 等於最後的 V；不開時沒有每一步的 V。"""
    queue, weights = _random_case(0)
    traced = _scan(queue, weights, trace=True)
    untraced = _scan(queue, weights)
    assert np.asarray(untraced.fired).any()
    for field in ("fired", "fire_column", "spike_strength", "step_strength", "v_final", "extra_steps_needed"):
        np.testing.assert_array_equal(np.asarray(getattr(traced, field)), np.asarray(getattr(untraced, field)))
    np.testing.assert_array_equal(np.asarray(traced.v_steps)[:, -1], np.asarray(traced.v_final))
    assert untraced.v_steps is None


# ---------- 6. 設定檢查 ----------

@pytest.mark.parametrize("settings, message", [
    (dict(tau=0.5), "tau 要 ≥ 1"),
    (dict(v_th=None), "v_th、alpha 要一起給"),
    (dict(alpha=None), "v_th、alpha 要一起給"),
    (dict(v_th=None, alpha=None, extra_steps=0), "不 fire 的層不用多掃，extra_steps 要是 None"),
    (dict(extra_steps=None), "會 fire 的層要給多掃次數 extra_steps"),
    (dict(v_th=0.0), "v_th 要 > 0"),
    (dict(alpha=-1.0), "alpha 要 > 0"),
    (dict(chunk_size=0), "chunk_size 要 ≥ 1"),
    (dict(extra_steps=-1), "extra_steps 要 ≥ 0"),
    (dict(chunk_size=2, trace=True), "記軌跡時 chunk_size 要是 1"),
])
def test_bad_settings_rejected(settings, message):
    with pytest.raises(ValueError, match=message):
        _scan(_row_queue(BASE_DELTA_T), BASE_WEIGHTS, **settings)


def test_weights_must_be_two_dimensional():
    with pytest.raises(ValueError, match="weights 要是"):
        _scan(_row_queue(BASE_DELTA_T), BASE_WEIGHTS[0])


# ---------- 7. JAX ----------

def test_jit_and_vmap_match_single_samples():
    """兩筆樣本的表疊成一批，jit 加 vmap 的結果跟一筆一筆跑一樣。"""
    queues = [_row_queue(BASE_DELTA_T), _row_queue([0, 2, 0], n_real=2)]
    batch = jax.tree.map(lambda *values: jnp.stack(values), *queues)
    weights = jnp.asarray(BASE_WEIGHTS, dtype=jnp.float32)

    @jax.jit
    def run(queue):
        return float_scan(queue, weights, None, tau=4.0, v_th=1.0, alpha=2.0, chunk_size=2, extra_steps=1)

    batched = jax.vmap(run)(batch)
    for index, queue in enumerate(queues):
        single = run(queue)
        np.testing.assert_array_equal(np.asarray(batched.fired[index]), np.asarray(single.fired))
        np.testing.assert_array_equal(np.asarray(batched.v_final[index]), np.asarray(single.v_final))
        assert int(batched.extra_steps_needed[index]) == int(single.extra_steps_needed)
