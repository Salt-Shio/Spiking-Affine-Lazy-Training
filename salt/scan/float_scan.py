"""浮點版掃描：訓練用。吃表跟浮點權重，算出每顆神經元每一步有沒有 fire。

先把表換成每一欄的 (a, b)：a = (1 − 1/tau)^Δt，b = 權重 × 增益，前 n_real 欄之後 b 是 0。
每一欄把 V 換成 a × V + b。
每一步從目前這欄起拿 chunk_size 欄，先假設都不 fire，把這段 (a, b) 依序合成，平行算出每欄之後的 V；
第一個 V ≥ v_th 的欄 fire，V 換成 (1 − 強度) × V（forward 是 0），下一步從它的下一欄開始；
這段都沒 fire 就整段吃掉。兩筆事件之間 V 只往 0 衰減，所以 fire 只會發生在某一欄更新完的那一刻。
fire 的強度 forward 是 0 或 1，backward 用 ATan 替代梯度。
"""
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp

from salt.scan.scan_queue import ScanQueue, per_neuron, take_weights


@partial(jax.custom_vjp, nondiff_argnums=(1,))
def atan_spike(x: jax.Array, alpha: float) -> jax.Array:
    """fire 強度。forward：x ≥ 0 是 1，否則 0。backward：alpha/2 ÷ (1 + (π/2 · alpha · x)²)，
    同 spikingjelly 的 ATan。x 是 V − v_th。"""
    return jnp.where(x >= 0, 1.0, 0.0).astype(x.dtype)


def _atan_spike_fwd(x: jax.Array, alpha: float) -> tuple[jax.Array, jax.Array]:
    return atan_spike(x, alpha), x


def _atan_spike_bwd(alpha: float, x: jax.Array, grad_out: jax.Array) -> tuple[jax.Array]:
    half_alpha = alpha / 2.0
    scaled = jnp.pi * half_alpha * x
    return (half_alpha / (1.0 + scaled * scaled) * grad_out,)


atan_spike.defvjp(_atan_spike_fwd, _atan_spike_bwd)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class FloatScanResult:
    """一層浮點掃描的結果。神經元編號 = channel × 列數 + 列。步數 = ⌈欄數 ÷ chunk_size⌉ + 多掃次數（不 fire 的層沒有）。"""
    fired: jax.Array           # (神經元數, 步數) bool，這一步有沒有 fire
    fire_column: jax.Array     # (神經元數, 步數) int32，fire 的是第幾欄；沒 fire 的位置沒有意義
    spike_strength: jax.Array  # (神經元數, 步數) float32，fire 那筆自己的強度（forward 是 1），
                               # 抽輸出記成 spike 的增益；沒 fire 的位置是 0
    step_strength: jax.Array   # (神經元數, 步數) float32，這一步每筆真事件的強度加總，有 fire 就算到
                               # fire 那筆為止；頻率、群體解碼加總它，沒 fire 的事件也帶梯度
    v_final: jax.Array         # (神經元數,) float32，最後的 V
    extra_steps_needed: jax.Array | None  # int32 純量，要掃幾次的上界減掉 ⌈欄數 ÷ chunk_size⌉，
                                          # 跟容量處理記的多掃次數同一種數；不 fire 的層不用多掃，是 None
    v_steps: jax.Array | None  # (神經元數, 步數) float32，每一步結束時的 V（fire 的話是歸 0 之後）；記軌跡才有


def float_scan(queue: ScanQueue, weights: jax.Array, gains: jax.Array | None, *, tau: float,
               v_th: float | None, alpha: float | None, chunk_size: int, extra_steps: int | None,
               trace: bool = False) -> FloatScanResult:
    """一層的浮點掃描。

    queue: 這層的表。
    weights: (channel 數, 權重位置數) 浮點權重表。
    gains: (輸入事件流長度,) 輸入事件流每筆的增益，用表上的事件編號取來乘進權重；
        None 等於全部是 1（網路的第一層：輸入事件沒有增益）。
    tau: 衰減的時間常數，≥ 1。
    v_th、alpha: 門檻、替代梯度的銳度，都 > 0；不 fire 的層兩個都是 None。
    chunk_size: 一步最多拿幾欄，≥ 1。
    extra_steps: 多掃次數，≥ 0；不 fire 的層不用多掃，是 None。
    trace: True 時多交每一步的 V，chunk_size 要是 1。
    tau 到 trace 都是 Python 數值，jit 時當固定參數。設定不合時 raise ValueError。
    """
    _check_settings(tau, v_th, alpha, chunk_size, extra_steps, trace)
    weights = jnp.asarray(weights, dtype=jnp.float32)
    if weights.ndim != 2:
        raise ValueError(f"weights 要是 (channel 數, 權重位置數)，拿到形狀 {weights.shape}")
    n_channels = weights.shape[0]
    n_columns = queue.n_columns

    a = per_neuron(jnp.power(jnp.float32(1.0 - 1.0 / tau), queue.delta_t.astype(jnp.float32)), n_channels)
    b = take_weights(queue, weights)
    if gains is not None:
        column_gains = jnp.take(jnp.asarray(gains, dtype=jnp.float32), queue.event_index, mode="clip")
        b = b * per_neuron(column_gains, n_channels)
    n_real = per_neuron(jnp.minimum(queue.n_real, n_columns), n_channels)
    n_neurons = a.shape[0]

    # 尾端補一欄 (1, 0)：拿的範圍超過最後一欄時都夾到這一欄，V 不變
    a_padded = jnp.concatenate([a, jnp.ones((n_neurons, 1), dtype=a.dtype)], axis=1)
    b_padded = jnp.concatenate([b, jnp.zeros((n_neurons, 1), dtype=b.dtype)], axis=1)
    offsets = jnp.arange(chunk_size, dtype=jnp.int32)

    def step(carry, _):
        v, pointer = carry
        columns = jnp.minimum(pointer[:, None] + offsets[None, :], n_columns)
        a_window = jnp.take_along_axis(a_padded, columns, axis=1)
        b_window = jnp.take_along_axis(b_padded, columns, axis=1)
        a_composed, b_composed = jax.lax.associative_scan(_compose, (a_window, b_window), axis=1)
        v_window = a_composed * v[:, None] + b_composed  # (神經元數, chunk_size) 假設都不 fire 時每欄之後的 V
        if v_th is None:
            v_next = v_window[:, -1]
            fired = jnp.zeros(n_neurons, dtype=bool)
            fire_offset = jnp.full(n_neurons, chunk_size, dtype=jnp.int32)
            spike_strength = step_strength = jnp.zeros(n_neurons, dtype=jnp.float32)
        else:
            v_next, fired, fire_offset, spike_strength, step_strength = _fire_in_window(
                v_window, n_real - pointer, v_th, alpha)
        consumed = jnp.where(fired, fire_offset + 1, chunk_size)
        outputs = (fired, pointer + fire_offset, spike_strength, step_strength)
        if trace:
            outputs = outputs + (v_next,)
        return (v_next, pointer + consumed), outputs

    n_steps = _steps_without_fire(n_columns, chunk_size) + (0 if extra_steps is None else extra_steps)
    init = (jnp.zeros(n_neurons, dtype=jnp.float32), jnp.zeros(n_neurons, dtype=jnp.int32))
    (v_final, pointer_final), outputs = jax.lax.scan(step, init, None, length=n_steps)
    # scan 疊出來是 (步數, 神經元數)，轉成 (神經元數, 步數)
    outputs = [values.T for values in outputs]

    if v_th is None:
        extra_steps_needed = None
    else:
        upper_bound = _extra_steps_upper_bound(b, v_th, chunk_size)
        # 有沒有被截掉，直接看每顆神經元是不是都掃到最後一欄；上界負責的是沒掃夠時要放大多少。
        # 上界用 float32 算，捨入可能讓它少算；沒掃完時回報至少比這次給的多 1，容量處理才會判斷成不夠
        finished = jnp.all(pointer_final >= n_columns)
        extra_steps_needed = jnp.where(finished, upper_bound, jnp.maximum(upper_bound, extra_steps + 1))

    return FloatScanResult(fired=outputs[0], fire_column=outputs[1], spike_strength=outputs[2],
                           step_strength=outputs[3], v_final=v_final,
                           extra_steps_needed=extra_steps_needed,
                           v_steps=outputs[4] if trace else None)


def _check_settings(tau: float, v_th: float | None, alpha: float | None, chunk_size: int,
                    extra_steps: int | None, trace: bool) -> None:
    """float_scan 的設定檢查，不合時 raise ValueError。"""
    if tau < 1:
        raise ValueError(f"tau 要 ≥ 1（每 ms 衰減成 1 − 1/tau 倍），拿到 {tau}")
    if (v_th is None) != (alpha is None):
        raise ValueError(f"v_th、alpha 要一起給（會 fire 的層），或一起是 None（不 fire 的層），"
                         f"拿到 v_th={v_th}、alpha={alpha}")
    if v_th is not None and v_th <= 0:
        raise ValueError(f"v_th 要 > 0（V 從 0 開始），拿到 {v_th}")
    if alpha is not None and alpha <= 0:
        raise ValueError(f"alpha 要 > 0，拿到 {alpha}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size 要 ≥ 1，拿到 {chunk_size}")
    if v_th is None and extra_steps is not None:
        raise ValueError(f"不 fire 的層不用多掃，extra_steps 要是 None，拿到 {extra_steps}")
    if v_th is not None and extra_steps is None:
        raise ValueError("會 fire 的層要給多掃次數 extra_steps")
    if extra_steps is not None and extra_steps < 0:
        raise ValueError(f"extra_steps 要 ≥ 0，拿到 {extra_steps}")
    if trace and chunk_size != 1:
        raise ValueError(f"記軌跡時 chunk_size 要是 1：一步吃好幾欄時，中間每欄之後的 V 沒有算出來；"
                         f"拿到 {chunk_size}")


def _compose(earlier: tuple[jax.Array, jax.Array], later: tuple[jax.Array, jax.Array]
             ) -> tuple[jax.Array, jax.Array]:
    """先做 earlier 再做 later 的 (a, b)：V → a_later × (a_earlier × V + b_earlier) + b_later。"""
    a_earlier, b_earlier = earlier
    a_later, b_later = later
    return a_later * a_earlier, a_later * b_earlier + b_later


def _fire_in_window(v_window: jax.Array, n_real_left: jax.Array, v_th: float, alpha: float
                    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """一步裡找第一個 fire 的欄。

    v_window: (神經元數, chunk_size) 假設都不 fire 時每欄之後的 V。
    n_real_left: (神經元數,) 從這一步的第一欄算起還有幾筆真事件，可能是負的（已經掃過所有真事件）。
    回傳 (這一步結束的 V, 有沒有 fire, fire 的是這段的第幾欄（沒 fire 是 chunk_size）,
    fire 那筆的強度（沒 fire 是 0）, 這一步每筆真事件的強度加總)。
    """
    chunk_size = v_window.shape[1]
    strength = atan_spike(v_window - v_th, alpha)
    is_fire = jax.lax.stop_gradient(strength) > 0.5
    fired = jnp.any(is_fire, axis=1)
    fire_offset = jnp.where(fired, jnp.argmax(is_fire, axis=1), chunk_size).astype(jnp.int32)

    picked_offset = jnp.minimum(fire_offset, chunk_size - 1)[:, None]
    strength_at_fire = jnp.take_along_axis(strength, picked_offset, axis=1)[:, 0]
    v_at_fire = jnp.take_along_axis(v_window, picked_offset, axis=1)[:, 0]
    v_next = jnp.where(fired, (1.0 - strength_at_fire) * v_at_fire, v_window[:, -1])
    spike_strength = jnp.where(fired, strength_at_fire, 0.0)

    # 有 fire 算到 fire 那筆，沒 fire 只算真事件
    n_counted = jnp.where(fired, fire_offset + 1, jnp.clip(n_real_left, 0, chunk_size))
    counted = jnp.arange(chunk_size)[None, :] < n_counted[:, None]
    step_strength = jnp.sum(jnp.where(counted, strength, 0.0), axis=1)
    return v_next, fired, fire_offset, spike_strength, step_strength


def _steps_without_fire(n_columns, chunk_size: int):
    """都不 fire 時吃完 n_columns 欄的步數：每步吃滿 chunk_size 欄，⌈n_columns ÷ chunk_size⌉。
    n_columns 可以是 Python 整數或 jax 陣列，回傳同一種。"""
    return -(-n_columns // chunk_size)


def _extra_steps_upper_bound(b: jax.Array, v_th: float, chunk_size: int) -> jax.Array:
    """要掃幾次的上界減掉 ⌈欄數 ÷ chunk_size⌉，取所有神經元裡最大的，int32 純量。

    b: (神經元數, 欄數) 每一欄的 b，不是真事件的欄是 0。
    每次 fire 前 V < v_th，只有 b > 0 的欄可能 fire；每次 fire 又要累積到 v_th，所以
    最多 fire m 次，m = min(b > 0 的欄數, ⌊正的 b 總和 ÷ v_th⌋)。fire 會讓那一步提早結束，
    步數最多 m + ⌈(欄數 − m) ÷ chunk_size⌉。chunk_size 是 1 時一定是 0。
    """
    n_columns = b.shape[1]
    b = jax.lax.stop_gradient(b)
    n_positive = jnp.sum(b > 0, axis=1).astype(jnp.float32)
    fires_by_sum = jnp.floor(jnp.sum(jnp.maximum(b, 0.0), axis=1) / v_th)
    max_fires = jnp.minimum(n_positive, fires_by_sum).astype(jnp.int32)
    max_steps = max_fires + _steps_without_fire(n_columns - max_fires, chunk_size)
    return (jnp.max(max_steps) - _steps_without_fire(n_columns, chunk_size)).astype(jnp.int32)
