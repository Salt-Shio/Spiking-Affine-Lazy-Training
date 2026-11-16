"""整數版掃描：部署用，照 FPGA 的暫存器一欄一欄算，結果跟硬體逐位元相同。

暫存器 V 是整數，等於膜電位 × 2^f_V。每一欄更新一次：
1. 衰減碼 A（小數 f_a 位）：Δt = 0 是 2^f_a（不衰減）；1 ≤ Δt ≤ 表深度是衰減表第 Δt − 1 格；
   Δt 超過表深度是 0。
2. D = A × V 右移 f_a 位：round 先加半格再移，truncate 直接移（都是算術右移）。
3. 寫回之前的值 U = D + 權重碼 × 2^f_V。
4. U 寫回 register_bits 位元的暫存器：超出範圍時繞回（wrap）或夾在邊界（saturate）。
5. 寫回的值 ≥ 門檻就 fire，V 歸 0。
前 n_real 欄之後的權重碼是 0；空欄的 Δt 是 0，V 不變。
全程 int32：A × V 拆成高低兩半乘，不會乘出超過 int32 的數。
"""
from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from salt.scan.scan_queue import ScanQueue, per_neuron, take_weights

MAX_REGISTER_BITS = 30   # 暫存器值加上一筆權重碼還要放得進 int32
MAX_DECAY_FRAC_BITS = 15  # A × V 的低半乘積最多 2 × f_a 位，加上半格要放得進 int32

RoundMode = Literal["round", "truncate"]
OverflowMode = Literal["wrap", "saturate"]


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class IntScanResult:
    """一層整數掃描的結果。神經元編號 = channel × 列數 + 列。一欄一步，步數 = 欄數。"""
    fired: jax.Array              # (神經元數, 欄數) bool，這一步有沒有 fire
    fire_column: jax.Array        # (神經元數, 欄數) int32，第 k 步就是第 k 欄
    v_final: jax.Array            # (神經元數,) int32，最後的暫存器值
    overflowed: jax.Array         # (神經元數, 欄數) bool，這一步寫回之前的值有沒有超出暫存器範圍
    v_before_write_min: jax.Array  # (神經元數,) int32，每一步寫回之前的值跟起始的 0 裡最小的
    v_before_write_max: jax.Array  # (神經元數,) int32，同上，最大的
    v_steps: jax.Array | None     # (神經元數, 欄數) int32，每一步寫回之後的值（fire 的話是 0）；記軌跡才有


def int_scan(queue: ScanQueue, weight_codes: jax.Array, decay_table: jax.Array, *,
             v_th: jax.Array | int | None, f_a: int, f_V: int, register_bits: int,
             round_mode: RoundMode, overflow_mode: OverflowMode, trace: bool = False) -> IntScanResult:
    """一層的整數掃描。

    queue: 這層的表。
    weight_codes: (channel 數, 權重位置數) 整數權重碼。權重碼 × 2^f_V 要放得進 int32。
    decay_table: (表深度,) 整數衰減碼，第 i 格是 Δt = i + 1 的碼，每格在 0 ~ 2^f_a − 1。
    v_th: 整數門檻，整層一個或每個 channel 一個 (channel 數,)，要在 1 ~ 暫存器最大值；不 fire 的層是 None。
    f_a: 衰減碼的小數位元，1 ~ 15。
    f_V: 暫存器的小數位元，≥ 0。
    register_bits: 暫存器寬度（含正負號），2 ~ 30。
    round_mode: "round" 或 "truncate"。overflow_mode: "wrap" 或 "saturate"。
    trace: True 時多交每一步寫回之後的值。
    f_a 到 trace 都是 Python 數值，jit 時當固定參數。設定不合時 raise ValueError，
    權重碼、衰減表、門檻不是整數型別時 raise TypeError。
    """
    _check_settings(f_a, f_V, register_bits, round_mode, overflow_mode)
    weight_codes = _as_int_array(weight_codes, "weight_codes", ndim=2)
    decay_table = _as_int_array(decay_table, "decay_table", ndim=1)
    n_channels = weight_codes.shape[0]

    codes = take_weights(queue, weight_codes)
    decay_codes = per_neuron(_decay_codes(queue.delta_t, decay_table, f_a), n_channels)
    n_neurons, n_columns = codes.shape
    if v_th is None:
        v_th_per_neuron = None
    else:
        v_th = _as_int_array(v_th, "v_th", ndim=None)
        if v_th.shape not in ((), (n_channels,)):
            raise ValueError(f"v_th 要是整層一個數，或每個 channel 一個 ({n_channels},)，拿到形狀 {v_th.shape}")
        v_th_per_neuron = jnp.repeat(jnp.broadcast_to(v_th, (n_channels,)), queue.n_rows)

    def step(carry, column):
        v, v_min, v_max = carry
        decay_code, weight_code = column
        before_write = _decay(decay_code, v, f_a, round_mode) + weight_code * (1 << f_V)
        written, overflowed = _write_back(before_write, register_bits, overflow_mode)
        if v_th_per_neuron is None:
            fired = jnp.zeros(n_neurons, dtype=bool)
            v_next = written
        else:
            fired = written >= v_th_per_neuron
            v_next = jnp.where(fired, 0, written)
        outputs = (fired, overflowed)
        if trace:
            outputs = outputs + (v_next,)
        return (v_next, jnp.minimum(v_min, before_write), jnp.maximum(v_max, before_write)), outputs

    zeros = jnp.zeros(n_neurons, dtype=jnp.int32)
    (v_final, v_min, v_max), outputs = jax.lax.scan(step, (zeros, zeros, zeros), (decay_codes.T, codes.T))
    # scan 疊出來是 (欄數, 神經元數)，轉成 (神經元數, 欄數)
    outputs = [values.T for values in outputs]
    return IntScanResult(fired=outputs[0],
                         fire_column=jnp.broadcast_to(jnp.arange(n_columns, dtype=jnp.int32), (n_neurons, n_columns)),
                         v_final=v_final, overflowed=outputs[1],
                         v_before_write_min=v_min, v_before_write_max=v_max,
                         v_steps=outputs[2] if trace else None)


def _check_settings(f_a: int, f_V: int, register_bits: int, round_mode: str, overflow_mode: str) -> None:
    """int_scan 的設定檢查，不合時 raise ValueError。"""
    if not 1 <= f_a <= MAX_DECAY_FRAC_BITS:
        raise ValueError(f"f_a 要在 1 ~ {MAX_DECAY_FRAC_BITS}（round 要加半格 2^(f_a − 1)；"
                         f"A × V 的低半乘積要放得進 int32），拿到 {f_a}")
    if f_V < 0:
        raise ValueError(f"f_V 要 ≥ 0，拿到 {f_V}")
    if not 2 <= register_bits <= MAX_REGISTER_BITS:
        raise ValueError(f"register_bits 要在 2 ~ {MAX_REGISTER_BITS}（暫存器值加上一筆權重碼要放得進 int32），"
                         f"拿到 {register_bits}")
    if round_mode not in ("round", "truncate"):
        raise ValueError(f"round_mode 要是 'round' 或 'truncate'，拿到 {round_mode!r}")
    if overflow_mode not in ("wrap", "saturate"):
        raise ValueError(f"overflow_mode 要是 'wrap' 或 'saturate'，拿到 {overflow_mode!r}")


def _as_int_array(values, name: str, ndim: int | None) -> jax.Array:
    """轉成 int32 的 jax 陣列。不是整數型別時 raise TypeError；ndim 不是 None 時維度不對 raise ValueError。"""
    values = jnp.asarray(values)
    if not np.issubdtype(values.dtype, np.integer):
        raise TypeError(f"{name} 要是整數型別，拿到 {values.dtype}")
    if ndim is not None and values.ndim != ndim:
        raise ValueError(f"{name} 要是 {ndim} 維，拿到形狀 {values.shape}")
    return values.astype(jnp.int32)


def _decay_codes(delta_t: jax.Array, decay_table: jax.Array, f_a: int) -> jax.Array:
    """每一欄的衰減碼 A，形狀同 delta_t：Δt = 0 是 2^f_a；1 ~ 表深度查表；超過表深度是 0。"""
    depth = decay_table.shape[0]
    # 表尾補一格 0，超過表深度的 Δt 都查到這一格
    padded_table = jnp.concatenate([decay_table, jnp.zeros(1, dtype=jnp.int32)])
    looked_up = padded_table[jnp.clip(delta_t - 1, 0, depth)]
    return jnp.where(delta_t == 0, 1 << f_a, looked_up).astype(jnp.int32)


def _shift_right(values: jax.Array, bits: int, round_mode: RoundMode) -> jax.Array:
    """算術右移 bits 位：round 先加半格（卡在正中間時往正無窮），truncate 直接移（往負無窮）。"""
    if round_mode == "round":
        values = values + (1 << (bits - 1))
    return values >> bits


def _decay(decay_code: jax.Array, v: jax.Array, f_a: int, round_mode: RoundMode) -> jax.Array:
    """A × V 右移 f_a 位，不乘出超過 int32 的數。

    V 拆成 高 × 2^f_a + 低：A × 高 × 2^f_a 是 2^f_a 的倍數，右移剛好是 A × 高，不用捨入；
    只有 A × 低要捨入，所以跟整個乘積一次右移的結果一樣。
    """
    high = v >> f_a
    low = v & ((1 << f_a) - 1)
    return decay_code * high + _shift_right(decay_code * low, f_a, round_mode)


def _write_back(before_write: jax.Array, register_bits: int, overflow_mode: OverflowMode
                ) -> tuple[jax.Array, jax.Array]:
    """寫回 register_bits 位元的有號暫存器，範圍 −2^(register_bits − 1) ~ 2^(register_bits − 1) − 1。

    回傳 (寫回之後的值, 有沒有超出範圍)。wrap 取低 register_bits 位（超出時翻號），saturate 夾在邊界。
    """
    half = 1 << (register_bits - 1)
    overflowed = (before_write < -half) | (before_write >= half)
    if overflow_mode == "saturate":
        return jnp.clip(before_write, -half, half - 1), overflowed
    low_bits = before_write & ((1 << register_bits) - 1)
    return jnp.where(low_bits >= half, low_bits - (1 << register_bits), low_bits), overflowed
