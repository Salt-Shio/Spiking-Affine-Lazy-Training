"""salt/scan/int_scan.py：整數版掃描。

例子都用 f_a = 6、衰減表 48、36、27（Δt = 1、2、3，約 0.75、0.5625、0.42 × 64），表深度 3。
每一欄：A 查表（Δt = 0 是 64）→ D = A × V 右移 6 位 → U = D + 權重碼 × 2^f_V → 寫回 → 比門檻。
基準例子：一列、一個 channel，Δt = 0、1、3，權重碼 6、6、9，暫存器 8 位元、繞回，門檻 11：
- round：欄 0：U = 6。欄 1：(48 × 6 + 32) >> 6 = 5，U = 11 ≥ 11，fire，V 歸 0。欄 2：U = 9。
- truncate：欄 0：U = 6。欄 1：(48 × 6) >> 6 = 4，U = 10。欄 2：(27 × 10) >> 6 = 4，U = 13 ≥ 11，fire。
1. 手算：基準例子、捨入、不衰減跟超過表深度、溢位跟暫存器邊界、f_V、空欄跟 conv 補的那欄、
   門檻跟神經元編號。
2. 暫存器 30 位元時的衰減乘法：邊界值、500 組亂數，都跟 Python 大整數算的一樣。
3. 記軌跡：開不開記軌跡，其他結果都一樣。
4. 設定檢查。
5. JAX：jit、vmap。
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from salt.scan.int_scan import int_scan
from salt.scan.scan_queue import ScanQueue

DECAY_TABLE = [48, 36, 27]


def _row_queue(delta_t, weight_index=None, n_real=None) -> ScanQueue:
    """一列的表。weight_index 沒給就是 0、1、2…；n_real 沒給就是欄數。"""
    n_columns = len(delta_t)
    weight_index = range(n_columns) if weight_index is None else weight_index
    return ScanQueue(delta_t=jnp.asarray([delta_t], dtype=jnp.int32),
                     weight_index=jnp.asarray([list(weight_index)], dtype=jnp.int32),
                     event_index=jnp.zeros((1, n_columns), dtype=jnp.int32),
                     n_real=jnp.asarray([n_columns if n_real is None else n_real], dtype=jnp.int32))


def _scan(queue, weight_codes, *, v_th=None, decay_table=DECAY_TABLE, f_a=6, f_V=0, register_bits=8,
          round_mode="round", overflow_mode="wrap", trace=False):
    return int_scan(queue, jnp.asarray(weight_codes, dtype=jnp.int32), jnp.asarray(decay_table, dtype=jnp.int32),
                    v_th=v_th, f_a=f_a, f_V=f_V, register_bits=register_bits, round_mode=round_mode,
                    overflow_mode=overflow_mode, trace=trace)


def _ints(values) -> list:
    return np.asarray(values).tolist()


# ---------- 1. 手算 ----------

def test_base_example_round():
    result = _scan(_row_queue([0, 1, 3]), [[6, 6, 9]], v_th=11, trace=True)
    assert _ints(result.fired) == [[False, True, False]]
    assert _ints(result.fire_column) == [[0, 1, 2]]
    assert _ints(result.v_final) == [9]
    assert _ints(result.v_steps) == [[6, 0, 9]]
    assert _ints(result.v_before_write_min) == [0]
    assert _ints(result.v_before_write_max) == [11]
    assert not np.asarray(result.overflowed).any()


def test_base_example_truncate():
    result = _scan(_row_queue([0, 1, 3]), [[6, 6, 9]], v_th=11, round_mode="truncate", trace=True)
    assert _ints(result.fired) == [[False, False, True]]
    assert _ints(result.v_steps) == [[6, 10, 0]]
    assert _ints(result.v_before_write_max) == [13]


@pytest.mark.parametrize("round_mode, expected", [("round", -4), ("truncate", -5)])
def test_negative_value_rounding(round_mode, expected):
    """V = −6、A = 48：48 × (−6) ÷ 64 = −4.5。round 加半格後右移是 −4（往正無窮），truncate 是 −5（往負無窮）。"""
    result = _scan(_row_queue([0, 1]), [[-6, 0]], round_mode=round_mode)
    assert _ints(result.v_final) == [expected]
    assert _ints(result.v_before_write_min) == [-6]
    assert _ints(result.v_before_write_max) == [0]


@pytest.mark.parametrize("round_mode", ["round", "truncate"])
def test_zero_delta_t_keeps_value(round_mode):
    """Δt = 0 時 A = 64，乘完右移剛好是原值：7 → 7 + 3 = 10。"""
    assert _ints(_scan(_row_queue([0, 0]), [[7, 3]], round_mode=round_mode).v_final) == [10]


def test_delta_t_at_and_beyond_table_depth():
    """Δt = 3（表深度）查到 27：(27 × 7 + 32) >> 6 = 3，U = 3 + 2 = 5。Δt = 4 超過表深度，A = 0：U = 2。"""
    assert _ints(_scan(_row_queue([0, 3]), [[7, 2]]).v_final) == [5]
    assert _ints(_scan(_row_queue([0, 4]), [[7, 2]]).v_final) == [2]


@pytest.mark.parametrize("codes, overflow_mode, expected, before_write_min, before_write_max", [
    ([[5, 5]], "wrap", -6, 0, 10),       # U = 10，取低 4 位是 10，≥ 8 翻號成 10 − 16
    ([[5, 5]], "saturate", 7, 0, 10),
    ([[-5, -5]], "wrap", 6, -10, 0),     # U = −10，取低 4 位是 6
    ([[-5, -5]], "saturate", -8, -10, 0),
])
def test_overflow(codes, overflow_mode, expected, before_write_min, before_write_max):
    """暫存器 4 位元，範圍 −8 ~ 7，Δt 都是 0。寫回之前的最大最小值記的是溢位處理之前的 ±10。"""
    result = _scan(_row_queue([0, 0]), codes, register_bits=4, overflow_mode=overflow_mode)
    assert _ints(result.v_final) == [expected]
    assert _ints(result.overflowed) == [[False, True]]
    assert _ints(result.v_before_write_min) == [before_write_min]
    assert _ints(result.v_before_write_max) == [before_write_max]


@pytest.mark.parametrize("code, overflow_mode, expected, overflowed", [
    (7, "wrap", 7, False),         # 最大值，剛好放得下
    (-8, "wrap", -8, False),       # 最小值，剛好放得下
    (8, "wrap", -8, True),         # 超出一格，翻號成 8 − 16
    (8, "saturate", 7, True),
    (-9, "wrap", 7, True),         # 超出一格，翻號成 −9 + 16
    (-9, "saturate", -8, True),
])
def test_register_edges(code, overflow_mode, expected, overflowed):
    """暫存器 4 位元，範圍 −8 ~ 7：剛好在邊界上不算溢位，超出一格就算。"""
    result = _scan(_row_queue([0]), [[code]], register_bits=4, overflow_mode=overflow_mode)
    assert _ints(result.v_final) == [expected]
    assert _ints(result.overflowed) == [[overflowed]]


@pytest.mark.parametrize("overflow_mode, fired, v_final", [("wrap", False, -6), ("saturate", True, 0)])
def test_fire_compares_written_value(overflow_mode, fired, v_final):
    """門檻 7：U = 10 繞回成 −6，不 fire；飽和成 7，fire。比的是寫回之後的值。"""
    result = _scan(_row_queue([0, 0]), [[5, 5]], v_th=7, register_bits=4, overflow_mode=overflow_mode)
    assert _ints(result.fired) == [[False, fired]]
    assert _ints(result.v_final) == [v_final]


def test_weight_code_shifted_by_f_V():
    """f_V = 2：權重碼乘 4。欄 0：U = 12。欄 1：(48 × 12 + 32) >> 6 = 9，U = 9 + 4 = 13。"""
    result = _scan(_row_queue([0, 1]), [[3, 1]], f_V=2, trace=True)
    assert _ints(result.v_steps) == [[12, 13]]


def test_empty_columns_and_column_after_real_events():
    """真事件 2 筆、容量 4 欄。欄 0：8。欄 1：(48 × 8 + 32) >> 6 = 6，U = 10。
    欄 2 是 conv 補的那欄（Δt = 2，權重碼當 0）：(36 × 10 + 32) >> 6 = 6。欄 3 是空欄：不變。
    空欄的權重位置填 0（權重碼 8），也不會加進來。"""
    queue = _row_queue([0, 1, 2, 0], weight_index=[0, 1, 0, 0], n_real=2)
    result = _scan(queue, [[8, 4]], trace=True)
    assert _ints(result.v_steps) == [[8, 10, 6, 6]]


def test_threshold_per_channel_and_neuron_order():
    """2 列 × 2 個 channel，Δt 都是 0。第 0 列：權重位置 0、1；第 1 列：權重位置 2（只有 1 筆真事件）。
    神經元編號 = channel × 2 + 列，channel 0 的門檻 4、channel 1 的門檻 35：
    - 神經元 0（channel 0、第 0 列）：1、3，不 fire
    - 神經元 1（channel 0、第 1 列）：4 ≥ 4，fire
    - 神經元 2（channel 1、第 0 列）：10、30，不 fire
    - 神經元 3（channel 1、第 1 列）：40 ≥ 35，fire"""
    queue = ScanQueue(delta_t=jnp.zeros((2, 2), dtype=jnp.int32),
                      weight_index=jnp.asarray([[0, 1], [2, 0]], dtype=jnp.int32),
                      event_index=jnp.zeros((2, 2), dtype=jnp.int32),
                      n_real=jnp.asarray([2, 1], dtype=jnp.int32))
    codes = [[1, 2, 4], [10, 20, 40]]
    result = _scan(queue, codes, v_th=jnp.asarray([4, 35], dtype=jnp.int32))
    assert _ints(result.fired) == [[False, False], [True, False], [False, False], [True, False]]
    assert _ints(result.v_final) == [3, 0, 30, 0]
    assert _ints(_scan(queue, codes, v_th=100).v_final) == [3, 4, 30, 40]


def test_layer_without_fire_accumulates():
    """不 fire 的層：基準例子一路累積，(27 × 11 + 32) >> 6 = 5，U = 5 + 9 = 14。"""
    result = _scan(_row_queue([0, 1, 3]), [[6, 6, 9]])
    assert not np.asarray(result.fired).any()
    assert _ints(result.v_final) == [14]


# ---------- 2. 暫存器 30 位元的衰減乘法 ----------

@pytest.mark.parametrize("round_mode", ["round", "truncate"])
@pytest.mark.parametrize("start", [2 ** 29 - 1, -2 ** 29, 123456789, -333333333])
@pytest.mark.parametrize("delta_t, decay_code", [(1, 32767), (2, 16384), (3, 1)])
def test_decay_on_wide_register_matches_python_integers(round_mode, start, delta_t, decay_code):
    """f_a = 15、暫存器 30 位元：A × V 最大約 2^44，int32 放不下；拆兩半乘的結果要跟 Python 大整數一樣。"""
    product = decay_code * start
    expected = (product + 2 ** 14) >> 15 if round_mode == "round" else product >> 15
    result = _scan(_row_queue([0, delta_t]), [[start, 0]], decay_table=[32767, 16384, 1], f_a=15,
                   register_bits=30, round_mode=round_mode)
    assert _ints(result.v_final) == [expected]


@pytest.mark.parametrize("round_mode", ["round", "truncate"])
def test_decay_random_values_match_python_integers(round_mode):
    """500 組亂數一次算：第 r 列的欄 0 寫入起始值（−2^29 ~ 2^29 − 1），欄 1 的 Δt = r + 1，
    查到衰減表第 r 格（0 ~ 2^15 − 1）的亂數衰減碼；欄 1 不是真事件，權重碼當 0，最後的 V 就是衰減的結果。"""
    n_rows = 500
    rng = np.random.default_rng(0)
    starts = rng.integers(-2 ** 29, 2 ** 29, size=n_rows)
    decay_codes = rng.integers(0, 2 ** 15, size=n_rows)
    rows = np.arange(n_rows)
    queue = ScanQueue(delta_t=jnp.asarray(np.stack([np.zeros(n_rows), rows + 1], axis=1), dtype=jnp.int32),
                      weight_index=jnp.asarray(np.stack([rows, rows], axis=1), dtype=jnp.int32),
                      event_index=jnp.zeros((n_rows, 2), dtype=jnp.int32),
                      n_real=jnp.ones(n_rows, dtype=jnp.int32))
    result = _scan(queue, starts[None, :], decay_table=decay_codes, f_a=15, register_bits=30, round_mode=round_mode)
    half = 2 ** 14 if round_mode == "round" else 0
    expected = [(int(code) * int(start) + half) >> 15 for code, start in zip(decay_codes, starts)]
    assert _ints(result.v_final) == expected


# ---------- 3. 記軌跡 ----------

def test_trace_does_not_change_results():
    """3 列 × 2 個 channel 的亂數例子，暫存器 5 位元（−16 ~ 15）繞回，有 fire 也有溢位：
    開記軌跡只多交每一步的值，其他結果都一樣；最後一步的值等於最後的 V；不開時沒有每一步的值。"""
    rng = np.random.default_rng(1)
    n_rows, n_columns = 3, 6
    queue = ScanQueue(delta_t=jnp.asarray(rng.integers(0, 5, (n_rows, n_columns)), dtype=jnp.int32),
                      weight_index=jnp.asarray(rng.integers(0, 4, (n_rows, n_columns)), dtype=jnp.int32),
                      event_index=jnp.zeros((n_rows, n_columns), dtype=jnp.int32),
                      n_real=jnp.asarray([6, 4, 5], dtype=jnp.int32))
    codes = rng.integers(-12, 13, (2, 4))
    settings = dict(v_th=jnp.asarray([9, 12], dtype=jnp.int32), register_bits=5)
    traced = _scan(queue, codes, trace=True, **settings)
    untraced = _scan(queue, codes, **settings)
    assert np.asarray(untraced.fired).any() and np.asarray(untraced.overflowed).any()
    for field in ("fired", "fire_column", "v_final", "overflowed", "v_before_write_min", "v_before_write_max"):
        np.testing.assert_array_equal(np.asarray(getattr(traced, field)), np.asarray(getattr(untraced, field)))
    np.testing.assert_array_equal(np.asarray(traced.v_steps)[:, -1], np.asarray(traced.v_final))
    assert untraced.v_steps is None


# ---------- 4. 設定檢查 ----------

@pytest.mark.parametrize("settings, message", [
    (dict(f_a=0), "f_a 要在 1 ~ 15"),
    (dict(f_a=16), "f_a 要在 1 ~ 15"),
    (dict(f_V=-1), "f_V 要 ≥ 0"),
    (dict(register_bits=1), "register_bits 要在 2 ~ 30"),
    (dict(register_bits=31), "register_bits 要在 2 ~ 30"),
    (dict(round_mode="nearest"), "round_mode 要是"),
    (dict(overflow_mode="clip"), "overflow_mode 要是"),
    (dict(v_th=jnp.asarray([3, 4], dtype=jnp.int32)), "v_th 要是整層一個數"),
])
def test_bad_settings_rejected(settings, message):
    with pytest.raises(ValueError, match=message):
        _scan(_row_queue([0, 1]), [[1, 2]], **settings)


@pytest.mark.parametrize("name", ["weight_codes", "decay_table", "v_th"])
def test_float_arrays_rejected(name):
    """權重碼傳成浮點權重時，轉整數會變成 0、照樣算完，所以直接報錯。"""
    arrays = dict(weight_codes=jnp.asarray([[1, 2]], dtype=jnp.int32),
                  decay_table=jnp.asarray(DECAY_TABLE, dtype=jnp.int32), v_th=5)
    arrays[name] = jnp.asarray(arrays[name], dtype=jnp.float32)
    with pytest.raises(TypeError, match=f"{name} 要是整數型別"):
        int_scan(_row_queue([0, 1]), arrays["weight_codes"], arrays["decay_table"], v_th=arrays["v_th"], f_a=6,
                 f_V=0, register_bits=8, round_mode="round", overflow_mode="wrap")


def test_weight_codes_must_be_two_dimensional():
    with pytest.raises(ValueError, match="weight_codes 要是 2 維"):
        _scan(_row_queue([0, 1]), [1, 2])


# ---------- 5. JAX ----------

def test_jit_and_vmap_match_single_samples():
    """兩筆樣本的表疊成一批，jit 加 vmap 的結果跟一筆一筆跑一樣。"""
    queues = [_row_queue([0, 1, 3]), _row_queue([0, 2, 0], n_real=2)]
    batch = jax.tree.map(lambda *values: jnp.stack(values), *queues)
    codes = jnp.asarray([[6, 6, 9]], dtype=jnp.int32)
    table = jnp.asarray(DECAY_TABLE, dtype=jnp.int32)

    @jax.jit
    def run(queue):
        return int_scan(queue, codes, table, v_th=11, f_a=6, f_V=0, register_bits=8, round_mode="round",
                        overflow_mode="wrap")

    batched = jax.vmap(run)(batch)
    for index, queue in enumerate(queues):
        single = run(queue)
        np.testing.assert_array_equal(np.asarray(batched.fired[index]), np.asarray(single.fired))
        np.testing.assert_array_equal(np.asarray(batched.v_final[index]), np.asarray(single.v_final))
        np.testing.assert_array_equal(np.asarray(batched.v_before_write_max[index]),
                                      np.asarray(single.v_before_write_max))
