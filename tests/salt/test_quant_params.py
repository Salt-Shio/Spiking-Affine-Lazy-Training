"""salt/quant_params.py：量化規格的欄位檢查、建立量化參數時的檢查、量化參數能不能進 JAX。

基準例子：一層 2 個輸出 channel、3 個權重位置，per_channel，weight_bits 7（權重碼 −63 ~ 63）、f_a 6、f_V 0。
縮放倍率 0.01、0.025；衰減表（tau 16）60、56、53；門檻 v_th 1 → 1 ÷ 0.01 = 100、1 ÷ 0.025 = 40；
暫存器寬度量出來 12 位元（−2048 ~ 2047）。每個測試只在它上面改一處。
1. 規格：合法的建得起來、每個欄位的型別跟範圍。
2. make_quant_params：會通過的（含邊界值）、會報錯的（訊息帶位置跟值）。
3. JAX：整包傳進 jit 拆給 int_scan，結果跟直接呼叫一樣；換權重碼不重新編譯，換規格才重新編譯。
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from salt.quant_params import (REGISTER_TYPES, FixedRegister, MeasuredRegister, QuantParams, QuantSpec,
                               make_quant_params)
from salt.scan.int_scan import int_scan
from salt.scan.scan_queue import ScanQueue

WEIGHT_CODES = [[24, -63, 0], [63, 5, -7]]
SCALES = [0.01, 0.025]
DECAY_TABLE = [60, 56, 53]
V_TH = [100, 40]
REGISTER_BITS = 12


def _spec(**changes) -> QuantSpec:
    fields = dict(weight_bits=7, granularity="per_channel", clip_percentile=100.0, f_a=6, f_V=0,
                  round_mode="round", overflow_mode="wrap", register=MeasuredRegister(extra_bits=0))
    fields.update(changes)
    return QuantSpec(**fields)


def _params(spec=None, **changes) -> QuantParams:
    arrays = dict(register_bits=REGISTER_BITS, weight_codes=np.asarray(WEIGHT_CODES, dtype=np.int32),
                  scales=np.asarray(SCALES, dtype=np.float32), decay_table=np.asarray(DECAY_TABLE, dtype=np.int32),
                  v_th=np.asarray(V_TH, dtype=np.int32))
    arrays.update(changes)
    return make_quant_params(_spec() if spec is None else spec, **arrays)


def _codes_with(channel: int, position: int, value: int, dtype=np.int32) -> np.ndarray:
    codes = np.asarray(WEIGHT_CODES, dtype=dtype)
    codes[channel, position] = value
    return codes


# ---------- 1. 規格 ----------

def test_spec_fields_kept():
    spec = _spec(register=FixedRegister(bits=9), overflow_mode="saturate")
    assert spec.weight_bits == 7
    assert spec.register == FixedRegister(bits=9)
    assert spec.overflow_mode == "saturate"


def test_equal_specs_are_equal_and_hash_the_same():
    """規格是 jit 的固定參數：內容一樣的兩份要相等、hash 一樣，才會用同一份編譯結果。"""
    assert _spec() == _spec()
    assert hash(_spec()) == hash(_spec())
    assert _spec() != _spec(f_V=1)


def test_register_types_table():
    assert REGISTER_TYPES == {"measured": MeasuredRegister, "fixed": FixedRegister}


@pytest.mark.parametrize("changes", [
    dict(weight_bits=2),
    dict(weight_bits=16, f_V=15),     # 權重碼 × 2^f_V 最大約 2^30
    dict(f_a=1), dict(f_a=15),
    dict(clip_percentile=100), dict(clip_percentile=0.1),
    dict(granularity="per_tensor"), dict(round_mode="truncate"), dict(overflow_mode="saturate"),
    dict(register=FixedRegister(bits=2)), dict(register=FixedRegister(bits=30)),
    dict(register=MeasuredRegister(extra_bits=3)),
])
def test_boundary_specs_accepted(changes):
    _spec(**changes)


@pytest.mark.parametrize("changes, message", [
    (dict(weight_bits=1), "weight_bits 要 ≥ 2"),
    (dict(f_a=0), "f_a 要在 1 ~ 15"),
    (dict(f_a=16), "f_a 要在 1 ~ 15"),
    (dict(f_V=-1), "f_V 要 ≥ 0"),
    (dict(weight_bits=17, f_V=15), r"weight_bits \+ f_V 要 ≤ 31"),
    (dict(weight_bits=32), r"weight_bits \+ f_V 要 ≤ 31"),
    (dict(clip_percentile=0.0), "clip_percentile 要在 0（不含）~ 100"),
    (dict(clip_percentile=100.5), "clip_percentile 要在 0（不含）~ 100"),
    (dict(clip_percentile=float("nan")), "clip_percentile 要在 0（不含）~ 100"),
    (dict(granularity="per_neuron"), "granularity 要是 'per_channel' 或 'per_tensor'"),
    (dict(round_mode="nearest"), "round_mode 要是 'round' 或 'truncate'"),
    (dict(overflow_mode="clip"), "overflow_mode 要是 'wrap' 或 'saturate'"),
])
def test_bad_spec_values_rejected(changes, message):
    with pytest.raises(ValueError, match=message):
        _spec(**changes)


@pytest.mark.parametrize("changes, message", [
    (dict(weight_bits=7.0), "weight_bits 要是 int"),
    (dict(weight_bits=True), "weight_bits 要是 int"),
    (dict(f_a="6"), "f_a 要是 int"),
    (dict(f_V=np.int64(0)), "f_V 要是 int"),
    (dict(clip_percentile=True), "clip_percentile 要是數字"),
    (dict(register={"type": "measured", "extra_bits": 0}), "register 要是 MeasuredRegister 或 FixedRegister"),
])
def test_bad_spec_types_rejected(changes, message):
    with pytest.raises(TypeError, match=message):
        _spec(**changes)


@pytest.mark.parametrize("make, error, message", [
    (lambda: FixedRegister(bits=1), ValueError, "bits 要在 2 ~ 30"),
    (lambda: FixedRegister(bits=31), ValueError, "bits 要在 2 ~ 30"),
    (lambda: FixedRegister(bits=9.0), TypeError, "bits 要是 int"),
    (lambda: MeasuredRegister(extra_bits=-1), ValueError, "extra_bits 要 ≥ 0"),
])
def test_bad_registers_rejected(make, error, message):
    with pytest.raises(error, match=message):
        make()


# ---------- 2. make_quant_params：會通過的 ----------

def test_base_example_values_and_dtypes():
    params = _params()
    assert params.spec == _spec()
    assert params.register_bits == REGISTER_BITS
    assert params.weight_codes.tolist() == WEIGHT_CODES
    assert params.decay_table.tolist() == DECAY_TABLE
    assert params.v_th.tolist() == V_TH
    np.testing.assert_array_equal(params.scales, np.asarray(SCALES, dtype=np.float32))
    for values, dtype in ((params.weight_codes, np.int32), (params.scales, np.float32),
                          (params.decay_table, np.int32), (params.v_th, np.int32)):
        assert isinstance(values, np.ndarray)
        assert values.dtype == dtype


def test_other_integer_and_float_dtypes_converted():
    params = _params(weight_codes=np.asarray(WEIGHT_CODES, dtype=np.int64), scales=np.asarray(SCALES),
                     decay_table=np.asarray(DECAY_TABLE, dtype=np.uint8), v_th=np.asarray(V_TH, dtype=np.int16))
    assert params.weight_codes.dtype == np.int32
    assert params.scales.dtype == np.float32
    assert params.decay_table.dtype == np.int32
    assert params.v_th.dtype == np.int32


def test_layer_without_fire_has_no_threshold():
    assert _params(v_th=None).v_th is None


@pytest.mark.parametrize("changes", [
    dict(weight_codes=_codes_with(0, 1, -63)),
    dict(weight_codes=_codes_with(1, 0, 63)),
    dict(v_th=np.asarray([2047, 1], dtype=np.int32)),        # 12 位元的上限、門檻的下限
    dict(decay_table=np.asarray([63, 0], dtype=np.int32)),   # f_a 6 的上限、下限
    dict(decay_table=np.zeros(0, dtype=np.int32)),           # 表深度 0：Δt ≥ 1 一律衰減到 0
    dict(register_bits=30),                                  # 量寬度時 measured 的層先開 30 位元
    dict(register_bits=2, v_th=np.asarray([1, 1], dtype=np.int32)),
])
def test_boundary_values_accepted(changes):
    _params(**changes)


def test_small_dtype_compared_with_wide_range():
    """int8 的權重碼配上限 2^30 − 1 的 weight_bits 31：用原本的型別比，不會因為上限超出 int8 而比錯。"""
    params = _params(_spec(weight_bits=31), weight_codes=np.asarray(WEIGHT_CODES, dtype=np.int8))
    assert params.weight_codes.tolist() == WEIGHT_CODES


def test_fixed_register_with_matching_width_accepted():
    params = _params(_spec(register=FixedRegister(bits=9), overflow_mode="saturate"), register_bits=9,
                     v_th=np.asarray([100, 40], dtype=np.int32))
    assert params.register_bits == 9


def test_per_tensor_with_equal_values_accepted():
    params = _params(_spec(granularity="per_tensor"), scales=np.asarray([0.02, 0.02], dtype=np.float32),
                     v_th=np.asarray([50, 50], dtype=np.int32))
    assert params.scales.shape == (2,)
    assert params.v_th.tolist() == [50, 50]


# ---------- 2. make_quant_params：會報錯的 ----------

@pytest.mark.parametrize("changes, message", [
    (dict(weight_codes=_codes_with(1, 2, 64)), r"weight_codes 的值 64 在第 1 個 channel 第 2 格，超出 -63 ~ 63（weight_bits 7）"),
    (dict(weight_codes=_codes_with(0, 0, -64)), r"weight_codes 的值 -64 在第 0 個 channel 第 0 格，超出 -63 ~ 63"),
    (dict(weight_codes=_codes_with(0, 2, 2 ** 40, dtype=np.int64)),
     r"weight_codes 的值 1099511627776 在第 0 個 channel 第 2 格，超出"),   # 不先轉 int32，回報原本的值
    (dict(v_th=np.asarray([100, 2048], dtype=np.int32)), r"v_th 的值 2048 在第 1 個 channel，超出 1 ~ 2047（register_bits 12）"),
    (dict(v_th=np.asarray([0, 40], dtype=np.int32)), r"v_th 的值 0 在第 0 個 channel，超出 1 ~ 2047"),
    # 系統架構的例子：門檻 40、寬度 6 位元上限 31
    (dict(register_bits=6), r"v_th 的值 100 在第 0 個 channel，超出 1 ~ 31（register_bits 6）"),
    (dict(decay_table=np.asarray([60, 64, 53], dtype=np.int32)), r"decay_table 的值 64 在第 1 格，超出 0 ~ 63（f_a 6）"),
    (dict(decay_table=np.asarray([60, -1], dtype=np.int32)), r"decay_table 的值 -1 在第 1 格，超出 0 ~ 63"),
    (dict(register_bits=1), "register_bits 要在 2 ~ 30"),
    (dict(register_bits=31), "register_bits 要在 2 ~ 30"),
    (dict(scales=np.asarray([0.01, 0.0], dtype=np.float32)), "scales 第 1 個 channel 是 0.0，要 > 0 且是有限值"),
    (dict(scales=np.asarray([-0.01, 0.025], dtype=np.float32)), "scales 第 0 個 channel 是 -0.01"),
    (dict(scales=np.asarray([np.inf, 0.025], dtype=np.float32)), "scales 第 0 個 channel 是 inf"),
    (dict(scales=np.asarray([0.01, np.nan], dtype=np.float32)), "scales 第 1 個 channel 是 nan"),
    (dict(scales=np.asarray([0.01, 1e-50])), "scales 第 1 個 channel 是 0.0"),   # float64 轉 float32 變成 0
    (dict(scales=np.asarray([0.01, 0.025, 0.02], dtype=np.float32)), r"scales 要是每個 channel 一個數 \(2,\)"),
    (dict(v_th=np.asarray([100], dtype=np.int32)), r"v_th 要是每個 channel 一個數 \(2,\)"),
    (dict(v_th=np.asarray(100, dtype=np.int32)), "v_th 要是 1 維"),
    (dict(weight_codes=np.asarray([24, -63, 0], dtype=np.int32)), "weight_codes 要是 2 維"),
    (dict(weight_codes=np.zeros((2, 0), dtype=np.int32)), "weight_codes 的 channel 數、權重位置數都要 ≥ 1"),
    (dict(decay_table=np.asarray([DECAY_TABLE], dtype=np.int32)), "decay_table 要是 1 維"),
])
def test_bad_values_rejected(changes, message):
    with pytest.raises(ValueError, match=message):
        _params(**changes)


def test_fixed_register_with_other_width_rejected():
    with pytest.raises(ValueError, match="規格的暫存器寬度直接指定 9 位元，register_bits 卻是 10"):
        _params(_spec(register=FixedRegister(bits=9)), register_bits=10)


@pytest.mark.parametrize("changes, message", [
    (dict(scales=np.asarray([0.02, 0.025], dtype=np.float32)),
     "per_tensor 時每個 channel 的 scales 要相同：第 0 個 channel 是 0.02，第 1 個是 0.025"),
    (dict(scales=np.asarray([0.02, 0.02], dtype=np.float32), v_th=np.asarray([50, 51], dtype=np.int32)),
     "per_tensor 時每個 channel 的 v_th 要相同：第 0 個 channel 是 50，第 1 個是 51"),
])
def test_per_tensor_with_different_values_rejected(changes, message):
    with pytest.raises(ValueError, match=message):
        _params(_spec(granularity="per_tensor"), **changes)


@pytest.mark.parametrize("changes, message", [
    (dict(weight_codes=np.asarray(WEIGHT_CODES, dtype=np.float32)), "weight_codes 要是整數型別"),
    (dict(decay_table=np.asarray(DECAY_TABLE, dtype=np.float32)), "decay_table 要是整數型別"),
    (dict(v_th=np.asarray(V_TH, dtype=np.float32)), "v_th 要是整數型別"),
    (dict(v_th=np.asarray([True, True])), "v_th 要是整數型別"),
    (dict(scales=np.asarray([1, 2], dtype=np.int32)), "scales 要是浮點型別"),
    (dict(register_bits=12.0), "register_bits 要是 int"),
])
def test_wrong_types_rejected(changes, message):
    """權重碼傳成浮點權重時，int_scan 照樣算完、結果是錯的，所以建立時就報錯。"""
    with pytest.raises(TypeError, match=message):
        _params(**changes)


def test_spec_must_be_quant_spec():
    with pytest.raises(TypeError, match="spec 要是 QuantSpec"):
        _params(spec={"weight_bits": 7})


# ---------- 3. JAX ----------

def _queue() -> ScanQueue:
    """一列、4 欄（3 筆真事件 + 1 欄空欄），權重位置 0、1、2。"""
    return ScanQueue(delta_t=jnp.asarray([[0, 1, 3, 0]], dtype=jnp.int32),
                     weight_index=jnp.asarray([[0, 1, 2, 0]], dtype=jnp.int32),
                     event_index=jnp.zeros((1, 4), dtype=jnp.int32),
                     n_real=jnp.asarray([3], dtype=jnp.int32))


def _int_scan_with(queue: ScanQueue, params: QuantParams):
    """層會做的事：把量化參數拆開交給 int_scan。"""
    spec = params.spec
    return int_scan(queue, params.weight_codes, params.decay_table, v_th=params.v_th, f_a=spec.f_a, f_V=spec.f_V,
                    register_bits=params.register_bits, round_mode=spec.round_mode,
                    overflow_mode=spec.overflow_mode)


def test_arrays_are_leaves_spec_and_width_are_not():
    leaves = jax.tree.leaves(_params())
    assert len(leaves) == 4    # 權重碼、縮放倍率、衰減表、門檻
    assert len(jax.tree.leaves(_params(v_th=None))) == 3


@pytest.mark.parametrize("v_th", [np.asarray(V_TH, dtype=np.int32), None])
def test_jit_splits_into_int_scan_like_direct_call(v_th):
    params = _params(weight_codes=np.asarray([[30, 40, 50], [-20, 60, 10]], dtype=np.int32), v_th=v_th)
    queue = _queue()
    jitted = jax.jit(_int_scan_with)(queue, params)
    direct = int_scan(queue, jnp.asarray([[30, 40, 50], [-20, 60, 10]], dtype=jnp.int32),
                      jnp.asarray(DECAY_TABLE, dtype=jnp.int32), v_th=None if v_th is None else jnp.asarray(v_th),
                      f_a=6, f_V=0, register_bits=REGISTER_BITS, round_mode="round", overflow_mode="wrap")
    for field in ("fired", "v_final", "overflowed", "v_before_write_min", "v_before_write_max"):
        np.testing.assert_array_equal(np.asarray(getattr(jitted, field)), np.asarray(getattr(direct, field)))


def test_new_codes_reuse_compilation_new_spec_recompiles():
    traces = []

    @jax.jit
    def run(queue, params):
        traces.append(params.spec)
        return _int_scan_with(queue, params).v_final

    queue = _queue()
    run(queue, _params())
    run(queue, _params(weight_codes=_codes_with(0, 0, 10), v_th=np.asarray([90, 30], dtype=np.int32)))
    assert len(traces) == 1
    run(queue, _params(_spec(f_V=1)))
    run(queue, _params(register_bits=13))
    assert len(traces) == 3
