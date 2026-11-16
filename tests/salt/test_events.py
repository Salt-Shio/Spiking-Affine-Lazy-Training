"""salt/events.py：建立輸入事件時的檢查、兩個型別能不能進 JAX。

基準樣本是一筆 6 格、4 個真事件的樣本，輸入形狀 2×34×34（來源編號 0 ~ 2311）；
每個測試只在它上面改一處。
1. 會通過的：值、型別、形狀、邊界值、空位不檢查。
2. 會報錯的：錯誤種類，訊息帶第幾筆樣本、第幾格、值。
3. JAX：jit、vmap。
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from salt.events import EventStream, InputEvents, make_input_events

INPUT_SHAPE = (2, 34, 34)
# 來源編號 = c × 1156 + y × 34 + x：(x 5, y 3, c 1)、(x 6, y 3, c 0)、(x 5, y 4, c 1)、(x 20, y 10, c 0)
TIMES = [0, 0, 2, 7, 7, 7]
SOURCES = [1263, 108, 1297, 360, 0, 0]
N_REAL = 4


def _make(times=TIMES, sources=SOURCES, n_real=N_REAL, dtype=np.int32):
    return make_input_events(np.asarray(times, dtype=dtype), np.asarray(sources, dtype=dtype),
                             np.asarray(n_real, dtype=dtype), INPUT_SHAPE)


# ---------- 1. 會通過的 ----------

def test_base_sample_values_and_dtype_unchanged():
    """同一毫秒好幾筆（t=0、0 和 7、7）也收。"""
    events = _make()
    assert events.times.tolist() == TIMES
    assert events.sources.tolist() == SOURCES
    assert events.n_real_events == N_REAL
    for values in (events.times, events.sources, events.n_real_events):
        assert isinstance(values, np.ndarray)
        assert values.dtype == np.int32


def test_batch_keeps_shape():
    events = _make(times=[TIMES, TIMES], sources=[SOURCES, SOURCES], n_real=[N_REAL, 2])
    assert events.times.shape == (2, 6)
    assert events.sources.shape == (2, 6)
    assert events.n_real_events.tolist() == [N_REAL, 2]


def test_int64_converted_to_int32():
    events = _make(dtype=np.int64)
    assert events.times.dtype == events.sources.dtype == events.n_real_events.dtype == np.int32
    assert events.times.tolist() == TIMES
    assert events.sources.tolist() == SOURCES


def test_boundary_values_accepted():
    """時間 0 和 2³¹ − 1、來源編號 0 和 2311、真事件數等於長度。"""
    max_time = 2 ** 31 - 1
    events = _make(times=[0, 0, 2, 7, 7, max_time], sources=[0, 108, 1297, 360, 0, 2311], n_real=6,
                   dtype=np.int64)
    assert events.times.tolist() == [0, 0, 2, 7, 7, max_time]
    assert events.sources.tolist() == [0, 108, 1297, 360, 0, 2311]


def test_zero_real_events_accepted():
    """沒有事件的樣本：每一格都是空位，裡面的值不檢查。"""
    events = _make(times=[9, 3, -1, 0, 0, 0], sources=[99999, 0, 0, 0, 0, 0], n_real=0)
    assert events.n_real_events == 0


def test_padding_not_checked():
    """空位的時間遞減、負的，來源編號超出範圍，都收。"""
    events = _make(times=[0, 0, 2, 7, 3, -5], sources=[1263, 108, 1297, 360, 99999, -1])
    assert events.times.tolist() == [0, 0, 2, 7, 3, -5]


# ---------- 2. 會報錯的 ----------

@pytest.mark.parametrize("field", ["times", "sources", "n_real_events"])
def test_float_array_rejected_even_if_whole(field):
    arrays = {"times": np.asarray(TIMES), "sources": np.asarray(SOURCES), "n_real_events": np.asarray(N_REAL)}
    arrays[field] = arrays[field].astype(np.float32)
    with pytest.raises(TypeError, match=f"{field} 要是整數型別"):
        make_input_events(arrays["times"], arrays["sources"], arrays["n_real_events"], INPUT_SHAPE)


@pytest.mark.parametrize("times, sources, n_real, message", [
    (TIMES, SOURCES[:5], N_REAL, "sources 的形狀"),
    ([TIMES, TIMES], [SOURCES, SOURCES], N_REAL, "n_real_events 的形狀"),
    ([TIMES, TIMES], [SOURCES, SOURCES], [N_REAL, N_REAL, N_REAL], "n_real_events 的形狀"),
    (5, 5, N_REAL, "times 一筆是"),
    ([], [], 0, "每筆至少要 1 格"),
])
def test_shape_mismatch_rejected(times, sources, n_real, message):
    with pytest.raises(ValueError, match=message):
        _make(times=times, sources=sources, n_real=n_real)


@pytest.mark.parametrize("n_real", [-1, 7])
def test_real_event_count_out_of_range_rejected(n_real):
    with pytest.raises(ValueError, match=f"第 0 筆樣本的真事件數 {n_real} 超出 0 ~ 6"):
        _make(n_real=n_real)


def test_decreasing_time_rejected():
    with pytest.raises(ValueError, match="第 0 筆樣本第 3 格的時間 1 比前一格 2 小"):
        _make(times=[0, 0, 2, 1, 7, 7])


def test_negative_time_rejected():
    with pytest.raises(ValueError, match="第 0 筆樣本第 0 格的時間 -1 超出 0 ~ 2147483647"):
        _make(times=[-1, 0, 2, 7, 7, 7])


def test_int64_time_above_int32_rejected_with_original_value():
    """先轉成 int32 才檢查的話，2³¹ 會繞回成 −2147483648，報出錯的數字。"""
    with pytest.raises(ValueError, match="第 0 筆樣本第 3 格的時間 2147483648 超出"):
        _make(times=[0, 0, 2, 2 ** 31, 7, 7], dtype=np.int64)


@pytest.mark.parametrize("source", [2312, -1])
def test_source_out_of_range_rejected(source):
    with pytest.raises(ValueError, match=rf"第 0 筆樣本第 2 格的來源編號 {source} 超出 0 ~ 2311"):
        _make(sources=[1263, 108, source, 360, 0, 0])


def test_error_in_second_sample_reports_sample_one():
    with pytest.raises(ValueError, match="第 1 筆樣本第 1 格的來源編號 2312"):
        _make(times=[TIMES, TIMES], sources=[SOURCES, [1263, 2312, 1297, 360, 0, 0]], n_real=[N_REAL, N_REAL])


# ---------- 3. JAX ----------

def test_input_events_through_jit_and_vmap():
    events = _make(times=[TIMES, TIMES], sources=[SOURCES, SOURCES], n_real=[N_REAL, 2])

    @jax.jit
    def last_real_time(sample: InputEvents) -> jax.Array:
        return sample.times[sample.n_real_events - 1]

    assert jax.vmap(last_real_time)(events).tolist() == [7, 0]


def test_event_stream_through_jit_and_vmap():
    stream = EventStream(times=jnp.asarray([[5, 5, 7, 0], [3, 0, 0, 0]], dtype=jnp.int32),
                         sources=jnp.asarray([[5, 12, 2, 0], [9, 0, 0, 0]], dtype=jnp.int32),
                         gains=jnp.asarray([[1.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=jnp.float32),
                         n_real_events=jnp.asarray([3, 1], dtype=jnp.int32))

    @jax.jit
    def weighted_source_sum(sample: EventStream) -> jax.Array:
        return jnp.sum(sample.sources * sample.gains)

    assert jax.vmap(weighted_source_sum)(stream).tolist() == [19.0, 9.0]
