"""salt/layers/forward.py：一層的 forward。

基準例子：test_conv.py 的例子 A（輸入 1×3×3，kernel 2、stride 1、padding 0，輸出 1×2×2，事件 e0 t1、e1 t3、e2 t4）。
每列的表（權重位置, Δt）：列 0 (0, 1)、(3, 2)、補 Δt 1；列 1 (2, 3)、補 1；列 2 (1, 3)、補 1；列 3 (0, 3)、(3, 1)、補 0。
- 浮點版：tau 2（每 ms 衰減成 0.5 倍），權重 0.6、0.2、0.3、0.8，v_th 0.5：
  列 0：0.6 fire、0.8 fire，最後 V 0。列 1：0.3，補的那欄衰減成 0.15。列 2：0.2 → 0.1。列 3：0.6 fire、0.8 fire，最後 0。
- 整數版：權重碼 6、2、3、8，門檻 5，f_a 4、衰減表 8、4、2（Δt 1、2、3），f_V 0、8 位元、round：
  列 0、3 一樣 fire 兩次；列 1：3，補的那欄 (8 × 3 + 8) >> 4 = 2；列 2：2 → (8 × 2 + 8) >> 4 = 1。
- 兩種的輸出都是：e0 讓神經元 0 fire，e1 讓 0、3 fire，e2 讓 3 fire → 時間 1、3、3、4，來源 0、0、3、3。
1. 浮點版：基準例子、chunk_size 4、記軌跡。
2. 整數版：基準例子、記軌跡。
3. 接在上一層後面：conv 的輸出事件流餵給 fc，增益乘進權重、梯度傳回 conv 的權重。
4. 檢查：權重形狀、量化參數跟層對不上、輸出 spike 數的容量跟會不會 fire 對不上、輸入型別。
5. JAX：jit、vmap 一批跟一筆一筆一樣。
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from salt.events import make_input_events
from salt.layers.conv import ConvConfig
from salt.layers.fc import FCConfig
from salt.layers.forward import float_forward, int_forward
from salt.quant_params import FixedRegister, QuantSpec, make_quant_params

WEIGHTS = [[0.6, 0.2, 0.3, 0.8]]
OUT_TIMES = [1, 3, 3, 4]
OUT_SOURCES = [0, 0, 3, 3]


def _conv(fires=True):
    neuron = dict(v_th=0.5, alpha=2.0) if fires else {}
    return ConvConfig(channels=1, kernel=2, stride=1, padding=0, tau=2.0, fires=fires, init_k=1.0,
                      **neuron).build((1, 3, 3))


def _events():
    return make_input_events([1, 3, 4, 0], [0, 4, 8, 0], 3, (1, 3, 3))


def _float(layer=None, weights=WEIGHTS, events=None, *, chunk_size=1, extra_steps=0, trace=False, out_spikes=6):
    return float_forward(_conv() if layer is None else layer, jnp.asarray(weights),
                         _events() if events is None else events, queue_columns=4, out_spikes=out_spikes,
                         extra_steps=extra_steps, chunk_size=chunk_size, trace=trace)


def _params(v_th=(5,), weight_codes=((6, 2, 3, 8),)):
    spec = QuantSpec(weight_bits=5, granularity="per_channel", clip_percentile=100.0, f_a=4, f_V=0,
                     round_mode="round", overflow_mode="wrap", register=FixedRegister(bits=8))
    return make_quant_params(spec, register_bits=8, weight_codes=np.asarray(weight_codes, dtype=np.int32),
                             scales=np.asarray([0.1] * len(weight_codes), dtype=np.float32),
                             decay_table=np.asarray([8, 4, 2], dtype=np.int32),
                             v_th=None if v_th is None else np.asarray(v_th, dtype=np.int32))


def _int(layer=None, params=None, events=None, *, trace=False, out_spikes=6):
    return int_forward(_conv() if layer is None else layer, _params() if params is None else params,
                       _events() if events is None else events, queue_columns=4, out_spikes=out_spikes, trace=trace)


def _ints(values) -> list:
    return np.asarray(values).tolist()


def _assert_base_out_events(output):
    n = int(output.out_events.n_real_events)
    assert n == 4
    assert _ints(output.out_events.times[:n]) == OUT_TIMES
    assert _ints(output.out_events.sources[:n]) == OUT_SOURCES


# ---------- 1. 浮點版 ----------

def test_float_example():
    output = _float()
    _assert_base_out_events(output)
    np.testing.assert_allclose(output.out_events.gains[:4], [1, 1, 1, 1])
    np.testing.assert_allclose(output.result.v_final, [0, 0.15, 0.1, 0], atol=1e-6)
    assert int(output.demand.queue_columns) == 3
    assert int(output.demand.out_spikes) == 4
    assert int(output.demand.extra_steps) == 0   # chunk_size 1 一定不用多掃
    assert output.step_times is None and output.step_is_real is None


def test_float_chunk_size_4():
    """chunk_size 4：列 0、3 最多 fire 2 次，要 2 + ⌈2 ÷ 4⌉ = 3 步，沒 fire 時 ⌈4 ÷ 4⌉ = 1 步，多掃次數的需求是 2。
    給 2 次就掃得完，fire 跟 chunk_size 1 一樣。"""
    output = _float(chunk_size=4, extra_steps=2)
    _assert_base_out_events(output)
    assert int(output.demand.extra_steps) == 2
    np.testing.assert_allclose(output.result.v_final, [0, 0.15, 0.1, 0], atol=1e-6)


def test_float_trace():
    """一欄一步，4 步。列 0：e0 t1、e1 t3 是真事件；列 1、2：e1 t3；列 3：e1 t3、e2 t4。補的那欄、空欄不是真事件。"""
    output = _float(trace=True)
    assert _ints(output.step_times) == [[1, 3, 0, 0], [3, 0, 0, 0], [3, 0, 0, 0], [3, 4, 0, 0]]
    assert _ints(output.step_is_real) == [[True, True, False, False], [True, False, False, False],
                                          [True, False, False, False], [True, True, False, False]]
    np.testing.assert_allclose(output.result.v_steps[1], [0.3, 0.15, 0.15, 0.15], atol=1e-6)
    _assert_base_out_events(output)


def test_float_layer_without_fire():
    """不 fire 的層：輸出 spike 數、多掃次數的容量都給 None，不交輸出事件流，需求量的這兩項也是 None。
    列 0 的 V：0.6 → 0.6 × 0.25 + 0.8 = 0.95 → 補的那欄 0.475。"""
    output = _float(layer=_conv(fires=False), out_spikes=None, extra_steps=None)
    assert output.out_events is None
    assert output.demand.out_spikes is None and output.demand.extra_steps is None
    assert int(output.demand.queue_columns) == 3
    np.testing.assert_allclose(output.result.v_final[0], 0.475, atol=1e-6)


# ---------- 2. 整數版 ----------

def test_int_example():
    output = _int()
    _assert_base_out_events(output)
    assert _ints(output.out_events.gains[:4]) == [1, 1, 1, 1]
    assert _ints(output.result.v_final) == [0, 2, 1, 0]
    assert int(output.demand.queue_columns) == 3
    assert int(output.demand.out_spikes) == 4
    assert output.demand.extra_steps is None


def test_int_layer_without_fire():
    """不 fire 的層：列 0 的暫存器 6 → (4 × 6 + 8) >> 4 = 2，+ 8 = 10 → 補的那欄 (8 × 10 + 8) >> 4 = 5。"""
    output = _int(layer=_conv(fires=False), params=_params(v_th=None), out_spikes=None)
    assert output.out_events is None
    assert output.demand.out_spikes is None and output.demand.extra_steps is None
    assert int(output.result.v_final[0]) == 5


def test_int_trace():
    output = _int(trace=True)
    assert _ints(output.step_times) == [[1, 3, 0, 0], [3, 0, 0, 0], [3, 0, 0, 0], [3, 4, 0, 0]]
    assert _ints(output.step_is_real[3]) == [True, True, False, False]
    assert _ints(output.result.v_steps[1]) == [3, 2, 2, 2]


# ---------- 3. 接在上一層後面 ----------

def _fc_after_conv(conv_weights, fc_weights):
    """conv（基準例子）→ fc（2 顆、不 fire、tau 2）。fc 收 conv 的輸出事件流。"""
    fc = FCConfig(neurons=2, tau=2.0, fires=False, init_k=1.0).build(_conv().output_shape)
    conv_output = _float(weights=conv_weights)
    return float_forward(fc, fc_weights, conv_output.out_events, queue_columns=None, out_spikes=None,
                         extra_steps=None, chunk_size=1)


def test_fc_after_conv():
    """fc 的輸入：時間 1、3、3、4，來源 0、0、3、3 → Δt 1、2、0、1。權重第 0 顆 [1, 0, 0, 2]、第 1 顆 [0.5, 0, 0, 0]：
    第 0 顆 1 → 0.25 + 1 = 1.25 → + 2 = 3.25 → 1.625 + 2 = 3.625；第 1 顆 0.5 → 0.625 → 0.625 → 0.3125。"""
    fc_weights = jnp.asarray([[1.0, 0.0, 0.0, 2.0], [0.5, 0.0, 0.0, 0.0]])
    output = _fc_after_conv(jnp.asarray(WEIGHTS), fc_weights)
    np.testing.assert_allclose(output.result.v_final, [3.625, 0.3125], atol=1e-6)
    assert output.demand.queue_columns is None
    assert output.out_events is None


def test_gradient_reaches_previous_layer():
    """fc 用 conv 的來源編號查權重，查表傳不回梯度；梯度靠 conv 輸出的增益（fire 強度）傳回 conv 的權重。
    conv 有 fire 的是權重位置 0、3 那兩格，它們的梯度不能是 0。"""
    fc_weights = jnp.asarray([[1.0, 0.0, 0.0, 2.0], [0.5, 0.0, 0.0, 0.0]])
    grad = jax.grad(lambda w: _fc_after_conv(w, fc_weights).result.v_final[0])(jnp.asarray(WEIGHTS))
    grad = np.asarray(grad)
    assert np.all(np.isfinite(grad))
    assert grad[0, 0] != 0 and grad[0, 3] != 0


# ---------- 4. 檢查 ----------

def test_float_weight_shape():
    with pytest.raises(ValueError, match=r"weights 的形狀要是 \(channel 數, 權重位置數\) \(1, 4\)"):
        _float(weights=[[0.6, 0.2, 0.3]])


def test_int_weight_codes_shape():
    with pytest.raises(ValueError, match=r"weight_codes 的形狀要是 \(channel 數, 權重位置數\) \(1, 4\)"):
        _int(params=_params(v_th=(5, 5), weight_codes=((6, 2, 3, 8), (1, 1, 1, 1))))


def test_firing_layer_needs_threshold():
    with pytest.raises(ValueError, match="這層會 fire，量化參數卻沒有門檻"):
        _int(params=_params(v_th=None))


def test_layer_without_fire_takes_no_threshold():
    with pytest.raises(ValueError, match="這層不 fire，量化參數卻有門檻"):
        _int(layer=_conv(fires=False), out_spikes=None)


def test_firing_layer_needs_out_spikes():
    with pytest.raises(ValueError, match="會 fire 的層要給輸出 spike 數的容量 out_spikes"):
        _float(out_spikes=None)
    with pytest.raises(ValueError, match="會 fire 的層要給輸出 spike 數的容量 out_spikes"):
        _int(out_spikes=None)


def test_layer_without_fire_takes_no_out_spikes():
    """不 fire 的層沒有輸出事件流，給了 out_spikes 就報錯；多掃次數由掃描檢查。"""
    with pytest.raises(ValueError, match="不 fire 的層沒有輸出事件流，out_spikes 要是 None，拿到 6"):
        _float(layer=_conv(fires=False), extra_steps=None)
    with pytest.raises(ValueError, match="不 fire 的層沒有輸出事件流，out_spikes 要是 None，拿到 6"):
        _int(layer=_conv(fires=False), params=_params(v_th=None))
    with pytest.raises(ValueError, match="不 fire 的層不用多掃，extra_steps 要是 None"):
        _float(layer=_conv(fires=False), out_spikes=None, extra_steps=0)


def test_int_needs_quant_params():
    with pytest.raises(TypeError, match="params 要是 QuantParams"):
        _int(params={"weight_codes": [[6, 2, 3, 8]]})


def test_events_type():
    with pytest.raises(TypeError, match="events 要是 InputEvents 或 EventStream"):
        _float(events=(jnp.asarray([1]), jnp.asarray([0]), 1))


def test_queue_columns_follow_layer():
    """conv 要給佇列容量、fc 不能給，由各層的建佇列檢查。"""
    with pytest.raises(ValueError, match="conv 層要給佇列容量"):
        float_forward(_conv(), jnp.asarray(WEIGHTS), _events(), queue_columns=None, out_spikes=4, extra_steps=0,
                      chunk_size=1)


# ---------- 5. JAX ----------

def _batch():
    return make_input_events([[1, 3, 4, 0], [2, 2, 6, 7]], [[0, 4, 8, 0], [4, 3, 1, 5]], [3, 4], (1, 3, 3))


def _one(batch, i):
    return make_input_events(batch.times[i], batch.sources[i], batch.n_real_events[i], (1, 3, 3))


def _assert_same_output(batched, i, one):
    for name in ("times", "sources", "gains", "n_real_events"):
        np.testing.assert_allclose(np.asarray(getattr(batched.out_events, name))[i],
                                   np.asarray(getattr(one.out_events, name)), atol=1e-6)
    np.testing.assert_allclose(np.asarray(batched.result.v_final)[i], np.asarray(one.result.v_final), atol=1e-6)
    assert int(batched.demand.out_spikes[i]) == int(one.demand.out_spikes)
    assert int(batched.demand.queue_columns[i]) == int(one.demand.queue_columns)


def test_float_jit_vmap():
    layer, weights, batch = _conv(), jnp.asarray(WEIGHTS), _batch()
    run = jax.jit(jax.vmap(lambda events: float_forward(layer, weights, events, queue_columns=4, out_spikes=6,
                                                        extra_steps=0, chunk_size=1), in_axes=0))
    batched = run(batch)
    for i in range(2):
        _assert_same_output(batched, i, _float(events=_one(batch, i)))


def test_int_jit_vmap():
    """量化參數整個傳進編譯過的函式，所有樣本共用同一份。"""
    layer, batch = _conv(), _batch()
    run = jax.jit(jax.vmap(lambda params, events: int_forward(layer, params, events, queue_columns=4, out_spikes=6),
                           in_axes=(None, 0)))
    batched = run(_params(), batch)
    for i in range(2):
        _assert_same_output(batched, i, _int(events=_one(batch, i)))
