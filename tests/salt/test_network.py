"""salt/network.py：網路。

基準例子：test_forward.py 的例子（輸入 1×3×3，conv kernel 2、stride 1、padding 0，輸出 1×2×2，事件 e0 t1、e1 t3、e2 t4）。
conv 會 fire 時，浮點版（權重 0.6、0.2、0.3、0.8）、整數版（權重碼 6、2、3、8，門檻 5）的輸出都是：
時間 1、3、3、4，來源 0、0、3、3，也就是神經元 0、3 各 fire 2 次。
1. 建網路：形狀一層一層往下算、接不上報錯、自動取名、名字重複、不 fire 的層只能是最後一層、解碼方式跟最後一層配不配、形狀表。
2. 初始權重。
3. 浮點版：conv 接 fc 的手算例子、跟一層一層呼叫一樣、頻率與群體解碼、記軌跡、梯度傳回 conv。
4. 整數版：conv 接 fc 的手算例子（暫存器值換回物理尺度）、conv 當最後一層時縮放倍率照 channel 排、頻率解碼。
5. 檢查：層名對不上、容量的型別跟範圍、chunk_sizes、輸入不是一批、某一層出錯時錯誤附上層名、整數版不讀多掃次數。
   hashable_chunk_sizes：chunk_sizes 換成能 hash 的 tuple，照傳進來的順序，None 照樣是 None。
6. JAX：jit、網路當固定參數時同一個網路只編譯一次、容量 dict 直接傳進 jit、一批跟一筆一筆一樣。
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from salt.decoders import MembraneRegression, Population, Rate
from salt.events import make_input_events
from salt.layers import forward as layer_forward
from salt.layers.conv import ConvConfig
from salt.layers.fc import FCConfig
from salt.network import LayerCapacity, Network, hashable_chunk_sizes
from salt.quant_params import FixedRegister, QuantSpec, make_quant_params

INPUT_SHAPE = (1, 3, 3)
CONV_WEIGHTS = [[0.6, 0.2, 0.3, 0.8]]
FC_WEIGHTS = [[1.0, 0.0, 0.0, 2.0], [0.5, 0.0, 0.0, 0.0]]
CONV_CAPACITY = LayerCapacity(queue_columns=4, out_spikes=6, extra_steps=0)   # 整數版不讀多掃次數
FC_CAPACITY = LayerCapacity(queue_columns=1, out_spikes=1, extra_steps=0)     # fc1 不 fire、沒有佇列容量：三項都不讀
CAPACITIES = {"conv1": CONV_CAPACITY, "fc1": FC_CAPACITY}
CHUNK_SIZES = {"conv1": 1, "fc1": 1}


def _conv(channels=1, fires=True, name=None):
    neuron = dict(v_th=0.5, alpha=2.0) if fires else {}
    return ConvConfig(channels=channels, kernel=2, stride=1, padding=0, tau=2.0, fires=fires, init_k=1.0, name=name,
                      **neuron)


def _fc(neurons=2, fires=False, name=None):
    neuron = dict(v_th=0.5, alpha=2.0) if fires else {}
    return FCConfig(neurons=neurons, tau=2.0, fires=fires, init_k=1.0, name=name, **neuron)


def _conv_fc():
    """conv（會 fire）→ fc（2 顆、不 fire），膜電位回歸。"""
    return Network(INPUT_SHAPE, [_conv(), _fc()], MembraneRegression())


def _weights():
    return {"conv1": jnp.asarray(CONV_WEIGHTS), "fc1": jnp.asarray(FC_WEIGHTS)}


def _events():
    """基準例子，筆數 1 的一批。"""
    return make_input_events([[1, 3, 4, 0]], [[0, 4, 8, 0]], [3], INPUT_SHAPE)


def _batch():
    return make_input_events([[1, 3, 4, 0], [2, 2, 6, 7]], [[0, 4, 8, 0], [4, 3, 1, 5]], [3, 4], INPUT_SHAPE)


def _one(batch, i):
    """一批裡的第 i 筆，一維。"""
    return make_input_events(batch.times[i], batch.sources[i], batch.n_real_events[i], INPUT_SHAPE)


def _float(network=None, weights=None, events=None, *, capacities=None, chunk_sizes=CHUNK_SIZES, trace=False):
    return (network or _conv_fc()).float_forward(
        _weights() if weights is None else weights, _events() if events is None else events,
        capacities=CAPACITIES if capacities is None else capacities, chunk_sizes=chunk_sizes, trace=trace)


def _spec(f_V=0, bits=8):
    return QuantSpec(weight_bits=5, granularity="per_channel", clip_percentile=100.0, f_a=4, f_V=f_V,
                     round_mode="round", overflow_mode="wrap", register=FixedRegister(bits=bits))


def _params(weight_codes, *, v_th=None, scales=None, f_V=0, bits=8):
    """f_a 4、衰減表 8、4、2（Δt 1、2、3）、round、wrap。"""
    n_channels = len(weight_codes)
    return make_quant_params(_spec(f_V, bits), register_bits=bits,
                             weight_codes=np.asarray(weight_codes, dtype=np.int32),
                             scales=np.asarray(scales or [0.1] * n_channels, dtype=np.float32),
                             decay_table=np.asarray([8, 4, 2], dtype=np.int32),
                             v_th=None if v_th is None else np.asarray(v_th, dtype=np.int32))


def _conv_params():
    """基準例子 conv 會 fire 的量化參數：權重碼 6、2、3、8，門檻 5，f_V 0、8 位元。"""
    return _params([[6, 2, 3, 8]], v_th=[5])


def _ints(values) -> list:
    return np.asarray(values).tolist()


# ---------- 1. 建網路 ----------

def _scale_net(**decoder_changes):
    """系統架構第 2 項的例子：輸入 2×34×34，conv 8、conv 16（kernel 3、stride 2、padding 1），fc out 10 顆不 fire。"""
    common = dict(tau=16.0, init_k=5.0)
    conv = dict(kernel=3, stride=2, padding=1, fires=True, v_th=1.0, alpha=2.0, **common)
    return Network((2, 34, 34), [ConvConfig(channels=8, **conv), ConvConfig(channels=16, **conv),
                                 FCConfig(name="out", neurons=10, fires=False, **common)],
                   decoder_changes.get("decoder", MembraneRegression()))


def test_shapes_follow_previous_layer():
    """conv1 輸出 8×17×17，conv2 自動知道輸入是 8 個 channel、17×17；fc 接在 conv2（16×9×9）後面，輸入有 1296 顆。"""
    network = _scale_net()
    assert [layer.input_shape for layer in network.layers] == [(2, 34, 34), (8, 17, 17), (16, 9, 9)]
    assert [layer.output_shape for layer in network.layers] == [(8, 17, 17), (16, 9, 9), (10,)]
    assert network.layers[2].weight_shape == (10, 1296)
    assert network.names == ("conv1", "conv2", "out")
    assert network.n_classes == 10


def test_layer_that_does_not_connect():
    """fc 的輸出是一維，接在後面的 conv 要 (channel, 高, 寬)，錯誤附上是哪一層。"""
    with pytest.raises(ValueError, match=r"conv 的輸入要是 \(channel, 高, 寬\)") as error:
        Network(INPUT_SHAPE, [_fc(fires=True), _conv()], MembraneRegression())
    assert "出錯的層：conv1" in error.value.__notes__


def test_layer_without_fire_must_be_last():
    """不 fire 的層沒有輸出事件流，後面的層會一直收到空的輸入，建的時候就擋。"""
    with pytest.raises(ValueError, match="不 fire 的層沒有輸出事件流，只能是最後一層；後面還接了 fc1") as error:
        Network(INPUT_SHAPE, [_conv(fires=False), _fc()], MembraneRegression())
    assert "出錯的層：conv1" in error.value.__notes__


@pytest.mark.parametrize("configs, names", [
    ([_conv(), _conv(), _fc()], ("conv1", "conv2", "fc1")),
    ([_conv(name="a"), _conv(), _fc(name="out")], ("a", "conv2", "out")),   # 編號是這個種類的第幾層，寫了名字的也算
])
def test_automatic_names(configs, names):
    assert Network(INPUT_SHAPE, configs, MembraneRegression()).names == names


@pytest.mark.parametrize("configs", [
    [_conv(name="conv2"), _conv(), _fc()],      # 寫的名字撞到自動取的
    [_conv(name="x"), _conv(name="x"), _fc()],
])
def test_duplicated_names(configs):
    with pytest.raises(ValueError, match=r"層的名字 \['(conv2|x)'\] 重複"):
        Network(INPUT_SHAPE, configs, MembraneRegression())


@pytest.mark.parametrize("input_shape, error, message", [
    ((), ValueError, "input_shape 至少要一維"),
    ((1, 0, 3), ValueError, "input_shape 的每一維 要 ≥ 1"),
    ((1, 3.0, 3), TypeError, "input_shape 的每一維 要是 int"),
])
def test_input_shape(input_shape, error, message):
    with pytest.raises(error, match=message):
        Network(input_shape, [_fc()], MembraneRegression())


def test_needs_layers():
    with pytest.raises(ValueError, match="layer_configs 至少要一層"):
        Network(INPUT_SHAPE, [], MembraneRegression())


def test_layer_config_type():
    with pytest.raises(TypeError, match=r"第 2 層的設定要是 \['ConvConfig', 'FCConfig'\] 其中一種"):
        Network(INPUT_SHAPE, [_conv(), {"type": "fc"}], MembraneRegression())


def test_decoder_type():
    with pytest.raises(TypeError, match=r"decoder 要是 \['MembraneRegression', 'Rate', 'Population'\] 其中一種"):
        Network(INPUT_SHAPE, [_fc()], "membrane_regression")


@pytest.mark.parametrize("last, decoder, message", [
    (_fc(fires=True), MembraneRegression(), "最後一層要不 fire，fc1 卻會 fire"),
    (_fc(fires=False), Rate(), "最後一層要會 fire，fc1 卻不 fire"),
    (_fc(neurons=10, fires=True), Population(group_size=3), "最後一層 fc1 的 10 顆分不成整組"),
])
def test_decoder_checked_when_built(last, decoder, message):
    """建網路的當下就檢查，不用另外呼叫。"""
    with pytest.raises(ValueError, match=message):
        Network(INPUT_SHAPE, [_conv(), last], decoder)


def test_population_n_classes():
    network = Network(INPUT_SHAPE, [_fc(neurons=50, fires=True)], Population(group_size=5))
    assert network.n_classes == 10


def test_summary():
    assert _scale_net().summary() == (
        "層     種類  輸入     輸出\n"
        "conv1  conv  2×34×34  8×17×17\n"
        "conv2  conv  8×17×17  16×9×9\n"
        "out    fc    16×9×9   10\n"
        "解碼：membrane_regression，10 類")


def test_summary_population():
    network = Network(INPUT_SHAPE, [_fc(neurons=50, fires=True, name="輸出")], Population(group_size=5))
    assert network.summary() == (
        "層    種類  輸入   輸出\n"     # 「輸出」兩個全形字佔 4 格，跟「種類」對齊
        "輸出  fc    1×3×3  50\n"
        "解碼：population（group_size 5），10 類")


def test_equal_networks():
    """網路是 jit 的固定參數：內容一樣的兩個要相等、hash 一樣，才會用同一份編譯結果。"""
    assert _conv_fc() == _conv_fc()
    assert hash(_conv_fc()) == hash(_conv_fc())
    assert _conv_fc() != Network(INPUT_SHAPE, [_conv(), _fc(neurons=3)], MembraneRegression())


# ---------- 2. 初始權重 ----------

def test_init_weights():
    """兩層 fc 形狀一樣，各用自己的 key，權重不同；同一把 key 再產生一次相同。"""
    network = Network((4,), [_fc(neurons=4, fires=True), _fc(neurons=4)], MembraneRegression())
    weights = network.init_weights(jax.random.key(0))
    assert list(weights) == ["fc1", "fc2"]
    assert weights["fc1"].shape == weights["fc2"].shape == (4, 4)
    assert not np.array_equal(weights["fc1"], weights["fc2"])
    again = network.init_weights(jax.random.key(0))
    np.testing.assert_array_equal(weights["fc1"], again["fc1"])


# ---------- 3. 浮點版 ----------

def test_float_example():
    """fc 收 conv 的輸出：時間 1、3、3、4，來源 0、0、3、3 → Δt 1、2、0、1，tau 2（每 ms 衰減成 0.5 倍）。
    第 0 顆權重 [1, 0, 0, 2]：1 → 0.25 + 1 = 1.25 → + 2 = 3.25 → 1.625 + 2 = 3.625。
    第 1 顆權重 [0.5, 0, 0, 0]：0.5 → 0.625 → 0.625 → 0.3125。膜電位回歸的分數就是這兩個 V。"""
    output = _float()
    np.testing.assert_allclose(output.scores, [[3.625, 0.3125]], atol=1e-6)
    assert output.scores.dtype == jnp.float32
    conv = output.layers["conv1"]
    assert int(conv.out_events.n_real_events[0]) == 4
    assert _ints(conv.out_events.times[0, :4]) == [1, 3, 3, 4]
    assert _ints(conv.out_events.sources[0, :4]) == [0, 0, 3, 3]
    assert int(conv.demand.queue_columns[0]) == 3
    fc = output.layers["fc1"]
    assert fc.out_events is None
    assert fc.demand.queue_columns is None and fc.demand.out_spikes is None and fc.demand.extra_steps is None


def test_float_same_as_layer_by_layer():
    """網路跑一批，跟一筆一筆、一層一層呼叫 forward 的結果一樣。"""
    network, weights, batch = _conv_fc(), _weights(), _batch()
    output = _float(network, weights, batch)
    for i in range(2):
        conv = layer_forward.float_forward(network.layers[0], weights["conv1"], _one(batch, i), queue_columns=4,
                                           out_spikes=6, extra_steps=0, chunk_size=1)
        fc = layer_forward.float_forward(network.layers[1], weights["fc1"], conv.out_events, queue_columns=1,
                                         out_spikes=1, extra_steps=0, chunk_size=1)
        for field in ("times", "sources", "gains", "n_real_events"):
            np.testing.assert_allclose(np.asarray(getattr(output.layers["conv1"].out_events, field))[i],
                                       np.asarray(getattr(conv.out_events, field)), atol=1e-6)
        assert int(output.layers["conv1"].demand.out_spikes[i]) == int(conv.demand.out_spikes)
        for name, expected in (("conv1", conv), ("fc1", fc)):
            np.testing.assert_allclose(np.asarray(output.layers[name].result.v_final)[i], expected.result.v_final,
                                       atol=1e-6)
        np.testing.assert_allclose(np.asarray(output.scores)[i], fc.result.v_final, atol=1e-6)


def _conv_only(decoder):
    """只有一層 conv（會 fire），基準例子神經元 0、3 各 fire 2 次。"""
    return Network(INPUT_SHAPE, [_conv()], decoder)


def test_float_rate():
    """頻率：每顆每一步強度加總的總和，forward 時就是 fire 次數 [2, 0, 0, 2]；同分預測取編號小的。"""
    output = _float(_conv_only(Rate()), {"conv1": jnp.asarray(CONV_WEIGHTS)}, capacities={"conv1": CONV_CAPACITY},
                    chunk_sizes={"conv1": 1})
    np.testing.assert_allclose(output.scores, [[2, 0, 0, 2]])


def test_float_population():
    """群體：每 2 顆一組，[2 + 0, 0 + 2] = [2, 2]。"""
    output = _float(_conv_only(Population(group_size=2)), {"conv1": jnp.asarray(CONV_WEIGHTS)},
                    capacities={"conv1": CONV_CAPACITY}, chunk_sizes={"conv1": 1})
    np.testing.assert_allclose(output.scores, [[2, 2]])


def test_float_trace():
    """記軌跡時 chunk_sizes 可以不給（一律 1）；每層多交每一步的 V 跟時間（同 test_forward.py 的記軌跡）。"""
    output = _float(chunk_sizes=None, trace=True)
    conv = output.layers["conv1"]
    assert _ints(conv.step_times[0]) == [[1, 3, 0, 0], [3, 0, 0, 0], [3, 0, 0, 0], [3, 4, 0, 0]]
    np.testing.assert_allclose(conv.result.v_steps[0, 1], [0.3, 0.15, 0.15, 0.15], atol=1e-6)
    assert output.layers["fc1"].step_times is not None
    np.testing.assert_allclose(output.scores, [[3.625, 0.3125]], atol=1e-6)


def test_gradient_reaches_first_layer():
    """loss 對權重求梯度：fc 用 conv 的來源編號查權重，梯度靠增益傳回 conv。conv 有 fire 的是權重位置 0、3。"""
    def loss(weights):
        return -jax.nn.log_softmax(_float(weights=weights).scores)[0, 1]

    grads = jax.grad(loss)(_weights())
    assert set(grads) == {"conv1", "fc1"}
    conv_grad = np.asarray(grads["conv1"])
    assert np.all(np.isfinite(conv_grad))
    assert conv_grad[0, 0] != 0 and conv_grad[0, 3] != 0


# ---------- 4. 整數版 ----------

def _int(network=None, params=None, events=None, *, capacities=None, trace=False):
    if params is None:
        params = {"conv1": _conv_params(),
                  "fc1": _params([[1, 0, 0, 2], [3, 0, 0, 0]], scales=[0.25, 0.1], f_V=1, bits=10)}
    return (network or _conv_fc()).int_forward(params, _events() if events is None else events,
                                               capacities=CAPACITIES if capacities is None else capacities,
                                               trace=trace)


def test_int_example():
    """fc 收 conv 的輸出（Δt 1、2、0、1），f_V 1：加的是權重碼 × 2。衰減碼 Δt 0 是 16、1 是 8、2 是 4，
    D = (A × V + 8) >> 4。
    第 0 顆權重碼 [1, 0, 0, 2]：0 + 2 = 2 → (4 × 2 + 8) >> 4 = 1，+ 2 = 3 → (16 × 3 + 8) >> 4 = 3，+ 4 = 7
    → (8 × 7 + 8) >> 4 = 4，+ 4 = 8。
    第 1 顆權重碼 [3, 0, 0, 0]：6 → (4 × 6 + 8) >> 4 = 2，+ 6 = 8 → (16 × 8 + 8) >> 4 = 8 → (8 × 8 + 8) >> 4 = 4。
    暫存器 [8, 4] 換回物理尺度：× 2^(−1) × 縮放倍率 [0.25, 0.1] = [1.0, 0.2]。"""
    output = _int()
    assert _ints(output.layers["fc1"].result.v_final) == [[8, 4]]
    np.testing.assert_allclose(output.scores, [[1.0, 0.2]], atol=1e-6)
    assert output.scores.dtype == jnp.float32
    assert _ints(output.layers["conv1"].out_events.sources[0, :4]) == [0, 0, 3, 3]
    assert output.layers["conv1"].demand.extra_steps is None


def test_int_scales_follow_channel():
    """conv（2 個 channel、不 fire）當最後一層：神經元 = channel × 4 + 位置，前 4 顆用 channel 0 的縮放倍率。
    f_V 1，權重碼 channel 0 [6, 2, 3, 8]、channel 1 [1, 1, 1, 1]。每列（權重位置, Δt）見檔頭，補的那欄 Δt 1、1、1、0：
    channel 0：列 0 12 → (4 × 12 + 8) >> 4 = 3，+ 16 = 19 → (8 × 19 + 8) >> 4 = 10；列 1 6 → 3；列 2 4 → 2；
    列 3 12 → (8 × 12 + 8) >> 4 = 6，+ 16 = 22 → (16 × 22 + 8) >> 4 = 22。
    channel 1：列 0 2 → 1 + 2 = 3 → 2；列 1、2 2 → 1；列 3 2 → 1 + 2 = 3 → 3。
    換回物理尺度：× 0.5 × 縮放倍率，channel 0 是 0.5、channel 1 是 0.25。"""
    network = Network(INPUT_SHAPE, [_conv(channels=2, fires=False)], MembraneRegression())
    params = {"conv1": _params([[6, 2, 3, 8], [1, 1, 1, 1]], scales=[0.5, 0.25], f_V=1, bits=10)}
    capacity = LayerCapacity(queue_columns=4, out_spikes=1, extra_steps=0)   # 不 fire 的 conv 只讀佇列容量
    output = _int(network, params, capacities={"conv1": capacity})
    assert _ints(output.layers["conv1"].result.v_final) == [[10, 3, 2, 22, 2, 1, 1, 3]]
    np.testing.assert_allclose(output.scores, [[2.5, 0.75, 0.5, 5.5, 0.25, 0.125, 0.125, 0.375]], atol=1e-6)
    assert network.n_classes == 8


def test_int_rate():
    """整數版沒有 fire 強度，頻率解碼用 fire 次數 [2, 0, 0, 2]。"""
    output = _int(_conv_only(Rate()), {"conv1": _conv_params()}, capacities={"conv1": CONV_CAPACITY})
    np.testing.assert_allclose(output.scores, [[2, 0, 0, 2]])


def test_int_trace():
    output = _int(trace=True)
    assert _ints(output.layers["conv1"].step_times[0, 3]) == [3, 4, 0, 0]
    assert output.layers["fc1"].result.v_steps is not None


# ---------- 5. 檢查 ----------

@pytest.mark.parametrize("weights, message", [
    ({"conv1": jnp.asarray(CONV_WEIGHTS)}, r"少了 \['fc1'\]、多了 \[\]"),
    ({**_weights(), "fc2": jnp.zeros((2, 4))}, r"少了 \[\]、多了 \['fc2'\]"),
])
def test_weight_layer_names(weights, message):
    with pytest.raises(ValueError, match=r"weights 的層名要剛好是 \['conv1', 'fc1'\]，" + message):
        _float(weights=weights)


def test_weights_must_be_dict():
    with pytest.raises(TypeError, match="weights 要是「層名 → 值」的 dict"):
        _float(weights=(jnp.asarray(CONV_WEIGHTS), jnp.asarray(FC_WEIGHTS)))


def test_params_layer_names():
    with pytest.raises(ValueError, match=r"params 的層名要剛好是 \['conv1', 'fc1'\]"):
        _int(params={"conv1": _conv_params()})


def test_capacity_type():
    with pytest.raises(TypeError, match="capacities\\['fc1'\\] 要是 LayerCapacity"):
        _float(capacities={"conv1": CONV_CAPACITY, "fc1": {"out_spikes": 4}})


@pytest.mark.parametrize("fields, error, message", [
    (dict(queue_columns=0, out_spikes=4, extra_steps=0), ValueError, "queue_columns 要 ≥ 1"),
    (dict(queue_columns=4, out_spikes=0, extra_steps=0), ValueError, "out_spikes 要 ≥ 1"),
    (dict(queue_columns=4, out_spikes=4, extra_steps=-1), ValueError, "extra_steps 要 ≥ 0"),
    (dict(queue_columns=4, out_spikes=True, extra_steps=0), TypeError, "out_spikes 要是 int"),
    (dict(queue_columns=None, out_spikes=4, extra_steps=0), TypeError, "queue_columns 要是 int"),   # 每層一律三個數
])
def test_layer_capacity_fields(fields, error, message):
    with pytest.raises(error, match=message):
        LayerCapacity(**fields)


def test_chunk_sizes_required_without_trace():
    with pytest.raises(ValueError, match="浮點版要給 chunk_sizes"):
        _float(chunk_sizes=None)


def test_chunk_sizes_values():
    with pytest.raises(ValueError, match=r"chunk_sizes\['fc1'\] 要 ≥ 1"):
        _float(chunk_sizes={"conv1": 1, "fc1": 0})


def test_trace_rejects_other_chunk_size():
    """記軌跡時給了不是 1 的 chunk_size，由掃描報錯，不默默改成 1。"""
    with pytest.raises(ValueError, match="記軌跡時 chunk_size 要是 1") as error:
        _float(chunk_sizes={"conv1": 2, "fc1": 1}, trace=True)
    assert "出錯的層：conv1" in error.value.__notes__


def test_events_must_be_batch():
    with pytest.raises(ValueError, match=r"一次跑一批：時間、來源編號要是 \(筆數, 長度\)，拿到形狀 \(4,\)"):
        _float(events=_one(_batch(), 0))


def test_events_type():
    with pytest.raises(TypeError, match="events 要是 InputEvents"):
        _float(events=_events().times)


def test_layer_error_names_layer():
    """層的錯誤訊息只講欄位，網路在錯誤附上是哪一層。"""
    with pytest.raises(ValueError, match="weights 的形狀要是") as error:
        _float(weights={"conv1": jnp.asarray(CONV_WEIGHTS), "fc1": jnp.zeros((2, 3))})
    assert "出錯的層：fc1" in error.value.__notes__   # 穿過 vmap 時 JAX 另外附一則自己的說明


def test_int_ignores_extra_steps():
    """整數版一欄一步，不讀多掃次數：給 0、給 7 結果一樣。"""
    more = {"conv1": LayerCapacity(queue_columns=4, out_spikes=6, extra_steps=7), "fc1": FC_CAPACITY}
    np.testing.assert_array_equal(_int(capacities=more).scores, _int().scores)


def test_hashable_chunk_sizes():
    """換成 (層名, 值) 的 tuple、照傳進來的順序，能 hash；轉回 dict 跟原本一樣。None 照樣是 None。"""
    chunk_sizes = {"conv1": 4, "fc1": 1024}
    key = hashable_chunk_sizes(chunk_sizes)
    assert key == (("conv1", 4), ("fc1", 1024))
    assert hash(key) == hash((("conv1", 4), ("fc1", 1024)))
    assert dict(key) == chunk_sizes
    assert hashable_chunk_sizes(None) is None


def test_hashable_chunk_sizes_type():
    with pytest.raises(TypeError, match="chunk_sizes 要是「層名 → 值」的 dict，拿到 list"):
        hashable_chunk_sizes([4, 1024])


# ---------- 6. JAX ----------

def test_jit_same_as_eager():
    network = _conv_fc()
    run = jax.jit(lambda weights, events: network.float_forward(weights, events, capacities=CAPACITIES,
                                                                chunk_sizes=CHUNK_SIZES).scores)
    np.testing.assert_allclose(run(_weights(), _batch()), _float(events=_batch()).scores, atol=1e-6)


def test_network_as_static_argument_compiles_once():
    """網路當 jit 的固定參數：內容一樣的另一個網路、換權重都不重新編譯。"""
    traces = []

    @partial(jax.jit, static_argnums=0)
    def run(network, weights, events):
        traces.append(network)
        return network.float_forward(weights, events, capacities=CAPACITIES, chunk_sizes=CHUNK_SIZES).scores

    run(_conv_fc(), _weights(), _batch())
    run(_conv_fc(), {"conv1": jnp.asarray([[0.1, 0.9, 0.3, 0.2]]), "fc1": jnp.asarray(FC_WEIGHTS)}, _batch())
    assert len(traces) == 1


def test_capacities_as_jit_argument():
    """容量的欄位是 static：「層名 → LayerCapacity」的 dict 直接當一般參數傳進 jit，
    內容一樣的另一個 dict 沿用同一份編譯結果，conv1 的佇列欄數換成 5 才重新編譯。"""
    network = _conv_fc()
    traces = []

    @jax.jit
    def run(weights, events, capacities):
        traces.append(capacities["conv1"].queue_columns)
        return network.float_forward(weights, events, capacities=capacities, chunk_sizes=CHUNK_SIZES).scores

    larger = {"conv1": LayerCapacity(queue_columns=5, out_spikes=6, extra_steps=0), "fc1": FC_CAPACITY}
    first = run(_weights(), _batch(), CAPACITIES)
    run(_weights(), _batch(), dict(CAPACITIES))
    second = run(_weights(), _batch(), larger)
    assert traces == [4, 5]
    np.testing.assert_array_equal(first, second)   # 兩組都放得下，結果一樣


def test_int_jit_batch_same_as_one_by_one():
    """量化參數整個傳進編譯過的函式；一批 2 筆跟各自當筆數 1 的一批跑一樣。"""
    network = _conv_fc()
    params = {"conv1": _conv_params(), "fc1": _params([[1, 0, 0, 2], [3, 0, 0, 0]], scales=[0.25, 0.1], f_V=1, bits=10)}
    run = jax.jit(lambda params, events: network.int_forward(params, events, capacities=CAPACITIES))
    batch = _batch()
    batched = run(params, batch)
    for i in range(2):
        one = run(params, make_input_events(batch.times[i:i + 1], batch.sources[i:i + 1],
                                            batch.n_real_events[i:i + 1], INPUT_SHAPE))
        np.testing.assert_allclose(np.asarray(batched.scores)[i], np.asarray(one.scores)[0], atol=1e-6)
        assert _ints(batched.layers["conv1"].out_events.sources[i]) == _ints(one.layers["conv1"].out_events.sources[0])
