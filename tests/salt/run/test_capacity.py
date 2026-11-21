"""salt/run/capacity.py：容量處理。

基準例子同 test_network.py：輸入 1×3×3，conv（kernel 2、stride 1、padding 0，會 fire）接 fc（2 顆、不 fire）。
1. 起始容量：每層都是 (1, 1, 0)；續練帶回來的值層名要對得上。
2. update：放得下回 True 並記最大需求；放不下時放大到 ⌈需求 × 1.5⌉、寫 log、回 False，那次的需求不記。
3. end_epoch：⌈這個 epoch 的最大需求 × 1.5⌉ 比容量的一半還小才縮到它；需求沒變時不縮（不會縮了又放大）；
   只看上次 end_epoch 之後放得下的批；不低於最小的合法值。
4. max_demands：一批 forward 的結果取每項最大的需求量，用不到的項目照樣是 None。
5. 前提：同一批資料用兩組都放得下的容量跑，結果逐位元相同：forward（分數、每層最後的 V、fire、輸出事件流），
   跟梯度（在 CPU 上比，見那支測試）。
"""
import logging

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from salt.decoders import MembraneRegression, Rate
from salt.events import make_input_events
from salt.layers.conv import ConvConfig
from salt.layers.fc import FCConfig
from salt.layers.forward import LayerDemand
from salt.network import LayerCapacity, Network
from salt.run.capacity import CapacityHandler, max_demands

INPUT_SHAPE = (1, 3, 3)


def _conv(fires=True, name=None):
    neuron = dict(v_th=0.5, alpha=2.0) if fires else {}
    return ConvConfig(channels=1, kernel=2, stride=1, padding=0, tau=2.0, fires=fires, init_k=1.0, name=name,
                      **neuron)


def _fc(fires=False):
    neuron = dict(v_th=0.5, alpha=2.0) if fires else {}
    return FCConfig(neurons=2, tau=2.0, fires=fires, init_k=1.0, **neuron)


def _conv_fc():
    return Network(INPUT_SHAPE, [_conv(), _fc()], MembraneRegression())


MINIMUM = LayerCapacity(queue_columns=1, out_spikes=1, extra_steps=0)


def _capacity(queue_columns, out_spikes, extra_steps):
    return LayerCapacity(queue_columns=queue_columns, out_spikes=out_spikes, extra_steps=extra_steps)


def _values(demand: LayerDemand | None):
    """LayerDemand 沒有定義相等，取出三個欄位來比；None 照樣是 None。"""
    return None if demand is None else (demand.queue_columns, demand.out_spikes, demand.extra_steps)


# ---------- 1. 起始容量 ----------

@pytest.mark.parametrize("network", [
    _conv_fc(),
    Network(INPUT_SHAPE, [_conv(), _fc(fires=True)], Rate()),
    Network(INPUT_SHAPE, [_conv(fires=False)], MembraneRegression()),
])
def test_initial_capacities(network):
    """不分層的種類、會不會 fire，每層都從各項最小的合法值 (1, 1, 0) 開始。"""
    handler = CapacityHandler(network)
    assert handler.capacities == {name: MINIMUM for name in network.names}
    assert list(handler.capacities) == list(network.names)


def test_initial_from_checkpoint():
    """續練時用 checkpoint 帶回來的值，照層的順序交出。"""
    initial = {"fc1": MINIMUM, "conv1": _capacity(185, 3864, 4)}
    handler = CapacityHandler(_conv_fc(), initial)
    assert handler.capacities == initial
    assert list(handler.capacities) == ["conv1", "fc1"]


def test_capacities_is_a_copy():
    handler = CapacityHandler(_conv_fc())
    handler.capacities["conv1"] = _capacity(99, 99, 99)
    assert handler.capacities["conv1"] == MINIMUM


@pytest.mark.parametrize("initial, error, message", [
    ({"conv1": _capacity(4, 6, 0)}, ValueError, r"initial 的層名要剛好是 \['conv1', 'fc1'\]，少了 \['fc1'\]、多了 \[\]"),
    ({"conv1": _capacity(4, 6, 0), "fc1": MINIMUM, "fc2": MINIMUM}, ValueError, r"多了 \['fc2'\]"),
    ({"conv1": {"queue_columns": 4}, "fc1": MINIMUM}, TypeError, r"initial\['conv1'\] 要是 LayerCapacity"),
    ([("conv1", _capacity(4, 6, 0))], TypeError, "initial 要是「層名 → LayerCapacity」的 dict"),
])
def test_initial_must_match_network(initial, error, message):
    with pytest.raises(error, match=message):
        CapacityHandler(_conv_fc(), initial)


def test_network_type():
    with pytest.raises(TypeError, match="network 要是 Network"):
        CapacityHandler([_conv(), _fc()])


# ---------- 2. update ----------

def _demands(queue_columns, out_spikes, extra_steps):
    """conv1 三項都有需求量；fc1 不 fire、沒有佇列容量，三項都是 None。"""
    return {"conv1": LayerDemand(queue_columns=queue_columns, out_spikes=out_spikes, extra_steps=extra_steps),
            "fc1": LayerDemand(queue_columns=None, out_spikes=None, extra_steps=None)}


def _handler(queue_columns=185, out_spikes=3864, extra_steps=4):
    return CapacityHandler(_conv_fc(), {"conv1": _capacity(queue_columns, out_spikes, extra_steps), "fc1": MINIMUM})


def test_fits():
    """需求等於容量也放得下；記下最大需求，容量不變。fc1 沒有需求量，容量一直是起始值。"""
    handler = _handler()
    assert handler.update(_demands(185, 2000, 1))
    assert handler.update(_demands(120, 3864, 4))
    assert handler.capacities == {"conv1": _capacity(185, 3864, 4), "fc1": MINIMUM}
    status = handler.status()["conv1"]
    assert _values(status.max_demand) == (185, 3864, 4)
    assert status.n_grown == 0
    assert _values(handler.status()["fc1"].max_demand) == (None, None, None)


def test_grows_to_demand_times_1_5(caplog):
    """系統架構第 5 項的例子：佇列容量 185，需求 191，放大到 ⌈191 × 1.5⌉ = 287；其他項不變，寫進 log。"""
    handler = _handler()
    with caplog.at_level(logging.INFO, logger="salt.run.capacity"):
        assert not handler.update(_demands(191, 2000, 1))
    assert handler.capacities["conv1"] == _capacity(287, 3864, 4)
    assert caplog.messages == ["容量放大：conv1 佇列欄數 185 → 287（需求 191）"]


def test_grow_several_items_counts_once():
    """同一批好幾項放不下：每項各自放大，算放大一次；放不下那次的需求不記。"""
    handler = _handler()
    assert not handler.update(_demands(191, 5000, 7))
    assert handler.capacities["conv1"] == _capacity(287, 7500, 11)   # ⌈7 × 1.5⌉ = 11
    status = handler.status()["conv1"]
    assert status.n_grown == 1
    assert status.max_demand is None
    assert handler.update(_demands(191, 5000, 7))   # 用放大後的容量重跑，放得下
    assert _values(handler.status()["conv1"].max_demand) == (191, 5000, 7)


def test_grow_from_zero_extra_steps():
    """多掃次數起始是 0，需求 1 時放大到 ⌈1 × 1.5⌉ = 2。"""
    handler = CapacityHandler(_conv_fc())
    assert not handler.update(_demands(3, 4, 1))
    assert handler.capacities["conv1"] == _capacity(5, 6, 2)


# ---------- 3. end_epoch ----------

def test_no_shrink_when_demand_unchanged():
    """放大到 ⌈需求 × 1.5⌉ 之後，同樣的需求在 epoch 結束時算出的也是同一個值，不縮；跑幾個 epoch 都一樣。"""
    handler = CapacityHandler(_conv_fc())
    assert not handler.update(_demands(191, 2000, 3))
    grown = handler.capacities
    assert grown["conv1"] == _capacity(287, 3000, 5)
    for _ in range(3):
        assert handler.update(_demands(191, 2000, 3))
        handler.end_epoch()
        assert handler.capacities == grown
    assert handler.status()["conv1"].n_shrunk == 0


def test_shrink_to_demand_times_1_5(caplog):
    """輸出 spike 數容量 4250，這個 epoch 最大需求 1402：⌈1402 × 1.5⌉ = 2103 比 4250 的一半 2125 小，縮到 2103。
    佇列欄數 ⌈191 × 1.5⌉ = 287、多掃次數 ⌈60 × 1.5⌉ = 90 都不比一半小，不動。寫進 log。"""
    handler = _handler(queue_columns=287, out_spikes=4250, extra_steps=99)
    assert handler.update(_demands(150, 1402, 41))
    assert handler.update(_demands(191, 1100, 60))
    with caplog.at_level(logging.INFO, logger="salt.run.capacity"):
        handler.end_epoch()
    assert handler.capacities == {"conv1": _capacity(287, 2103, 99), "fc1": MINIMUM}
    assert caplog.messages == ["容量縮小：conv1 輸出 spike 數 4250 → 2103（這個 epoch 最大需求 1402）"]
    assert handler.status()["conv1"].n_shrunk == 1


@pytest.mark.parametrize("epoch_max, expected", [
    (1416, 2124),   # ⌈1416 × 1.5⌉ = 2124 < 2125：縮
    (1417, 4250),   # ⌈1417 × 1.5⌉ = 2126 ≥ 2125：不縮
])
def test_shrink_threshold(epoch_max, expected):
    handler = _handler(queue_columns=287, out_spikes=4250, extra_steps=99)
    assert handler.update(_demands(191, epoch_max, 60))
    handler.end_epoch()
    assert handler.capacities["conv1"].out_spikes == expected


def test_shrink_several_items_counts_once():
    handler = _handler(queue_columns=600, out_spikes=4250, extra_steps=99)
    assert handler.update(_demands(191, 1402, 20))
    handler.end_epoch()
    assert handler.capacities["conv1"] == _capacity(287, 2103, 30)
    assert handler.status()["conv1"].n_shrunk == 1


def test_epoch_max_is_per_epoch():
    """只看上次 end_epoch 之後的批：第 1 個 epoch 最大需求 4000 不縮；第 2 個 epoch 掉到 1402 就縮，
    不被第 1 個 epoch 的 4000 擋住。唯讀查詢的最大需求照樣是從頭算的 4000。"""
    handler = _handler(queue_columns=287, out_spikes=4250, extra_steps=99)
    assert handler.update(_demands(191, 4000, 60))
    handler.end_epoch()
    assert handler.capacities["conv1"].out_spikes == 4250
    assert handler.update(_demands(191, 1402, 60))
    handler.end_epoch()
    assert handler.capacities["conv1"].out_spikes == 2103
    assert _values(handler.status()["conv1"].max_demand) == (191, 4000, 60)


def test_overflowed_batch_not_counted():
    """放不下那次的需求不算進這個 epoch 的最大需求：5000 放不下、放大到 7500；之後放得下的最大是 1000，
    ⌈1000 × 1.5⌉ = 1500 比 3750 小，縮到 1500。要是 5000 也算，就不會縮。"""
    handler = _handler(queue_columns=287, out_spikes=4250, extra_steps=99)
    assert not handler.update(_demands(191, 5000, 60))
    assert handler.capacities["conv1"].out_spikes == 7500
    assert handler.update(_demands(191, 1000, 60))
    handler.end_epoch()
    assert handler.capacities["conv1"].out_spikes == 1500


def test_no_batches_no_change():
    """這個 epoch 沒有放得下的批就不動；fc1 沒有需求量的項目一直是起始值。"""
    handler = _handler(queue_columns=287, out_spikes=4250, extra_steps=99)
    handler.end_epoch()
    assert handler.capacities == {"conv1": _capacity(287, 4250, 99), "fc1": MINIMUM}
    assert handler.status()["conv1"].n_shrunk == 0


def test_shrink_not_below_minimum():
    """這個 epoch 都沒 fire：輸出 spike 數 ⌈0 × 1.5⌉ = 0 低於最小的合法值，縮到 1；多掃次數縮到 0。"""
    handler = _handler(queue_columns=287, out_spikes=4250, extra_steps=99)
    assert handler.update(_demands(191, 0, 0))
    handler.end_epoch()
    assert handler.capacities["conv1"] == _capacity(287, 1, 0)


# ---------- 4. max_demands ----------

def test_max_demands():
    """兩筆：第 0 筆最擠的位置 2 筆事件、第 1 筆 3 筆，佇列需求取大的 3 + 1 = 4；fc1 不 fire、沒有佇列，沒有項目。"""
    network = _conv_fc()
    events = make_input_events([[1, 3, 4, 0], [2, 2, 6, 7]], [[0, 4, 8, 0], [4, 3, 1, 5]], [3, 4], INPUT_SHAPE)
    weights = {"conv1": jnp.asarray([[0.6, 0.2, 0.3, 0.8]]), "fc1": jnp.asarray([[1.0, 0.0, 0.0, 2.0],
                                                                                 [0.5, 0.0, 0.0, 0.0]])}
    capacities = {"conv1": _capacity(5, 8, 0), "fc1": MINIMUM}
    output = network.float_forward(weights, events, capacities=capacities, chunk_sizes={"conv1": 1, "fc1": 1})
    demands = jax.device_get(jax.jit(max_demands)(output))
    fired_per_sample = np.asarray(output.layers["conv1"].demand.out_spikes)
    assert _values(demands["conv1"]) == (4, fired_per_sample.max(), 0)
    assert _values(demands["fc1"]) == (None, None, None)
    assert fired_per_sample[0] == 4   # test_network.py 的基準例子：神經元 0、3 各 fire 2 次


# ---------- 5. 前提：兩組都放得下的容量，結果逐位元相同 ----------

RANDOM_INPUT = (2, 6, 6)
RANDOM_CHUNK_SIZES = {"conv1": 2, "conv2": 3, "out": 4}   # chunk_size > 1：多掃次數、一步拿好幾欄都會用到


def _random_network():
    """conv 3 → conv 4（kernel 3、stride 1、padding 1，都會 fire）→ fc out 3 顆不 fire，膜電位回歸。"""
    conv = dict(kernel=3, stride=1, padding=1, tau=4.0, fires=True, v_th=0.4, alpha=2.0, init_k=3.0)
    return Network(RANDOM_INPUT, [ConvConfig(channels=3, **conv), ConvConfig(channels=4, **conv),
                                  FCConfig(name="out", neurons=3, tau=4.0, fires=False, init_k=3.0)],
                   MembraneRegression())


RANDOM_NETWORK = _random_network()
RANDOM_LABELS = jnp.asarray([0, 1, 2, 1])


def _random_events(n_samples=4, length=40, seed=0):
    rng = np.random.default_rng(seed)
    times = np.sort(rng.integers(0, 60, size=(n_samples, length)), axis=1)
    sources = rng.integers(0, int(np.prod(RANDOM_INPUT)), size=(n_samples, length))
    n_real = rng.integers(length // 2, length + 1, size=n_samples)
    return make_input_events(times, sources, n_real, RANDOM_INPUT)


@jax.jit
def _random_forward(weights, events, capacities):
    """包 jit：每組容量編譯一次，不用逐個運算執行。"""
    return RANDOM_NETWORK.float_forward(weights, events, capacities=capacities, chunk_sizes=RANDOM_CHUNK_SIZES)


@jax.jit
def _random_grads(weights, events, capacities):
    """loss 對權重的梯度，loss 同 train step：分數跟標籤的 cross entropy 平均。"""
    def loss(weights):
        scores = _random_forward(weights, events, capacities).scores
        return optax.softmax_cross_entropy_with_integer_labels(scores, RANDOM_LABELS).mean()
    return jax.grad(loss)(weights)


def _batch_demands(weights, events, capacities):
    return jax.device_get(max_demands(_random_forward(weights, events, capacities)))


def _tight_capacities(weights, events):
    """剛好放得下的容量：先用很大的容量量佇列欄數、輸出 spike 數，再用這兩項量多掃次數
    （多掃次數的上界跟佇列有幾欄有關，要在最後的欄數下量）。"""
    convs = ("conv1", "conv2")
    loose = {"conv1": _capacity(200, 2000, 200), "conv2": _capacity(200, 2000, 200), "out": MINIMUM}
    demands = _batch_demands(weights, events, loose)
    tight = {name: _capacity(int(demands[name].queue_columns), max(int(demands[name].out_spikes), 1), 200)
             for name in convs}
    demands = _batch_demands(weights, events, {**tight, "out": MINIMUM})
    return {**{name: _capacity(tight[name].queue_columns, tight[name].out_spikes, int(demands[name].extra_steps))
               for name in convs},
            "out": MINIMUM}


def _scaled(capacities, factor, plus):
    return {name: LayerCapacity(queue_columns=c.queue_columns * factor + plus, out_spikes=c.out_spikes * factor + plus,
                                extra_steps=c.extra_steps * factor + plus)
            for name, c in capacities.items()}


def _two_fitting_capacities(weights, events):
    """剛好放得下的容量，跟大三倍再多 5 的容量；確認兩組都放得下、兩層 conv 都有 fire（例子才有意義）。"""
    tight = _tight_capacities(weights, events)
    loose = _scaled(tight, 3, 5)
    for capacities in (tight, loose):
        assert CapacityHandler(RANDOM_NETWORK, capacities).update(_batch_demands(weights, events, capacities))
    assert all(tight[name].out_spikes > 1 for name in ("conv1", "conv2"))
    return tight, loose


def test_forward_does_not_depend_on_capacity():
    """同一批資料用兩組都放得下的容量跑，分數、每層最後的 V、每顆 fire 幾次、輸出事件流的真事件逐位元相同。"""
    weights = RANDOM_NETWORK.init_weights(jax.random.key(1))
    events = _random_events()
    out_a, out_b = [_random_forward(weights, events, capacities)
                    for capacities in _two_fitting_capacities(weights, events)]
    assert np.array_equal(out_a.scores, out_b.scores)
    for name in RANDOM_NETWORK.names:
        layer_a, layer_b = out_a.layers[name], out_b.layers[name]
        assert np.array_equal(layer_a.result.v_final, layer_b.result.v_final)
        assert np.array_equal(np.sum(layer_a.result.fired, axis=-1), np.sum(layer_b.result.fired, axis=-1))
        if layer_a.out_events is None:
            continue
        n_real = np.asarray(layer_a.out_events.n_real_events)
        assert np.array_equal(n_real, layer_b.out_events.n_real_events)
        for field in ("times", "sources", "gains"):
            values_a = np.asarray(getattr(layer_a.out_events, field))
            values_b = np.asarray(getattr(layer_b.out_events, field))
            for i, n in enumerate(n_real):
                assert np.array_equal(values_a[i, :n], values_b[i, :n])


def test_gradient_does_not_depend_on_capacity():
    """同一批資料用兩組都放得下的容量求 loss 對權重的梯度，逐位元相同。訓練包裝只重跑放不下的那一批就對，靠的就是這一條。

    在 CPU 上比：GPU 求梯度時累加的順序每次不同，同一組容量跑兩次的梯度就差在最後幾位，比不出容量有沒有影響。
    """
    with jax.default_device(jax.devices("cpu")[0]):
        weights = RANDOM_NETWORK.init_weights(jax.random.key(1))
        events = _random_events()
        grads_a, grads_b = [_random_grads(weights, events, capacities)
                            for capacities in _two_fitting_capacities(weights, events)]
        for name in RANDOM_NETWORK.names:
            assert np.array_equal(grads_a[name], grads_b[name])
