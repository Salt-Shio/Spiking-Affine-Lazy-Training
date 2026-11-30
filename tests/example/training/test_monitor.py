"""example/training/monitor.py：訓練監測。

網路：輸入 2×6×6，conv1 2 個 channel（72 顆）→ conv2 1 個 channel（36 顆）→ fc out 3 顆不 fire。
1. firing rate、每顆 fire 次數：自己給每層的 fire、輸出事件流的真事件數（假的 forward 結果），照
   「每筆 fire 加總 ÷（神經元數 × 這層輸入的真事件數）」手算；輸入沒有真事件時是 0；不 fire 的層不算。
   真的 forward：每筆 fire 加總等於這層的輸出 spike 數（需求量），fire 只算真的 spike。
2. dormant：手算的次數列表；剛好 0.1 算 dormant；整層沒 fire 是 1.0。
3. 每筆 loss：分數一樣時是 ln 類別數；val 的計算交出的東西。
"""
import math
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from example.training.monitor import dormant_frac, layer_fires, sample_losses, val_batch_stats
from salt.decoders import MembraneRegression
from salt.events import make_input_events
from salt.layers.conv import ConvConfig
from salt.layers.fc import FCConfig
from salt.network import LayerCapacity, Network

INPUT_SHAPE = (2, 6, 6)
CONV = dict(kernel=3, stride=1, padding=1, tau=4.0, fires=True, v_th=0.4, alpha=2.0, init_k=3.0)
NETWORK = Network(INPUT_SHAPE, [ConvConfig(channels=2, **CONV), ConvConfig(channels=1, **CONV),
                                FCConfig(name="out", neurons=3, tau=4.0, fires=False, init_k=3.0)],
                  MembraneRegression())


def _fake_layer(fired, n_real_out=None):
    """假的一層 forward 結果：只放 layer_fires 讀的 fire 跟輸出事件流的真事件數。"""
    out_events = None if n_real_out is None else SimpleNamespace(n_real_events=jnp.asarray(n_real_out))
    return SimpleNamespace(result=SimpleNamespace(fired=jnp.asarray(fired)), out_events=out_events)


def _fires(n_neurons, per_sample_fires, steps=5):
    """(筆數, 神經元數, 步數) 的 fire：第 i 筆的前 per_sample_fires[i] 格是 True。"""
    fired = np.zeros((len(per_sample_fires), n_neurons * steps), dtype=bool)
    for i, count in enumerate(per_sample_fires):
        fired[i, :count] = True
    return fired.reshape(len(per_sample_fires), n_neurons, steps)


# ---------- 1. firing rate、每顆 fire 次數 ----------

def test_firing_rate_by_hand():
    events = SimpleNamespace(n_real_events=jnp.array([20, 0]))
    conv1_fired = _fires(72, [10, 0])
    output = SimpleNamespace(layers={
        "conv1": _fake_layer(conv1_fired, n_real_out=[10, 0]),
        "conv2": _fake_layer(_fires(36, [3, 0]), n_real_out=[3, 0]),
        "out": _fake_layer(np.zeros((2, 3, 5), dtype=bool)),
    })
    stats = layer_fires(NETWORK, events, output)
    assert list(stats) == ["conv1", "conv2"]   # 不 fire 的 out 不算
    np.testing.assert_allclose(stats["conv1"].firing_rate, [10 / (72 * 20), 0.0], rtol=1e-6)
    # conv2 的輸入是 conv1 的輸出事件流：真事件 10 筆；第 2 筆沒有輸入，分母當 1，firing rate 是 0
    np.testing.assert_allclose(stats["conv2"].firing_rate, [3 / (36 * 10), 0.0], rtol=1e-6)
    np.testing.assert_array_equal(stats["conv1"].fire_counts, conv1_fired.sum(axis=-1))
    assert stats["conv1"].fire_counts.shape == (2, 72)
    assert stats["conv1"].fire_counts.dtype == jnp.float32


def test_fire_counts_match_real_forward():
    rng = np.random.default_rng(0)
    times = np.sort(rng.integers(0, 60, size=(3, 40)), axis=1)
    sources = rng.integers(0, int(np.prod(INPUT_SHAPE)), size=(3, 40))
    events = make_input_events(times, sources, np.array([40, 25, 0]), INPUT_SHAPE)
    big = {"conv1": LayerCapacity(200, 3000, 300), "conv2": LayerCapacity(800, 3000, 300),
           "out": LayerCapacity(1, 1, 0)}
    with jax.default_device(jax.devices("cpu")[0]):
        output = NETWORK.float_forward(NETWORK.init_weights(jax.random.key(1)), events, capacities=big,
                                       chunk_sizes={"conv1": 2, "conv2": 3, "out": 4})
        stats = layer_fires(NETWORK, events, output)
    for name, n_neurons, n_real_in in (("conv1", 72, events.n_real_events),
                                       ("conv2", 36, output.layers["conv1"].out_events.n_real_events)):
        totals = np.asarray(stats[name].fire_counts).sum(axis=-1)
        np.testing.assert_array_equal(totals, output.layers[name].demand.out_spikes)   # fire 只算真的 spike
        np.testing.assert_allclose(stats[name].firing_rate,
                                   totals / (n_neurons * np.maximum(np.asarray(n_real_in), 1)), rtol=1e-6)
    assert np.asarray(stats["conv1"].fire_counts).sum() > 0   # 這組事件真的有 fire
    np.testing.assert_array_equal(stats["conv1"].firing_rate[2], 0.0)   # 沒有輸入事件的那筆


# ---------- 2. dormant ----------

def test_dormant_frac_by_hand():
    # 平均 500 / 6 ≈ 83.3，8 ÷ 83.3 ≈ 0.096 ≤ 0.1，算 dormant；92 ÷ 83.3 ≈ 1.10 不算
    assert dormant_frac([100, 8, 100, 100, 100, 92]) == pytest.approx(1 / 6)
    # 平均 75，8 ÷ 75 ≈ 0.107 > 0.1，不算
    assert dormant_frac([100, 8, 100, 92]) == 0.0
    # 平均 10，1 ÷ 10 = 0.1 剛好，算 dormant
    assert dormant_frac([1, 19]) == 0.5
    # 取平均或加總只差倍數，比值一樣
    assert dormant_frac(np.array([100, 8, 100, 100, 100, 92]) / 625) == pytest.approx(1 / 6)


def test_dormant_frac_all_silent_and_bad_shape():
    assert dormant_frac([0, 0, 0]) == 1.0
    with pytest.raises(ValueError, match=r"fire_counts 要是 \(神經元數,\)"):
        dormant_frac(np.zeros((2, 3)))


# ---------- 3. loss、val 的計算 ----------

def test_sample_losses():
    scores = np.array([[0.0, 0.0, 0.0], [math.log(2.0), 0.0, 0.0]], dtype=np.float32)
    labels = np.array([1, 0])
    # 第 1 筆分數都一樣：ln 3；第 2 筆 softmax 是 2/4、1/4、1/4，標籤 0：−ln(1/2)
    np.testing.assert_allclose(sample_losses(scores, labels), [math.log(3.0), math.log(2.0)], rtol=1e-6)


def test_val_batch_stats():
    events = SimpleNamespace(n_real_events=jnp.array([20, 10]))
    output = SimpleNamespace(scores=jnp.ones((2, 3)), layers={
        "conv1": _fake_layer(_fires(72, [10, 4]), n_real_out=[10, 4]),
        "conv2": _fake_layer(_fires(36, [3, 2]), n_real_out=[3, 2]),
        "out": _fake_layer(np.zeros((2, 3, 5), dtype=bool)),
    })
    stats = val_batch_stats(NETWORK, events, output)
    np.testing.assert_array_equal(stats["scores"], np.ones((2, 3)))
    assert set(stats["firing_rate_sum"]) == set(stats["fire_counts"]) == {"conv1", "conv2"}
    np.testing.assert_allclose(stats["firing_rate_sum"]["conv1"], 10 / (72 * 20) + 4 / (72 * 10), rtol=1e-6)
    np.testing.assert_array_equal(stats["fire_counts"]["conv1"],
                                  _fires(72, [10, 4]).sum(axis=-1).sum(axis=0))
    assert stats["fire_counts"]["conv2"].shape == (36,)
