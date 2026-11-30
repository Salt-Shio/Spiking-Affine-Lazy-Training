"""example/training/step.py：train step。

網路同 test_monitor.py；一批 4 筆隨機事件，在 CPU 上跑。
答案：同一批資料，forward 綁上夠大的容量，照系統架構第 10 項自己寫一遍（cross entropy 平均、求梯度、
adamw 更新、每層梯度範數、會 fire 的層的 firing rate 跟每顆 fire 次數）。
答案跟訓練包裝是兩個不同的編譯程式（容量不同，陣列大小不同），加總的順序可能不同，用相對誤差 1e-5 比（float32 捨入的差）；
容量不同時結果逐位元相同由 tests/salt/run/test_training.py 保證，這裡只確認 train step 算的是對的數。
1. 經訓練包裝跑：新權重、optimizer 狀態、每個 metrics 跟答案相同；metrics 有哪些 key。
"""
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from example.dataset import Samples
from example.training.monitor import layer_fires
from example.training.step import make_train_step
from salt.decoders import MembraneRegression
from salt.events import make_input_events
from salt.layers.conv import ConvConfig
from salt.layers.fc import FCConfig
from salt.network import LayerCapacity, Network
from salt.run.capacity import CapacityHandler, max_demands
from salt.run.training import run_train_step

INPUT_SHAPE = (2, 6, 6)
CONV = dict(kernel=3, stride=1, padding=1, tau=4.0, fires=True, v_th=0.4, alpha=2.0, init_k=3.0)
NETWORK = Network(INPUT_SHAPE, [ConvConfig(channels=2, **CONV), ConvConfig(channels=1, **CONV),
                                FCConfig(name="out", neurons=3, tau=4.0, fires=False, init_k=3.0)],
                  MembraneRegression())
CHUNK_SIZES = {"conv1": 2, "conv2": 3, "out": 4}
BIG = {"conv1": LayerCapacity(200, 3000, 300), "conv2": LayerCapacity(800, 3000, 300),
       "out": LayerCapacity(1, 1, 0)}
OPTIMIZER = optax.adamw(learning_rate=1e-2, weight_decay=1e-2)


@pytest.fixture(autouse=True)
def _on_cpu():
    with jax.default_device(jax.devices("cpu")[0]):
        yield


def _batch():
    rng = np.random.default_rng(0)
    times = np.sort(rng.integers(0, 60, size=(4, 40)), axis=1)
    sources = rng.integers(0, int(np.prod(INPUT_SHAPE)), size=(4, 40))
    events = make_input_events(times, sources, rng.integers(20, 41, size=4), INPUT_SHAPE)
    return Samples(events=events, labels=rng.integers(0, 3, size=4).astype(np.int32))


@jax.jit
def _expected_step(weights, opt_state, batch):
    """答案：forward 綁上夠大的容量，照系統架構第 10 項自己寫一遍，交出 (新權重, 新 optimizer 狀態, metrics)。
    跟訓練包裝一樣整個編譯過。"""
    def loss_fn(weights):
        output = NETWORK.float_forward(weights, batch.events, capacities=BIG, chunk_sizes=CHUNK_SIZES)
        return optax.softmax_cross_entropy_with_integer_labels(output.scores, batch.labels).mean(), output

    (loss, output), grads = jax.value_and_grad(loss_fn, has_aux=True)(weights)
    updates, new_opt_state = OPTIMIZER.update(grads, opt_state, weights)
    fires = layer_fires(NETWORK, batch.events, output)
    metrics = {"loss": loss}
    for name in ("conv1", "conv2"):
        metrics[f"{name}/firing_rate"] = jnp.mean(fires[name].firing_rate)
        metrics[f"{name}/fire_counts"] = jnp.sum(fires[name].fire_counts, axis=0)
    for name in NETWORK.names:
        metrics[f"{name}/grad_norm"] = jnp.linalg.norm(grads[name])
    return optax.apply_updates(weights, updates), new_opt_state, metrics


def test_train_step_through_training_wrapper():
    batch = _batch()
    weights = NETWORK.init_weights(jax.random.key(0))
    opt_state = OPTIMIZER.init(weights)
    output = NETWORK.float_forward(weights, batch.events, capacities=BIG, chunk_sizes=CHUNK_SIZES)
    assert CapacityHandler(NETWORK, BIG).update(jax.device_get(max_demands(output)))   # 答案的容量真的放得下
    new_weights, new_opt_state, metrics = run_train_step(
        CapacityHandler(NETWORK), make_train_step(NETWORK, OPTIMIZER), weights, opt_state, batch,
        chunk_sizes=CHUNK_SIZES)
    expected_weights, expected_opt_state, expected_metrics = _expected_step(weights, opt_state, batch)

    assert set(metrics) == {"loss", "conv1/firing_rate", "conv1/fire_counts", "conv2/firing_rate",
                            "conv2/fire_counts", "conv1/grad_norm", "conv2/grad_norm", "out/grad_norm"}
    for key, expected in expected_metrics.items():
        np.testing.assert_allclose(metrics[key], expected, rtol=1e-5, err_msg=key)
    for name in NETWORK.names:
        np.testing.assert_allclose(new_weights[name], expected_weights[name], rtol=1e-5)
    for got, expected in zip(jax.tree.leaves(new_opt_state), jax.tree.leaves(expected_opt_state)):
        np.testing.assert_allclose(got, expected, rtol=1e-5)
    assert metrics["conv1/fire_counts"].shape == (72,)
    assert float(metrics["conv1/firing_rate"]) > 0   # 這批真的有 fire，比對才有意義
