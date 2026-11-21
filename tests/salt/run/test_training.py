"""salt/run/training.py：訓練包裝。

答案：同一個 train step，forward 綁上夠大的容量直接跑（容量夠大就沒有截掉）。
網路同 test_batches.py：輸入 2×6×6，conv 3 → conv 4（kernel 3、stride 1、padding 1，都會 fire）→ fc out 3 顆
不 fire，膜電位回歸；一批 4 筆隨機事件。train step 照系統架構第 10 項：cross entropy 平均、adamw 更新，
metrics 交 loss 跟 conv1 每顆 fire 幾次。
整份在 CPU 上跑：GPU 求梯度時累加的順序每次不同，同一組容量跑兩次的權重就差在最後幾位，比不出逐位元相同
（test_capacity.py 的梯度測試同樣在 CPU 上比）。
1. 放得下：交回的新權重、optimizer 狀態、metrics 跟直接跑逐位元相同，容量不變。
2. 放不下：從每項最小的容量開始會放大、用同一份權重重跑，結果跟直接跑逐位元相同；optimizer 只走一步。
3. 連續兩批：第二批吃第一批交回的權重，兩批都跟直接跑一樣。
4. 放大後的容量留在容量處理：同一批再跑一次，不放大、不重新編譯。
5. 檢查：參數型別、train step 交出的東西。
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from salt.decoders import MembraneRegression
from salt.events import InputEvents, make_input_events
from salt.layers.conv import ConvConfig
from salt.layers.fc import FCConfig
from salt.network import LayerCapacity, Network
from salt.run.capacity import CapacityHandler, max_demands
from salt.run.training import run_train_step

INPUT_SHAPE = (2, 6, 6)
CHUNK_SIZES = {"conv1": 2, "conv2": 3, "out": 4}   # chunk_size > 1：多掃次數、一步拿好幾欄都會用到
BIG = {"conv1": LayerCapacity(200, 3000, 300), "conv2": LayerCapacity(800, 3000, 300),
       "out": LayerCapacity(1, 1, 0)}   # out 不 fire、沒有佇列容量，三項都不讀
OPTIMIZER = optax.adamw(learning_rate=1e-2, weight_decay=1e-2)


def _network():
    conv = dict(kernel=3, stride=1, padding=1, tau=4.0, fires=True, v_th=0.4, alpha=2.0, init_k=3.0)
    return Network(INPUT_SHAPE, [ConvConfig(channels=3, **conv), ConvConfig(channels=4, **conv),
                                 FCConfig(name="out", neurons=3, tau=4.0, fires=False, init_k=3.0)],
                   MembraneRegression())


NETWORK = _network()


class Batch(NamedTuple):
    """開發者自己組的一批資料，訓練包裝不看內容。"""
    events: InputEvents
    labels: jax.Array


@pytest.fixture(autouse=True)
def _on_cpu():
    with jax.default_device(jax.devices("cpu")[0]):
        yield


def _batch(seed=0, n_samples=4, length=40):
    rng = np.random.default_rng(seed)
    times = np.sort(rng.integers(0, 60, size=(n_samples, length)), axis=1)
    sources = rng.integers(0, int(np.prod(INPUT_SHAPE)), size=(n_samples, length))
    n_real = rng.integers(length // 2, length + 1, size=n_samples)
    labels = rng.integers(0, NETWORK.n_classes, size=n_samples)
    return Batch(events=make_input_events(times, sources, n_real, INPUT_SHAPE), labels=jnp.asarray(labels))


def _start():
    """初始權重跟 optimizer 狀態。"""
    weights = NETWORK.init_weights(jax.random.key(1))
    return weights, OPTIMIZER.init(weights)


def train_step(weights, opt_state, batch, forward):
    """開發者寫的 train step：forward 包在 loss 裡求梯度，最後把 forward 交出的輸出原樣交回。"""
    def loss_fn(w):
        output = forward(w, batch.events)
        loss = optax.softmax_cross_entropy_with_integer_labels(output.scores, batch.labels).mean()
        return loss, output

    (loss, output), grads = jax.value_and_grad(loss_fn, has_aux=True)(weights)
    updates, opt_state = OPTIMIZER.update(grads, opt_state, weights)
    metrics = {"loss": loss, "conv1/fires": jnp.sum(output.layers["conv1"].result.fired, axis=(0, 2))}
    return optax.apply_updates(weights, updates), opt_state, metrics, output


@jax.jit
def _direct_step(weights, opt_state, batch):
    """答案：forward 綁上夠大的容量，直接跑 train step，交出前三樣。"""
    def forward(w, events):
        return NETWORK.float_forward(w, events, capacities=BIG, chunk_sizes=CHUNK_SIZES)
    return train_step(weights, opt_state, batch, forward)[:3]


def _assert_big_fits(weights, batch):
    """答案要有意義，BIG 要真的放得下這批。"""
    output = NETWORK.float_forward(weights, batch.events, capacities=BIG, chunk_sizes=CHUNK_SIZES)
    assert CapacityHandler(NETWORK, BIG).update(jax.device_get(max_demands(output)))


def _assert_same_tree(result, expected):
    leaves, tree = jax.tree.flatten(result)
    expected_leaves, expected_tree = jax.tree.flatten(expected)
    assert tree == expected_tree
    for leaf, expected_leaf in zip(leaves, expected_leaves):
        assert np.array_equal(leaf, expected_leaf)


def _run(handler, weights, opt_state, batch, step=train_step, **options):
    return run_train_step(handler, step, weights, opt_state, batch,
                          chunk_sizes=options.pop("chunk_sizes", CHUNK_SIZES), **options)


# ---------- 1. 放得下 ----------

def test_fits_same_as_direct():
    weights, opt_state = _start()
    batch = _batch()
    _assert_big_fits(weights, batch)
    handler = CapacityHandler(NETWORK, BIG)
    _assert_same_tree(_run(handler, weights, opt_state, batch), _direct_step(weights, opt_state, batch))
    assert handler.capacities == BIG
    assert all(status.n_grown == 0 for status in handler.status().values())


# ---------- 2. 放不下 ----------

def test_grows_and_reruns_with_same_weights():
    """從 (1, 1, 0) 開始：放不下就丟掉那次的更新、放大、用同一份權重跟 optimizer 狀態重跑，
    交出的跟一開始容量就夠大時逐位元相同；丟掉的那幾次沒有讓 optimizer 的步數前進。"""
    weights, opt_state = _start()
    batch = _batch()
    _assert_big_fits(weights, batch)
    handler = CapacityHandler(NETWORK)
    new_weights, new_opt_state, metrics = _run(handler, weights, opt_state, batch)
    _assert_same_tree((new_weights, new_opt_state, metrics), _direct_step(weights, opt_state, batch))
    assert optax.tree_utils.tree_get(new_opt_state, "count") == 1
    status = handler.status()
    for name in ("conv1", "conv2"):
        assert status[name].n_grown >= 1
        assert status[name].max_demand.out_spikes > 0   # 兩層 conv 都有 fire，例子才有意義


# ---------- 3. 連續兩批 ----------

def test_two_batches_in_a_row():
    """epoch 迴圈的用法：第二批吃第一批交回的權重、optimizer 狀態，兩批都可能放大重跑，結果都跟直接跑一樣。"""
    weights, opt_state = _start()
    expected_weights, expected_opt_state = weights, opt_state
    handler = CapacityHandler(NETWORK)
    for seed in (0, 1):
        batch = _batch(seed)
        _assert_big_fits(expected_weights, batch)
        weights, opt_state, metrics = _run(handler, weights, opt_state, batch)
        expected_weights, expected_opt_state, expected_metrics = _direct_step(expected_weights, expected_opt_state,
                                                                              batch)
        _assert_same_tree((weights, opt_state, metrics), (expected_weights, expected_opt_state, expected_metrics))
    assert optax.tree_utils.tree_get(opt_state, "count") == 2


# ---------- 4. 放大後的容量留著 ----------

def test_grown_capacity_is_kept():
    """同一個 train step、同一批再跑一次：容量已經放大過，不再放大，也不重新編譯。"""
    traces = []

    def counted_step(weights, opt_state, batch, forward):
        traces.append(None)   # 只在編譯時執行
        return train_step(weights, opt_state, batch, forward)

    weights, opt_state = _start()
    batch = _batch()
    handler = CapacityHandler(NETWORK)
    first = _run(handler, weights, opt_state, batch, step=counted_step)
    n_traces = len(traces)
    capacities = handler.capacities
    second = _run(handler, weights, opt_state, batch, step=counted_step)
    assert len(traces) == n_traces
    assert handler.capacities == capacities
    _assert_same_tree(second, first)


# ---------- 5. 檢查 ----------

def test_handler_type():
    weights, opt_state = _start()
    with pytest.raises(TypeError, match="handler 要是 CapacityHandler，拿到 Network"):
        _run(NETWORK, weights, opt_state, _batch())


def test_train_step_type():
    weights, opt_state = _start()
    with pytest.raises(TypeError, match="train_step 要是函式，拿到 str"):
        _run(CapacityHandler(NETWORK), weights, opt_state, _batch(), step="train_step")


def test_chunk_sizes_type():
    weights, opt_state = _start()
    with pytest.raises(TypeError, match="chunk_sizes 要是「層名 → 值」的 dict"):
        _run(CapacityHandler(NETWORK), weights, opt_state, _batch(), chunk_sizes=[2, 3, 4])


def _without_output(weights, opt_state, batch, forward):
    """漏交 forward 的輸出，只交 3 樣。"""
    return train_step(weights, opt_state, batch, forward)[:3]


def _scores_instead_of_output(weights, opt_state, batch, forward):
    """第 4 樣交成分數，不是 forward 交出的輸出。"""
    new_weights, new_opt_state, metrics, output = train_step(weights, opt_state, batch, forward)
    return new_weights, new_opt_state, metrics, output.scores


@pytest.mark.parametrize("step, message", [
    (_without_output, r"train_step 要交出 \(新權重, 新 optimizer 狀態, metrics, forward 交出的輸出\) 4 樣，"
                      r"拿到 3 樣的 tuple"),
    (_scores_instead_of_output, r"train_step 交出的第 4 樣要是 forward 交出的輸出（NetworkOutput）"),
])
def test_step_result(step, message):
    weights, opt_state = _start()
    with pytest.raises(TypeError, match=message):
        _run(CapacityHandler(NETWORK), weights, opt_state, _batch(), step=step)
