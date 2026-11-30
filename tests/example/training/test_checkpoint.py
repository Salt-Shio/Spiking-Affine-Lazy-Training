"""example/training/checkpoint.py：checkpoint 存讀。

網路同 test_monitor.py；optimizer 是 adamw 配餘弦排程（狀態裡有 Adam 的 mu、nu、步數，排程的步數）。
1. 存了讀回相同：權重、optimizer 狀態（走過幾步）、完成的 epoch 數、best、容量；樣板用 jax.eval_shape 的也行；
   只讀完成的 epoch 數。蓋掉舊的那份、不留暫存檔歸 TrainRun（tests/example/results/test_train_run.py）。
2. 對不上報錯：換了 optimizer（結構不同）、網路不同（層名、形狀）、拿模型檔來讀、格式版本不認得。
"""
import json

import jax
import numpy as np
import optax
import pytest

from example.training.checkpoint import Checkpoint, load_checkpoint, read_completed_epochs, save_checkpoint
from salt.decoders import MembraneRegression
from salt.layers.conv import ConvConfig
from salt.layers.fc import FCConfig
from salt.network import LayerCapacity, Network
from salt.saving import save_model

INPUT_SHAPE = (2, 6, 6)
CONV = dict(kernel=3, stride=1, padding=1, tau=4.0, fires=True, v_th=0.4, alpha=2.0, init_k=3.0)


def _network(conv2_channels=1, out_name="out"):
    return Network(INPUT_SHAPE, [ConvConfig(channels=2, **CONV), ConvConfig(channels=conv2_channels, **CONV),
                                 FCConfig(name=out_name, neurons=3, tau=4.0, fires=False, init_k=3.0)],
                   MembraneRegression())


NETWORK = _network()
OPTIMIZER = optax.adamw(optax.cosine_decay_schedule(1e-2, 100), weight_decay=1e-2)
CAPACITIES = {"conv1": LayerCapacity(12, 300, 5), "conv2": LayerCapacity(40, 90, 0), "out": LayerCapacity(1, 1, 0)}


def _checkpoint():
    """走過兩步的權重、optimizer 狀態：狀態裡的值不是 init 時的 0。"""
    weights = NETWORK.init_weights(jax.random.key(0))
    opt_state = OPTIMIZER.init(weights)
    for scale in (1.0, -0.5):
        grads = jax.tree.map(lambda w: scale * w, weights)
        updates, opt_state = OPTIMIZER.update(grads, opt_state, weights)
        weights = optax.apply_updates(weights, updates)
    return Checkpoint(weights=weights, opt_state=opt_state, completed_epochs=7, best_epoch=5,
                      best_val_accuracy=0.9275, capacities=CAPACITIES)


def _assert_same(got: Checkpoint, expected: Checkpoint):
    assert got.completed_epochs == expected.completed_epochs
    assert got.best_epoch == expected.best_epoch
    assert got.best_val_accuracy == expected.best_val_accuracy
    assert got.capacities == expected.capacities
    for name in NETWORK.names:
        np.testing.assert_array_equal(got.weights[name], expected.weights[name])
    assert jax.tree.structure(got.opt_state) == jax.tree.structure(expected.opt_state)
    for got_leaf, expected_leaf in zip(jax.tree.leaves(got.opt_state), jax.tree.leaves(expected.opt_state)):
        assert got_leaf.dtype == expected_leaf.dtype
        np.testing.assert_array_equal(got_leaf, expected_leaf)


# ---------- 1. 存了讀回相同 ----------

def test_save_and_load_round_trip(tmp_path):
    checkpoint = _checkpoint()
    path = tmp_path / "train_checkpoint.npz"
    save_checkpoint(path, checkpoint)
    template = OPTIMIZER.init(NETWORK.init_weights(jax.random.key(9)))   # 只看結構、形狀，不看值
    _assert_same(load_checkpoint(path, NETWORK, template), checkpoint)
    shape_template = jax.eval_shape(OPTIMIZER.init, jax.eval_shape(NETWORK.init_weights, jax.random.key(0)))
    _assert_same(load_checkpoint(path, NETWORK, shape_template), checkpoint)
    assert read_completed_epochs(path) == 7


# ---------- 2. 對不上報錯 ----------

def test_different_optimizer_fails(tmp_path):
    path = tmp_path / "train_checkpoint.npz"
    save_checkpoint(path, _checkpoint())
    sgd = optax.sgd(1e-2, momentum=0.9)
    with pytest.raises(ValueError, match="optimizer 的結構對不上"):
        load_checkpoint(path, NETWORK, sgd.init(NETWORK.init_weights(jax.random.key(0))))
    constant_lr = optax.adamw(1e-2, weight_decay=1e-2)   # 固定 lr：狀態裡少了排程的步數
    with pytest.raises(ValueError, match="optimizer 的結構對不上"):
        load_checkpoint(path, NETWORK, constant_lr.init(NETWORK.init_weights(jax.random.key(0))))


def test_different_network_fails(tmp_path):
    path = tmp_path / "train_checkpoint.npz"
    save_checkpoint(path, _checkpoint())
    template = OPTIMIZER.init(NETWORK.init_weights(jax.random.key(0)))
    renamed = _network(out_name="fc_out")
    with pytest.raises(ValueError, match=r"checkpoint 的權重 的層名要剛好是"):
        load_checkpoint(path, renamed, OPTIMIZER.init(renamed.init_weights(jax.random.key(0))))
    wider = _network(conv2_channels=2)
    with pytest.raises(ValueError, match="checkpoint 的權重 conv2 的形狀"):
        load_checkpoint(path, wider, template)


def test_not_a_checkpoint_fails(tmp_path):
    model_path = tmp_path / "best.npz"
    save_model(model_path, NETWORK, NETWORK.init_weights(jax.random.key(0)),
               chunk_sizes={"conv1": 1, "conv2": 1, "out": 1})
    with pytest.raises(ValueError, match="不是 checkpoint 檔"):
        read_completed_epochs(model_path)

    path = tmp_path / "train_checkpoint.npz"
    save_checkpoint(path, _checkpoint())
    with np.load(path) as data:
        contents = {key: data[key] for key in data.files}
    meta = json.loads(str(contents["meta"]))
    meta["version"] = 99
    contents["meta"] = np.array(json.dumps(meta))
    np.savez(path, **contents)
    with pytest.raises(ValueError, match="格式版本 99 不認得"):
        read_completed_epochs(path)
