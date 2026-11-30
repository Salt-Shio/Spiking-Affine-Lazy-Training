"""example/training/loop.py：epoch 迴圈裡不用跑網路的部分。整條訓練接起來的測試在 tests/example/test_train.py。

1. 順序：同一個 seed、同一個 epoch 每次一樣，是 0 ~ n−1 的排列；換 epoch、換 seed 不同；
   初始權重的 key 跟打亂的 key 不同。
2. 各批合成一列：每個數取各批平均；fire 次數平均後換成 dormant 比例；不是純量的報錯。
3. val：各批分數往下接、跟標籤比出準確率、loss；firing rate 的和 ÷ 筆數；fire 次數相加後算 dormant。
4. csv 的一列：欄位順序；層名不在網路裡報錯。
"""
import math

import jax
import numpy as np
import pytest

from example.training.loop import epoch_order, epoch_train_values, epoch_val_values, metrics_row, run_keys


# ---------- 1. 順序 ----------

def test_epoch_order():
    order = epoch_order(42, 3, 10)
    np.testing.assert_array_equal(order, epoch_order(42, 3, 10))
    np.testing.assert_array_equal(np.sort(order), np.arange(10))
    assert not np.array_equal(order, epoch_order(42, 4, 10))
    assert not np.array_equal(order, epoch_order(43, 3, 10))


def test_run_keys_differ():
    init_key, shuffle_key = run_keys(0)
    assert not np.array_equal(jax.random.key_data(init_key), jax.random.key_data(shuffle_key))
    # seed 0 的打亂跟 seed 1 的初始權重不共用同一把 key
    assert not np.array_equal(jax.random.key_data(shuffle_key), jax.random.key_data(run_keys(1)[0]))


# ---------- 2. 各批合成一列 ----------

def test_epoch_train_values():
    batches = [
        {"loss": np.float32(0.3), "conv1/firing_rate": np.float32(0.002),
         "conv1/fire_counts": np.array([10.0, 0.0, 20.0, 10.0]), "conv1/grad_norm": np.float32(1.0)},
        {"loss": np.float32(0.1), "conv1/firing_rate": np.float32(0.004),
         "conv1/fire_counts": np.array([30.0, 0.0, 20.0, 10.0]), "conv1/grad_norm": np.float32(3.0)},
    ]
    values = epoch_train_values(batches)
    assert set(values) == {"loss", "conv1/firing_rate", "conv1/dormant_frac", "conv1/grad_norm"}
    assert values["loss"] == pytest.approx(0.2)
    assert values["conv1/firing_rate"] == pytest.approx(0.003)
    assert values["conv1/grad_norm"] == pytest.approx(2.0)
    # 平均 [20, 0, 20, 10]，層平均 12.5，0 ÷ 12.5 ≤ 0.1，1 顆 dormant
    assert values["conv1/dormant_frac"] == 0.25
    assert all(type(value) is float for value in values.values())


def test_epoch_train_values_rejects_arrays():
    with pytest.raises(ValueError, match=r"metrics 的 conv1/spikes 形狀是 \(2,\)，不是純量"):
        epoch_train_values([{"loss": np.float32(0.1), "conv1/spikes": np.array([1.0, 2.0])}])


# ---------- 3. val ----------

def test_epoch_val_values():
    parts = [
        {"scores": np.array([[2.0, 0.0], [0.0, 0.0]], dtype=np.float32),
         "firing_rate_sum": {"conv1": np.float32(0.01)}, "fire_counts": {"conv1": np.array([4.0, 0.0, 2.0])}},
        {"scores": np.array([[0.0, 1.0]], dtype=np.float32),   # 最後一批湊不滿
         "firing_rate_sum": {"conv1": np.float32(0.005)}, "fire_counts": {"conv1": np.array([2.0, 0.0, 4.0])}},
    ]
    labels = np.array([0, 1, 0])
    values = epoch_val_values(parts, labels)
    # 預測 0、0（同分取編號小的）、1：對 1 筆
    assert values["val_accuracy"] == pytest.approx(1 / 3)
    expected_loss = np.mean([math.log(1 + math.exp(-2.0)), math.log(2.0), math.log(1 + math.exp(1.0))])
    assert values["val_loss"] == pytest.approx(expected_loss, rel=1e-6)
    assert values["conv1/val_firing_rate"] == pytest.approx(0.015 / 3)
    # 相加 [6, 0, 6]，平均 4，0 顆 ÷ 4 = 0，1 顆 dormant
    assert values["conv1/val_dormant_frac"] == pytest.approx(1 / 3)


# ---------- 4. csv 的一列 ----------

def test_metrics_row_order():
    train = {"conv1/grad_norm": 1.0, "loss": 0.2, "out/grad_norm": 3.0, "conv1/firing_rate": 0.003,
             "conv1/dormant_frac": 0.25}
    val = {"conv1/val_firing_rate": 0.004, "val_loss": 0.3, "val_accuracy": 0.9, "conv1/val_dormant_frac": 0.5}
    row = metrics_row(41, 38.2, 2.5e-3, train, val, ("conv1", "out"))
    assert list(row) == ["epoch", "time", "lr", "loss", "val_accuracy", "val_loss",
                         "conv1/dormant_frac", "conv1/firing_rate", "conv1/grad_norm",
                         "conv1/val_dormant_frac", "conv1/val_firing_rate", "out/grad_norm"]
    assert (row["epoch"], row["time"], row["lr"]) == (41, 38.2, 2.5e-3)


def test_metrics_row_unknown_layer():
    with pytest.raises(ValueError, match=r"指標 \['conv9/grad_norm'\] 的層名不在網路裡"):
        metrics_row(1, 1.0, 1e-3, {"loss": 0.1, "conv9/grad_norm": 1.0}, {}, ("conv1",))
