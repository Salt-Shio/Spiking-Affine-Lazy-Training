"""example/training/train_config.py：train config。

1. 讀寫：configs/train/scale_10k.yaml 讀成 TrainConfig；寫出再讀回相等；optimizer、lr 寫成 {type: …}。
2. 欄位範圍、種類名：lr、adamw、train 節、record 節。
3. 跨欄位：data 節剛好 train、val；chunk_size 層名；batch_size 不超過 train 筆數；每個 epoch 幾批、總步數。
4. optimizer：cosine 起始 5e-3、總步數 37500 時第 0、18750、37500 步是 5e-3、2.5e-3、0；constant 每步一樣；
   adamw 的 weight_decay、b1、b2、eps 有傳進 optax（跟直接建的 optax.adamw 更新一步結果相同）。
"""
import dataclasses
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import optax
import pytest

from example.config import dump_yaml, from_dict, load_yaml, read_config, to_dict
from example.training.train_config import (AdamW, ConstantLR, CosineLR, RecordSettings, TrainConfig, TrainSettings,
                                           build_optimizer)

SCALE_10K = Path(__file__).resolve().parents[3] / "configs" / "train" / "scale_10k.yaml"
ADAMW = AdamW(lr=CosineLR(init_value=5.0e-3, final_ratio=0.0), weight_decay=1.0e-2, b1=0.9, b2=0.999, eps=1.0e-8)


def _config_dict():
    return load_yaml(SCALE_10K.read_text(encoding="utf-8"))


# ---------- 1. 讀寫 ----------

def test_read_scale_10k():
    cfg = read_config(SCALE_10K, TrainConfig)
    assert cfg.model.names == ("conv1", "conv2", "out")
    assert cfg.data.train.n_samples == 10000 and cfg.data.val.n_samples == 2000
    assert cfg.train == TrainSettings(epochs=60, batch_size=16, seed=42,
                                      chunk_size={"conv1": 4, "conv2": 4, "out": 1024}, optimizer=ADAMW)
    assert cfg.record == RecordSettings(weight_snapshot_every=1)


def test_write_then_read_back_equal():
    cfg = read_config(SCALE_10K, TrainConfig)
    written = to_dict(cfg)
    assert written["train"]["optimizer"]["type"] == "adamw"
    assert written["train"]["optimizer"]["lr"] == {"type": "cosine", "init_value": 5.0e-3, "final_ratio": 0.0}
    assert from_dict(load_yaml(dump_yaml(written)), TrainConfig) == cfg

    constant = dataclasses.replace(cfg, train=dataclasses.replace(
        cfg.train, optimizer=dataclasses.replace(ADAMW, lr=ConstantLR(value=1.0e-3))))
    assert to_dict(constant)["train"]["optimizer"]["lr"] == {"type": "constant", "value": 1.0e-3}
    assert from_dict(load_yaml(dump_yaml(to_dict(constant))), TrainConfig) == constant


def test_unknown_type_names_and_missing_fields():
    data = _config_dict()
    data["train"]["optimizer"]["type"] = "sgd"
    with pytest.raises(ValueError, match=r"train\.optimizer\.type 要是 \['adamw'\]"):
        from_dict(data, TrainConfig)
    data = _config_dict()
    data["train"]["optimizer"]["lr"] = {"type": "step", "value": 1.0e-3}
    with pytest.raises(ValueError, match=r"train\.optimizer\.lr\.type 要是 \['constant', 'cosine'\]"):
        from_dict(data, TrainConfig)
    data = _config_dict()
    del data["train"]["optimizer"]["eps"]   # 沒有預設值：漏寫不會靜靜變成 optax 的預設
    with pytest.raises(ValueError, match=r"缺必填欄位：train\.optimizer\.eps"):
        from_dict(data, TrainConfig)
    data = _config_dict()
    data["train"]["optimizer"]["lr"] = 5.0e-3   # 固定 lr 也要寫成 {type: constant, value: …}
    with pytest.raises(ValueError, match=r"train\.optimizer\.lr 要寫成 \{type: 種類名"):
        from_dict(data, TrainConfig)


# ---------- 2. 欄位範圍 ----------

def test_lr_ranges():
    with pytest.raises(ValueError, match="value 要 > 0"):
        ConstantLR(value=0.0)
    with pytest.raises(ValueError, match="init_value 要 > 0"):
        CosineLR(init_value=-1.0, final_ratio=0.0)
    with pytest.raises(ValueError, match="final_ratio 要在 0 ~ 1"):
        CosineLR(init_value=1.0e-3, final_ratio=1.5)
    assert CosineLR(init_value=1.0e-3, final_ratio=1.0).final_ratio == 1.0


def test_adamw_ranges():
    with pytest.raises(ValueError, match="weight_decay 要 ≥ 0"):
        dataclasses.replace(ADAMW, weight_decay=-0.1)
    with pytest.raises(ValueError, match="b1 要小於 1"):
        dataclasses.replace(ADAMW, b1=1.0)
    with pytest.raises(ValueError, match="b2 要在 0 ~ 1"):
        dataclasses.replace(ADAMW, b2=-0.5)
    with pytest.raises(ValueError, match="eps 要 > 0"):
        dataclasses.replace(ADAMW, eps=0.0)
    with pytest.raises(TypeError, match="lr 要是"):
        dataclasses.replace(ADAMW, lr=5.0e-3)


def test_train_and_record_ranges():
    settings = read_config(SCALE_10K, TrainConfig).train
    with pytest.raises(ValueError, match="epochs 要 ≥ 1"):
        dataclasses.replace(settings, epochs=0)
    with pytest.raises(ValueError, match="batch_size 要 ≥ 1"):
        dataclasses.replace(settings, batch_size=0)
    with pytest.raises(ValueError, match="seed 要 ≥ 0"):
        dataclasses.replace(settings, seed=-1)
    with pytest.raises(TypeError, match="optimizer 要是"):
        dataclasses.replace(settings, optimizer=ConstantLR(value=1.0e-3))
    with pytest.raises(ValueError, match="weight_snapshot_every 要 ≥ 1"):   # 不用 0 代表不存
        RecordSettings(weight_snapshot_every=0)


# ---------- 3. 跨欄位 ----------

def test_data_must_have_exactly_train_and_val():
    data = _config_dict()
    data["data"]["test"] = {"n_samples": 100, "seed": 0}
    with pytest.raises(ValueError, match=r"data 節要剛好寫 train、val，拿到 \['train', 'val', 'test'\]"):
        from_dict(data, TrainConfig)
    data = _config_dict()
    del data["data"]["val"]
    with pytest.raises(ValueError, match=r"拿到 \['train'\]"):
        from_dict(data, TrainConfig)


def test_chunk_size_layer_names():
    data = _config_dict()
    del data["train"]["chunk_size"]["out"]
    with pytest.raises(ValueError, match=r"chunk_sizes 的層名要剛好是.*少了 \['out'\]"):
        from_dict(data, TrainConfig)
    data = _config_dict()
    data["train"]["chunk_size"]["conv3"] = 4
    with pytest.raises(ValueError, match=r"多了 \['conv3'\]"):
        from_dict(data, TrainConfig)
    data = _config_dict()
    data["train"]["chunk_size"]["conv1"] = 0
    with pytest.raises(ValueError, match=r"chunk_sizes\['conv1'\] 要 ≥ 1"):
        from_dict(data, TrainConfig)


def test_batch_size_larger_than_train_fails():
    data = _config_dict()
    data["data"]["train"]["n_samples"] = 10
    data["train"]["batch_size"] = 16
    with pytest.raises(ValueError, match="batch_size 16 比 train 的筆數 10 大"):
        from_dict(data, TrainConfig)
    data["train"]["batch_size"] = 10   # 剛好一批
    assert from_dict(data, TrainConfig).batches_per_epoch == 1


def test_batches_and_total_steps():
    cfg = read_config(SCALE_10K, TrainConfig)
    assert cfg.batches_per_epoch == 625
    assert cfg.total_steps == 37500
    data = _config_dict()
    data["train"]["batch_size"] = 32   # 10000 ÷ 32 = 312 批，丟 16 筆
    assert from_dict(data, TrainConfig).batches_per_epoch == 312


# ---------- 4. optimizer ----------

def test_cosine_schedule():
    _, schedule = build_optimizer(ADAMW, 37500)
    np.testing.assert_allclose([float(schedule(step)) for step in (0, 18750, 37500)], [5.0e-3, 2.5e-3, 0.0],
                               atol=1e-10)
    half_floor = dataclasses.replace(ADAMW, lr=CosineLR(init_value=4.0e-3, final_ratio=0.25))
    _, schedule = build_optimizer(half_floor, 100)
    np.testing.assert_allclose(float(schedule(100)), 1.0e-3, rtol=1e-6)   # 降到 init_value × final_ratio


def test_constant_schedule():
    _, schedule = build_optimizer(dataclasses.replace(ADAMW, lr=ConstantLR(value=1.0e-3)), 100)
    np.testing.assert_allclose([float(schedule(step)) for step in (0, 50, 100)], [1.0e-3] * 3, rtol=1e-6)


def test_adamw_settings_reach_optax():
    settings = AdamW(lr=ConstantLR(value=1.0e-2), weight_decay=0.1, b1=0.8, b2=0.9, eps=1.0e-3)
    optimizer, _ = build_optimizer(settings, 10)
    expected = optax.adamw(learning_rate=1.0e-2, b1=0.8, b2=0.9, eps=1.0e-3, weight_decay=0.1)
    params = {"w": jnp.array([1.0, -2.0, 3.0])}
    grads = {"w": jnp.array([0.5, 0.1, -0.3])}
    updates, _ = optimizer.update(grads, optimizer.init(params), params)
    expected_updates, _ = expected.update(grads, expected.init(params), params)
    np.testing.assert_allclose(updates["w"], expected_updates["w"], rtol=1e-6)


def test_total_steps_must_be_positive():
    with pytest.raises(ValueError, match="total_steps 要 ≥ 1"):
        build_optimizer(ADAMW, 0)
