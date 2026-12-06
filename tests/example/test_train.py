"""example/train.py：train 入口，整條訓練接起來。

真的 N-MNIST：train 20 筆、val 10 筆、每筆取前 300 筆事件；網路 conv 2 個 channel（stride 2）→ fc out 10 顆
不 fire，膜電位回歸；每批 8 筆（每個 epoch 2 批、丟 4 筆），2 個 epoch。整份在 CPU 上跑：GPU 求梯度時累加的
順序每次不同，比不出續練跟不中斷逐位元相同。
1. 從頭跑完：結果資料夾的檔、config 讀回相同、執行紀錄、csv 的欄位跟列、lr 欄、best 是準確率最高的
   第一個 epoch、final 跟 checkpoint 的權重是最後一個 epoch 的、log 每個 epoch 一行。
2. 續練：在第 2 個 epoch 寫完 csv、final 之後、存 checkpoint 之前當掉 → 續練刪掉多的那列、重跑第 2 個 epoch；
   權重、optimizer 狀態跟不中斷時逐位元相同，csv 除了 time 欄相同；執行紀錄多一筆 from_epoch 2。
3. 續練報錯：沒有 checkpoint、已經跑完。
4. 建資料夾之前的錯誤不留資料夾：輸出位置已經存在、note 空的、網路跟資料集對不上、cfg 型別不對。
5. 命令列層：真的用 python -m example.train 跑（在 CPU 上），log 檔開頭有執行紀錄、網路形狀表：這時模組的
   __name__ 是 __main__，import 進來測時碰不到；路徑個數不對、--resume 又給路徑時報錯；啟動設定。
"""
import dataclasses
import os
import subprocess
import sys

import jax
import numpy as np
import pytest

import example.train as train_entry
from example.config import dump_yaml, to_dict
from example.dataset import DataConfig, SplitSampling
from example.results.record import PROJECT_ROOT
from example.startup import configure_process
from example.training.loop import run_keys
from example.training.train_config import (AdamW, CosineLR, RecordSettings, TrainConfig, TrainSettings,
                                           build_optimizer)
from example.training.train_run import TrainRun
from salt.decoders import MembraneRegression
from salt.layers.conv import ConvConfig
from salt.layers.fc import FCConfig
from salt.network import Network

NETWORK = Network((2, 34, 34), [
    ConvConfig(channels=2, kernel=3, stride=2, padding=1, tau=16.0, v_th=1.0, fires=True, alpha=2.0, init_k=5.0),
    FCConfig(name="out", neurons=10, tau=16.0, fires=False, init_k=5.0)], MembraneRegression())
CFG = TrainConfig(
    model=NETWORK,
    data=DataConfig(max_events=300, train=SplitSampling(20, 0), val=SplitSampling(10, 0)),
    train=TrainSettings(epochs=2, batch_size=8, seed=3, chunk_size={"conv1": 4, "out": 64},
                        optimizer=AdamW(lr=CosineLR(init_value=5.0e-3, final_ratio=0.0), weight_decay=1.0e-2,
                                        b1=0.9, b2=0.999, eps=1.0e-8)),
    record=RecordSettings(weight_snapshot_every=1))
COLUMNS = ["epoch", "time", "lr", "loss", "val_accuracy", "val_loss", "conv1/dormant_frac", "conv1/firing_rate",
           "conv1/grad_norm", "conv1/val_dormant_frac", "conv1/val_firing_rate", "out/grad_norm"]


@pytest.fixture(autouse=True)
def _on_cpu():
    with jax.default_device(jax.devices("cpu")[0]):
        yield


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    """不中斷跑完 2 個 epoch 的結果資料夾。"""
    out_dir = tmp_path_factory.mktemp("runs") / "full"
    with jax.default_device(jax.devices("cpu")[0]):
        train_entry.run_train(CFG, out_dir, "整條接起來的測試")
    return TrainRun(out_dir)


def _optimizer_template():
    optimizer, _ = build_optimizer(CFG.train.optimizer, CFG.total_steps)
    return optimizer.init(NETWORK.init_weights(run_keys(CFG.train.seed)[0]))


# ---------- 1. 從頭跑完 ----------

def test_full_run_files(full_run):
    assert sorted(p.name for p in full_run.path.iterdir()) == [
        "train.log", "train_checkpoint.npz", "train_config.yaml", "train_metrics.csv", "train_record.yaml",
        "train_weights"]
    assert sorted(p.name for p in full_run.weights_dir.iterdir()) == [
        "best.npz", "epoch_001.npz", "epoch_002.npz", "final.npz"]
    assert full_run.config() == CFG
    record = full_run.record()
    assert record["note"] == "整條接起來的測試"
    assert list(record)[-1] == "diffs" and "resumes" not in record


def test_full_run_metrics(full_run):
    metrics = full_run.metrics()
    assert list(metrics) == COLUMNS
    assert metrics["epoch"].tolist() == [1, 2]
    _, schedule = build_optimizer(CFG.train.optimizer, CFG.total_steps)
    np.testing.assert_allclose(metrics["lr"], [float(schedule(1)), float(schedule(3))])   # 每個 epoch 2 批
    assert np.all(metrics["time"] > 0)
    assert np.all((0 <= metrics["val_accuracy"]) & (metrics["val_accuracy"] <= 1))
    assert np.all(metrics["conv1/firing_rate"] > 0)   # conv1 真的有 fire


def test_best_and_final(full_run):
    accuracies = full_run.metrics()["val_accuracy"]
    best_epoch = int(np.argmax(accuracies)) + 1   # 同分保留較早的
    best = full_run.weights("best")
    for name in NETWORK.names:
        np.testing.assert_array_equal(best.weights[name], full_run.weights(best_epoch).weights[name])
        np.testing.assert_array_equal(full_run.weights("final").weights[name], full_run.weights(2).weights[name])
    assert best.chunk_sizes == CFG.train.chunk_size
    checkpoint = full_run.load_checkpoint(NETWORK, _optimizer_template())
    assert (checkpoint.completed_epochs, checkpoint.best_epoch) == (2, best_epoch)
    assert checkpoint.best_val_accuracy == accuracies[best_epoch - 1]
    for name in NETWORK.names:
        np.testing.assert_array_equal(checkpoint.weights[name], full_run.weights("final").weights[name])


def test_full_run_log(full_run):
    log = full_run.log_path.read_text(encoding="utf-8")
    for text in ("執行紀錄：", "note: 整條接起來的測試", "解碼：membrane_regression", "train 20 筆、val 10 筆；每批 8 筆，每個 epoch 2 批，丟掉 4 筆",
                 "epoch 1/2  loss", "epoch 2/2  loss", "容量放大：", "結束：best 是 epoch"):
        assert text in log
    assert "diffs" not in log


# ---------- 2. 續練 ----------

def test_resume_matches_uninterrupted(full_run, tmp_path, monkeypatch):
    out_dir = tmp_path / "crashed"
    save_checkpoint = TrainRun.save_checkpoint

    def crash_before_epoch_2_checkpoint(self, checkpoint):
        if checkpoint.completed_epochs == 2:
            raise RuntimeError("模擬當機")
        save_checkpoint(self, checkpoint)

    monkeypatch.setattr(TrainRun, "save_checkpoint", crash_before_epoch_2_checkpoint)
    with pytest.raises(RuntimeError, match="模擬當機"):
        train_entry.run_train(CFG, out_dir, "會當掉的 run")
    crashed = TrainRun(out_dir)
    assert crashed.completed_epochs() == 1
    assert crashed.metrics()["epoch"].tolist() == [1, 2]   # csv 寫了第 2 列才當掉
    assert "模擬當機" in crashed.log_path.read_text(encoding="utf-8")   # traceback 進 log

    monkeypatch.setattr(TrainRun, "save_checkpoint", save_checkpoint)
    train_entry.resume_train(out_dir, "當機後接著練")
    resumed = TrainRun(out_dir)
    assert resumed.completed_epochs() == 2

    expected = full_run.load_checkpoint(NETWORK, _optimizer_template())
    got = resumed.load_checkpoint(NETWORK, _optimizer_template())
    for name in NETWORK.names:
        np.testing.assert_array_equal(got.weights[name], expected.weights[name])
        np.testing.assert_array_equal(resumed.weights("final").weights[name], full_run.weights("final").weights[name])
    for got_leaf, expected_leaf in zip(jax.tree.leaves(got.opt_state), jax.tree.leaves(expected.opt_state)):
        np.testing.assert_array_equal(got_leaf, expected_leaf)
    assert (got.best_epoch, got.best_val_accuracy, got.capacities) == (
        expected.best_epoch, expected.best_val_accuracy, expected.capacities)

    got_metrics, expected_metrics = resumed.metrics(), full_run.metrics()
    assert list(got_metrics) == list(expected_metrics)
    for column in COLUMNS:
        if column != "time":
            np.testing.assert_array_equal(got_metrics[column], expected_metrics[column], err_msg=column)

    record = resumed.record()
    assert len(record["resumes"]) == 1
    assert (record["resumes"][0]["from_epoch"], record["resumes"][0]["note"]) == (2, "當機後接著練")
    assert list(record["diffs"]) == ["start", "resume_1"]
    log = resumed.log_path.read_text(encoding="utf-8")
    assert "續練：從 epoch 2 接" in log
    assert log.count("epoch 2/2  loss") == 1   # 當掉那次在印這一行之前（存 checkpoint 時）就當掉


# ---------- 3. 續練報錯 ----------

def test_resume_without_checkpoint_fails(tmp_path, monkeypatch):
    def crash(*args, **kwargs):
        raise RuntimeError("第一個 epoch 就當掉")

    monkeypatch.setattr(train_entry, "train_epochs", crash)
    with pytest.raises(RuntimeError, match="第一個 epoch 就當掉"):
        train_entry.run_train(CFG, tmp_path / "run", "會當掉的 run")
    with pytest.raises(FileNotFoundError, match="沒有 checkpoint：第一個 epoch 沒跑完"):
        train_entry.resume_train(tmp_path / "run", "接著練")


def test_resume_finished_run_fails(full_run):
    with pytest.raises(ValueError, match="已經跑完（checkpoint 完成 2 個 epoch，epochs 是 2）"):
        train_entry.resume_train(full_run.path, "接著練")
    assert "resumes" not in full_run.record()


def test_resume_note_is_required(full_run):
    with pytest.raises(ValueError, match="note"):
        train_entry.resume_train(full_run.path, "")


# ---------- 4. 建資料夾之前的錯誤 ----------

def test_existing_output_fails(full_run):
    before = full_run.record()
    with pytest.raises(FileExistsError, match="已經存在"):
        train_entry.run_train(CFG, full_run.path, "打錯位置")
    assert full_run.record() == before


def test_errors_before_creating_folder(tmp_path):
    out_dir = tmp_path / "run"
    with pytest.raises(ValueError, match="note"):
        train_entry.run_train(CFG, out_dir, "  ")
    wrong_shape = Network((2, 40, 40), NETWORK.layer_configs, MembraneRegression())
    with pytest.raises(ValueError, match="跟 N-MNIST 的 \\(2, 34, 34\\) 對不上"):
        train_entry.run_train(dataclasses.replace(CFG, model=wrong_shape), out_dir, "形狀寫錯")
    with pytest.raises(TypeError, match="cfg 要是 TrainConfig"):
        train_entry.run_train({"model": {}}, out_dir, "給了 dict")
    assert not out_dir.exists()


def test_config_built_in_code_goes_through_same_checks(tmp_path):
    """程式碼建的 config 也寫成 YAML 再讀回：dataclass 建立時不檢查欄位型別，讀回時才擋下來。"""
    optimizer = dataclasses.replace(CFG.train.optimizer)
    object.__setattr__(optimizer, "eps", "1e-8")   # 繞過建立時的檢查塞一個字串
    loose = dataclasses.replace(CFG, train=dataclasses.replace(CFG.train, optimizer=optimizer))
    with pytest.raises(ValueError, match=r"train\.optimizer\.eps 要是數字"):
        train_entry.run_train(loose, tmp_path / "run", "eps 寫成字串")
    assert not (tmp_path / "run").exists()


# ---------- 5. 命令列層 ----------

def test_command_line_run_writes_full_log(tmp_path):
    config_path = tmp_path / "tiny.yaml"
    config_path.write_text(dump_yaml(to_dict(CFG)), encoding="utf-8")
    out_dir = tmp_path / "run"
    result = subprocess.run(
        [sys.executable, "-m", "example.train", str(config_path), str(out_dir), "--note", "命令列跑的測試"],
        cwd=PROJECT_ROOT, env={**os.environ, "JAX_PLATFORMS": "cpu"}, capture_output=True, text=True,
        encoding="utf-8")
    assert result.returncode == 0, result.stderr
    log = TrainRun(out_dir).log_path.read_text(encoding="utf-8")
    for text in ("執行紀錄：", "note: 命令列跑的測試", "網路：", "解碼：membrane_regression", "epoch 2/2  loss",
                 "結束：best 是 epoch"):
        assert text in log
    assert TrainRun(out_dir).completed_epochs() == 2


def test_command_line_errors(capsys):
    with pytest.raises(SystemExit):
        train_entry.main(["configs/train/scale_10k.yaml", "--note", "少了輸出位置"])
    assert "要給 <train config> <輸出位置> 兩個路徑" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        train_entry.main(["--resume", "experiments/a", "experiments/b", "--note", "多給了路徑"])
    assert "--resume 只給結果資料夾" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        train_entry.main(["configs/train/scale_10k.yaml", "experiments/a"])   # 沒有 --note


def test_configure_process(monkeypatch):
    monkeypatch.delenv("XLA_PYTHON_CLIENT_PREALLOCATE", raising=False)
    configure_process()
    assert os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "true")   # 外面已經指定的照外面的
    configure_process()
    assert os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "true"
