"""example/training/train_run.py：train 的結果資料夾。

1. 檔名：train_ 前綴、權重在 train_weights/、快照補零到 3 位，超過 999 照數字排。
2. 指標 csv：一列一列加、讀回完全相同的數；欄位不同報錯（多、少、順序）；第一欄要是 epoch；續練刪掉多的列。
3. 模型檔：存了讀回；列出有的快照；要沒存的快照報錯並列出有的；沒跑完要 final 說完成到第幾個 epoch。
4. checkpoint：存讀經過 TrainRun；蓋掉舊的那份、不留暫存檔；沒有 checkpoint 報錯。
5. 執行紀錄：續練一筆接在 resumes、diff 放進 diffs.resume_<n>，diffs 留在最後。
"""
import jax
import numpy as np
import optax
import pytest

from example.training.checkpoint import Checkpoint
from example.training.train_run import TrainRun
from salt.decoders import MembraneRegression
from salt.layers.conv import ConvConfig
from salt.layers.fc import FCConfig
from salt.network import LayerCapacity, Network

CONV = dict(kernel=3, stride=1, padding=1, tau=4.0, fires=True, v_th=0.4, alpha=2.0, init_k=3.0)
NETWORK = Network((2, 6, 6), [ConvConfig(channels=2, **CONV),
                              FCConfig(name="out", neurons=3, tau=4.0, fires=False, init_k=3.0)],
                  MembraneRegression())
CHUNK_SIZES = {"conv1": 2, "out": 4}


def _row(epoch, loss):
    return {"epoch": epoch, "time": 38.25, "lr": 2.5e-3, "loss": loss, "val_accuracy": 0.9275}


# ---------- 1. 檔名 ----------

def test_paths(tmp_path):
    run = TrainRun.create(tmp_path / "scale_10k")
    assert run.config_path.name == "train_config.yaml"
    assert run.metrics_path.name == "train_metrics.csv"
    assert run.checkpoint_path.name == "train_checkpoint.npz"
    assert run.weights_path(1) == run.path / "train_weights" / "epoch_001.npz"
    assert run.weights_path(1000).name == "epoch_1000.npz"
    assert run.weights_path("best").name == "best.npz"
    with pytest.raises(ValueError, match="which 要是 ≥ 1 的 epoch"):
        run.weights_path(0)
    with pytest.raises(ValueError, match="which 要是 ≥ 1 的 epoch"):
        run.weights_path("last")


# ---------- 2. 指標 csv ----------

def test_append_and_read_metrics(tmp_path):
    run = TrainRun.create(tmp_path / "run")
    loss = float(np.float32(0.0087))   # float32 轉來的數，讀回要完全相同
    run.append_metrics(_row(1, loss))
    run.append_metrics(_row(2, 1 / 3))
    metrics = run.metrics()
    assert list(metrics) == ["epoch", "time", "lr", "loss", "val_accuracy"]
    np.testing.assert_array_equal(metrics["epoch"], [1, 2])
    assert metrics["epoch"].dtype == np.int64
    assert metrics["loss"].tolist() == [loss, 1 / 3]
    assert run.metrics_path.read_text(encoding="utf-8").splitlines()[0] == "epoch,time,lr,loss,val_accuracy"
    assert sorted(p.name for p in run.path.iterdir()) == ["train_metrics.csv"]   # 不留暫存檔


def test_metrics_columns_must_match(tmp_path):
    run = TrainRun.create(tmp_path / "run")
    run.append_metrics(_row(1, 0.1))
    with pytest.raises(ValueError, match=r"多了 \['loos'\]、少了 \['loss'\]"):
        run.append_metrics({**{k: v for k, v in _row(2, 0.1).items() if k != "loss"}, "loos": 0.1})
    reordered = _row(2, 0.1)
    reordered = {"epoch": 2, **{k: v for k, v in reversed(reordered.items()) if k != "epoch"}}
    with pytest.raises(ValueError, match="順序不同"):
        run.append_metrics(reordered)
    with pytest.raises(ValueError, match="第一欄要是 epoch"):
        run.append_metrics({"loss": 0.1, "epoch": 2})
    assert run.metrics()["epoch"].tolist() == [1]   # 報錯時不寫


def test_drop_metrics_after(tmp_path):
    run = TrainRun.create(tmp_path / "run")
    run.drop_metrics_after(3)   # 還沒有 csv：不做事
    for epoch in (1, 2, 3, 4):
        run.append_metrics(_row(epoch, 0.1 * epoch))
    run.drop_metrics_after(2)
    assert run.metrics()["epoch"].tolist() == [1, 2]
    run.append_metrics(_row(3, 0.5))
    assert run.metrics()["loss"].tolist() == [0.1, 0.2, 0.5]


# ---------- 3. 模型檔 ----------

def test_save_and_load_weights(tmp_path):
    run = TrainRun.create(tmp_path / "run")
    assert run.snapshot_epochs() == []
    weights = NETWORK.init_weights(jax.random.key(0))
    for which in (2, 1, 1000, "best"):
        run.save_weights(which, NETWORK, weights, chunk_sizes=CHUNK_SIZES)
    assert run.snapshot_epochs() == [1, 2, 1000]
    loaded = run.weights("best")
    assert loaded.network == NETWORK
    assert loaded.chunk_sizes == CHUNK_SIZES
    np.testing.assert_array_equal(loaded.weights["conv1"], weights["conv1"])
    np.testing.assert_array_equal(run.weights(1000).weights["out"], weights["out"])


def test_missing_weights_messages(tmp_path):
    run = TrainRun.create(tmp_path / "run")
    with pytest.raises(FileNotFoundError, match="沒有 best：第一個 epoch 還沒跑完"):
        run.weights("best")
    with pytest.raises(FileNotFoundError, match="沒有 final：train 沒跑完，連第一個 epoch 都沒跑完"):
        run.weights("final")
    weights = NETWORK.init_weights(jax.random.key(0))
    run.save_weights(2, NETWORK, weights, chunk_sizes=CHUNK_SIZES)
    run.save_weights(4, NETWORK, weights, chunk_sizes=CHUNK_SIZES)
    with pytest.raises(FileNotFoundError, match=r"沒有 epoch 3 的權重快照，有的是 \[2, 4\]"):
        run.weights(3)
    run.save_checkpoint(_checkpoint(weights, completed_epochs=4))
    with pytest.raises(FileNotFoundError, match="checkpoint 完成到第 4 個 epoch"):
        run.weights("final")


# ---------- 4. checkpoint ----------

def _checkpoint(weights, completed_epochs):
    optimizer = optax.adamw(1e-2)
    return Checkpoint(weights=weights, opt_state=optimizer.init(weights), completed_epochs=completed_epochs,
                      best_epoch=1, best_val_accuracy=0.5,
                      capacities={"conv1": LayerCapacity(5, 7, 0), "out": LayerCapacity(1, 1, 0)})


def test_checkpoint(tmp_path):
    run = TrainRun.create(tmp_path / "run")
    with pytest.raises(FileNotFoundError, match="沒有 train_checkpoint.npz"):
        run.completed_epochs()
    weights = NETWORK.init_weights(jax.random.key(0))
    run.save_checkpoint(_checkpoint(weights, completed_epochs=3))
    assert run.completed_epochs() == 3
    loaded = run.load_checkpoint(NETWORK, optax.adamw(1e-2).init(weights))
    assert loaded.completed_epochs == 3
    assert loaded.capacities["conv1"] == LayerCapacity(5, 7, 0)
    run.save_checkpoint(_checkpoint(weights, completed_epochs=4))   # 蓋掉舊的那份
    assert run.completed_epochs() == 4
    assert sorted(p.name for p in run.path.iterdir()) == ["train_checkpoint.npz"]   # 不留暫存檔


# ---------- 5. 執行紀錄 ----------

def test_add_resume_record(tmp_path):
    run = TrainRun.create(tmp_path / "run")
    run.write_record({"note": "基準", "commit": "db45172", "diffs": {"start": ""}})
    run.add_resume_record({"from_epoch": 41, "note": "當機後接著練", "commit": "5ff9199"}, "")
    run.add_resume_record({"from_epoch": 50, "note": "修了 bug", "commit": "84082c1"}, "--- a/x\n+++ b/x\n")
    record = run.record()
    assert list(record) == ["note", "commit", "resumes", "diffs"]
    assert [entry["from_epoch"] for entry in record["resumes"]] == [41, 50]
    assert record["diffs"] == {"start": "", "resume_1": "", "resume_2": "--- a/x\n+++ b/x\n"}
