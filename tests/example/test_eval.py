"""example/eval.py：eval 入口，整條接起來。

真的 N-MNIST：val 10 筆、每筆取前 300 筆事件，每批 4 筆（最後一批 2 筆）；網路 conv 2 個 channel（stride 2）→
fc out 10 顆不 fire，膜電位回歸；權重是 seed 3 的初始權重。浮點模型檔存 chunk_size conv1 4、out 64；量化模型檔
用全部 fixed 的規格量。整份在 CPU 上跑。
1. 評浮點模型：結果資料夾的檔、config 讀回相同、執行紀錄記 source；逐筆 csv 的標籤是抽到的標籤，分數跟自己用
   整批跑（模型檔的 chunk_size）算的逐位元相同，pred、loss 照解碼規則、cross entropy 算；log 有模型種類、
   chunk_size、抽樣設定，結束那行的準確率、loss 跟 csv 算的一樣。
2. 浮點模型用模型檔裡的 chunk_size 跑：交給整批跑的就是模型檔存的那份。
3. 評量化模型：分數跟自己用整數版整批跑的逐位元相同；log 不印 chunk_size。
4. 建資料夾之前的錯誤不留資料夾：模型檔不存在、不是存讀寫的檔、網路跟資料集對不上、note 空的、cfg 型別不對；
   輸出位置已經存在時不動原本的檔。
5. 命令列層：真的用 python -m example.eval 跑量化模型（在 CPU 上），log 有執行紀錄、網路形狀表，逐筆 csv 跟 3. 相同；
   路徑少給時報錯。
"""
import os
import subprocess
import sys

import jax
import numpy as np
import pytest

import example.eval as eval_entry
from example.config import dump_yaml, to_dict
from example.dataset import DataConfig, SplitSampling, load_samples
from example.eval_metrics import sample_losses
from example.evaluation.eval_config import EvalConfig
from example.evaluation.eval_run import EvalRun
from example.results.record import PROJECT_ROOT
from salt.decoders import MembraneRegression, predict
from salt.layers.conv import ConvConfig
from salt.layers.fc import FCConfig
from salt.network import Network
from salt.quant_params import FixedRegister, QuantSpec
from salt.quantize.quantize import quantize
from salt.run.batches import float_run_batches, int_run_batches
from salt.run.capacity import CapacityHandler
from salt.saving import load_model, load_quant_model, save_model, save_quant_model

CONV = ConvConfig(channels=2, kernel=3, stride=2, padding=1, tau=16.0, v_th=1.0, fires=True, alpha=2.0, init_k=5.0)
OUT = FCConfig(name="out", neurons=10, tau=16.0, fires=False, init_k=5.0)
NETWORK = Network((2, 34, 34), [CONV, OUT], MembraneRegression())
CHUNK_SIZES = {"conv1": 4, "out": 64}
CFG = EvalConfig(data=DataConfig(max_events=300, val=SplitSampling(10, 0)), batch_size=4)


def _spec(overflow_mode):
    return QuantSpec(weight_bits=7, granularity="per_channel", clip_percentile=100.0, f_a=6, f_V=0,
                     round_mode="round", overflow_mode=overflow_mode, register=FixedRegister(bits=16))


SPECS = {"conv1": _spec("wrap"), "out": _spec("saturate")}


@pytest.fixture(autouse=True)
def _on_cpu():
    with jax.default_device(jax.devices("cpu")[0]):
        yield


def _weights(network):
    return network.init_weights(jax.random.key(3))


@pytest.fixture(scope="module")
def model_paths(tmp_path_factory):
    """(浮點模型檔, 量化模型檔)。"""
    folder = tmp_path_factory.mktemp("models")
    with jax.default_device(jax.devices("cpu")[0]):
        save_model(folder / "best.npz", NETWORK, _weights(NETWORK), chunk_sizes=CHUNK_SIZES)
        save_quant_model(folder / "quantized_model.npz", NETWORK, quantize(NETWORK, _weights(NETWORK), SPECS))
    return folder / "best.npz", folder / "quantized_model.npz"


def _run_eval(model_path, name):
    out_dir = model_path.parent / name
    with jax.default_device(jax.devices("cpu")[0]):
        eval_entry.run_eval(model_path, CFG, out_dir, f"評{name}")
    return EvalRun(out_dir)


@pytest.fixture(scope="module")
def float_run(model_paths):
    return _run_eval(model_paths[0], "eval_float")


@pytest.fixture(scope="module")
def quant_run(model_paths):
    return _run_eval(model_paths[1], "eval_quant")


def _batch_scores(events, output):
    return output.scores


def _assert_predictions(predictions, scores):
    """逐筆 csv 的標籤是抽到的標籤，分數逐位元相同，pred、loss 照分數算。"""
    labels = load_samples(NETWORK, CFG.data, "val").labels
    np.testing.assert_array_equal(predictions.labels, labels)
    np.testing.assert_array_equal(predictions.scores.view(np.uint32), scores.astype(np.float32).view(np.uint32))
    np.testing.assert_array_equal(predictions.preds, np.asarray(predict(scores)))
    np.testing.assert_array_equal(predictions.losses, np.asarray(sample_losses(scores, labels)))


# ---------- 1. 評浮點模型 ----------

def test_float_run_files(float_run, model_paths):
    assert sorted(p.name for p in float_run.path.iterdir()) == [
        "eval.log", "eval_config.yaml", "eval_predictions.csv", "eval_record.yaml"]
    assert float_run.config() == CFG
    record = float_run.record()
    assert record["note"] == "評eval_float"
    assert record["source"] == str(model_paths[0])


def test_float_run_predictions(float_run, model_paths):
    saved = load_model(model_paths[0])
    events = load_samples(NETWORK, CFG.data, "val").events
    parts = float_run_batches(CapacityHandler(NETWORK), saved.weights, events, batch_size=4, compute=_batch_scores,
                              chunk_sizes=CHUNK_SIZES)
    _assert_predictions(float_run.predictions(), np.concatenate(parts))


def test_float_run_log(float_run):
    predictions = float_run.predictions()
    accuracy = np.mean(predictions.preds == predictions.labels)
    log = float_run.log_path.read_text(encoding="utf-8")
    for text in ("執行紀錄：", "source: ", "網路：", "模型：浮點；chunk_size 照模型檔（train 用的）：conv1 4、out 64",
                 "抽樣：val 10 筆（seed 0，每筆取前 300 筆事件），每批 4 筆",
                 f"結束：accuracy {accuracy:.4f}  loss {np.mean(predictions.losses):.4f}  跑網路 "):
        assert text in log
    assert "diffs" not in log


# ---------- 2. 浮點模型用模型檔裡的 chunk_size ----------

def test_float_model_uses_saved_chunk_sizes(model_paths, tmp_path, monkeypatch):
    calls = []

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return float_run_batches(*args, **kwargs)

    monkeypatch.setattr(eval_entry, "float_run_batches", spy)
    eval_entry.run_eval(model_paths[0], CFG, tmp_path / "eval", "看 chunk_size")
    assert [(call["chunk_sizes"], call["batch_size"]) for call in calls] == [(CHUNK_SIZES, 4)]


# ---------- 3. 評量化模型 ----------

def test_quant_run(quant_run, model_paths):
    assert quant_run.record()["source"] == str(model_paths[1])
    saved = load_quant_model(model_paths[1])
    events = load_samples(NETWORK, CFG.data, "val").events
    parts = int_run_batches(CapacityHandler(NETWORK), saved.params, events, batch_size=4, compute=_batch_scores)
    _assert_predictions(quant_run.predictions(), np.concatenate(parts))
    log = quant_run.log_path.read_text(encoding="utf-8")
    assert "模型：量化" in log and "chunk_size" not in log and "結束：accuracy" in log


# ---------- 4. 建資料夾之前的錯誤 ----------

def test_errors_before_creating_folder(model_paths, tmp_path):
    out_dir = tmp_path / "eval"
    with pytest.raises(FileNotFoundError):
        eval_entry.run_eval(tmp_path / "nothing.npz", CFG, out_dir, "模型檔打錯")

    other_npz = tmp_path / "other.npz"
    np.savez(other_npz, weights=np.zeros(3))
    with pytest.raises(ValueError, match="不是存讀寫的檔"):
        eval_entry.run_eval(other_npz, CFG, out_dir, "不是模型檔")

    wrong_shape = Network((2, 40, 40), [CONV, OUT], MembraneRegression())
    wrong_shape_path = tmp_path / "wrong_shape.npz"
    save_model(wrong_shape_path, wrong_shape, _weights(wrong_shape), chunk_sizes=CHUNK_SIZES)
    with pytest.raises(ValueError, match=r"跟 N-MNIST 的 \(2, 34, 34\) 對不上"):
        eval_entry.run_eval(wrong_shape_path, CFG, out_dir, "形狀跟資料集對不上")

    with pytest.raises(ValueError, match="note"):
        eval_entry.run_eval(model_paths[0], CFG, out_dir, " ")
    with pytest.raises(TypeError, match="cfg 要是 EvalConfig"):
        eval_entry.run_eval(model_paths[0], to_dict(CFG), out_dir, "給了 dict")
    assert not out_dir.exists()


def test_existing_output_fails(float_run, model_paths):
    before = float_run.record()
    with pytest.raises(FileExistsError, match="已經存在"):
        eval_entry.run_eval(model_paths[0], CFG, float_run.path, "打錯位置")
    assert float_run.record() == before


# ---------- 5. 命令列層 ----------

def test_command_line_run(quant_run, model_paths, tmp_path):
    config_path = tmp_path / "val_10.yaml"
    config_path.write_text(dump_yaml(to_dict(CFG)), encoding="utf-8")
    out_dir = tmp_path / "eval_cli"
    result = subprocess.run(
        [sys.executable, "-m", "example.eval", str(model_paths[1]), str(config_path), str(out_dir),
         "--note", "命令列跑的測試"],
        cwd=PROJECT_ROOT, env={**os.environ, "JAX_PLATFORMS": "cpu"}, capture_output=True, text=True,
        encoding="utf-8")
    assert result.returncode == 0, result.stderr
    run = EvalRun(out_dir)
    log = run.log_path.read_text(encoding="utf-8")
    for text in ("執行紀錄：", "note: 命令列跑的測試", "網路：", "模型：量化", "結束：accuracy"):
        assert text in log
    assert run.predictions_path.read_text(encoding="utf-8") == quant_run.predictions_path.read_text(encoding="utf-8")


def test_command_line_errors(capsys):
    with pytest.raises(SystemExit):
        eval_entry.main(["best.npz", "configs/eval/test_all.yaml", "--note", "少了輸出位置"])
    assert "輸出位置" in capsys.readouterr().err
