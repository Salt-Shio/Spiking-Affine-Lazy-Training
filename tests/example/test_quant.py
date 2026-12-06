"""example/quant.py：quant 入口，整條接起來。

真的 N-MNIST：val 10 筆、每筆取前 300 筆事件；網路 conv 2 個 channel（stride 2）→ fc out 10 顆不 fire，膜電位回歸；
權重是 seed 3 的初始權重，存成模型檔交給 quant。整份在 CPU 上跑。
1. 有 measured 的層：結果資料夾的檔、config 讀回相同、執行紀錄記 source；量化模型檔跟自己呼叫 salt 的 quantize
   （同樣的樣本、每批筆數）逐位元相同；log 有執行紀錄、網路形狀表、抽樣設定、每層寬度表。
2. 全部 fixed：不抽樣（抽樣函式一呼叫就報錯）；量化模型檔跟不給樣本呼叫 quantize 相同。
3. 建資料夾之前的錯誤不留資料夾：模型檔不存在、給的是量化模型檔、layers 的層名對不上、網路跟資料集對不上、
   note 空的、cfg 型別不對；輸出位置已經存在時不動原本的檔。
4. 建資料夾之後的錯誤：traceback 進 log、原樣丟出。
5. 命令列層：真的用 python -m example.quant 跑（在 CPU 上），log 有執行紀錄、網路形狀表（模組的 __name__ 是
   __main__，import 進來測時碰不到），量化模型檔跟 1. 相同；路徑少給、沒有 --note 時報錯。
"""
import os
import subprocess
import sys

import jax
import numpy as np
import pytest

import example.quant as quant_entry
from example.config import dump_yaml, to_dict
from example.dataset import DataConfig, SplitSampling, load_samples
from example.quantization.quant_config import QuantConfig
from example.quantization.quant_run import QuantRun
from example.results.record import PROJECT_ROOT
from salt.decoders import MembraneRegression
from salt.layers.conv import ConvConfig
from salt.layers.fc import FCConfig
from salt.network import Network
from salt.quant_params import FixedRegister, MeasuredRegister, QuantSpec
from salt.quantize.quantize import quantize
from salt.run.capacity import CapacityHandler
from salt.saving import save_model, save_quant_model

CONV = ConvConfig(channels=2, kernel=3, stride=2, padding=1, tau=16.0, v_th=1.0, fires=True, alpha=2.0, init_k=5.0)
OUT = FCConfig(name="out", neurons=10, tau=16.0, fires=False, init_k=5.0)
NETWORK = Network((2, 34, 34), [CONV, OUT], MembraneRegression())
CHUNK_SIZES = {"conv1": 4, "out": 64}
DATA = DataConfig(max_events=300, val=SplitSampling(10, 0))


def _spec(register, overflow_mode="wrap"):
    return QuantSpec(weight_bits=7, granularity="per_channel", clip_percentile=100.0, f_a=6, f_V=0,
                     round_mode="round", overflow_mode=overflow_mode, register=register)


MEASURED_CFG = QuantConfig(data=DATA, batch_size=4, layers={"conv1": _spec(MeasuredRegister(extra_bits=1)),
                                                            "out": _spec(MeasuredRegister(extra_bits=0))})
FIXED_CFG = QuantConfig(layers={"conv1": _spec(FixedRegister(bits=16)),
                                "out": _spec(FixedRegister(bits=16), overflow_mode="saturate")})


@pytest.fixture(autouse=True)
def _on_cpu():
    with jax.default_device(jax.devices("cpu")[0]):
        yield


def _weights(network):
    return network.init_weights(jax.random.key(3))


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("train") / "best.npz"
    with jax.default_device(jax.devices("cpu")[0]):
        save_model(path, NETWORK, _weights(NETWORK), chunk_sizes=CHUNK_SIZES)
    return path


@pytest.fixture(scope="module")
def measured_run(model_path):
    out_dir = model_path.parent / "quant_measured"
    with jax.default_device(jax.devices("cpu")[0]):
        quant_entry.run_quant(model_path, MEASURED_CFG, out_dir, "量寬度的測試")
    return QuantRun(out_dir)


def _assert_same_params(got, expected):
    assert list(got) == list(expected)
    for name in expected:
        assert got[name].spec == expected[name].spec
        assert got[name].register_bits == expected[name].register_bits
        got_leaves, expected_leaves = jax.tree.leaves(got[name]), jax.tree.leaves(expected[name])
        assert len(got_leaves) == len(expected_leaves)
        for got_leaf, expected_leaf in zip(got_leaves, expected_leaves):
            np.testing.assert_array_equal(np.asarray(got_leaf), np.asarray(expected_leaf))


# ---------- 1. 有 measured 的層 ----------

def test_measured_run_files(measured_run, model_path):
    assert sorted(p.name for p in measured_run.path.iterdir()) == [
        "quant.log", "quant_config.yaml", "quant_record.yaml", "quantized_model.npz"]
    assert measured_run.config() == MEASURED_CFG
    record = measured_run.record()
    assert record["note"] == "量寬度的測試"
    assert record["source"] == str(model_path)
    assert list(record)[-1] == "diffs"


def test_measured_run_same_as_calling_salt(measured_run):
    samples = load_samples(NETWORK, DATA, "val")
    expected = quantize(NETWORK, _weights(NETWORK), MEASURED_CFG.layers, samples.events,
                        handler=CapacityHandler(NETWORK), batch_size=4)
    model = measured_run.quantized_model()
    assert model.network == NETWORK
    _assert_same_params(model.params, expected)


def test_measured_run_log(measured_run):
    log = measured_run.log_path.read_text(encoding="utf-8")
    for text in ("執行紀錄：", "note: 量寬度的測試", "source: ", "網路：", "解碼：membrane_regression，10 類",
                 "量暫存器寬度：val 10 筆（seed 0，每筆取前 300 筆事件），每批 4 筆", "每層暫存器寬度：",
                 "measured，extra 1", "量化模型檔："):
        assert text in log
    assert "diffs" not in log


# ---------- 2. 全部 fixed ----------

def test_all_fixed_reads_no_data(model_path, tmp_path, monkeypatch):
    def no_sampling(*args, **kwargs):
        raise AssertionError("全部 fixed 時不該抽樣")

    monkeypatch.setattr(quant_entry, "load_samples", no_sampling)
    quant_entry.run_quant(model_path, FIXED_CFG, tmp_path / "quant_fixed", "全部 fixed")
    run = QuantRun(tmp_path / "quant_fixed")
    _assert_same_params(run.quantized_model().params, quantize(NETWORK, _weights(NETWORK), FIXED_CFG.layers))
    log = run.log_path.read_text(encoding="utf-8")
    assert "每層的暫存器寬度都直接指定（fixed），不用樣本量" in log
    assert "量暫存器寬度：" not in log


# ---------- 3. 建資料夾之前的錯誤 ----------

def test_errors_before_creating_folder(model_path, tmp_path):
    out_dir = tmp_path / "quant"
    with pytest.raises(FileNotFoundError):
        quant_entry.run_quant(tmp_path / "nothing.npz", MEASURED_CFG, out_dir, "模型檔打錯")

    quant_model_path = tmp_path / "quantized_model.npz"
    save_quant_model(quant_model_path, NETWORK, quantize(NETWORK, _weights(NETWORK), FIXED_CFG.layers))
    with pytest.raises(ValueError, match="是量化模型檔，要用 load_quant_model 讀"):
        quant_entry.run_quant(quant_model_path, MEASURED_CFG, out_dir, "給了量化模型檔")

    wrong_names = QuantConfig(data=DATA, batch_size=4, layers={"conv1": MEASURED_CFG.layers["conv1"],
                                                               "fc1": MEASURED_CFG.layers["out"]})
    with pytest.raises(ValueError, match=r"layers 的層名要剛好是 \['conv1', 'out'\]，少了 \['out'\]、多了 \['fc1'\]"):
        quant_entry.run_quant(model_path, wrong_names, out_dir, "層名寫錯")

    wrong_shape = Network((2, 40, 40), [CONV, OUT], MembraneRegression())
    wrong_shape_path = tmp_path / "wrong_shape.npz"
    save_model(wrong_shape_path, wrong_shape, _weights(wrong_shape), chunk_sizes=CHUNK_SIZES)
    with pytest.raises(ValueError, match=r"跟 N-MNIST 的 \(2, 34, 34\) 對不上"):
        quant_entry.run_quant(wrong_shape_path, MEASURED_CFG, out_dir, "形狀跟資料集對不上")

    with pytest.raises(ValueError, match="note"):
        quant_entry.run_quant(model_path, MEASURED_CFG, out_dir, "")
    with pytest.raises(TypeError, match="cfg 要是 QuantConfig"):
        quant_entry.run_quant(model_path, to_dict(MEASURED_CFG), out_dir, "給了 dict")
    assert not out_dir.exists()


def test_existing_output_fails(measured_run, model_path):
    before = measured_run.record()
    with pytest.raises(FileExistsError, match="已經存在"):
        quant_entry.run_quant(model_path, MEASURED_CFG, measured_run.path, "打錯位置")
    assert measured_run.record() == before


# ---------- 4. 建資料夾之後的錯誤 ----------

def test_error_after_creating_folder_goes_into_log(model_path, tmp_path, monkeypatch):
    def broken_quantize(*args, **kwargs):
        raise RuntimeError("量化時出錯")

    monkeypatch.setattr(quant_entry, "quantize", broken_quantize)
    with pytest.raises(RuntimeError, match="量化時出錯"):
        quant_entry.run_quant(model_path, FIXED_CFG, tmp_path / "quant", "會出錯的 run")
    run = QuantRun(tmp_path / "quant")
    assert "RuntimeError: 量化時出錯" in run.log_path.read_text(encoding="utf-8")
    assert not run.quantized_model_path.exists()


# ---------- 5. 命令列層 ----------

def test_command_line_run(measured_run, model_path, tmp_path):
    config_path = tmp_path / "measured.yaml"
    config_path.write_text(dump_yaml(to_dict(MEASURED_CFG)), encoding="utf-8")
    out_dir = tmp_path / "quant_cli"
    result = subprocess.run(
        [sys.executable, "-m", "example.quant", str(model_path), str(config_path), str(out_dir),
         "--note", "命令列跑的測試"],
        cwd=PROJECT_ROOT, env={**os.environ, "JAX_PLATFORMS": "cpu"}, capture_output=True, text=True,
        encoding="utf-8")
    assert result.returncode == 0, result.stderr
    run = QuantRun(out_dir)
    log = run.log_path.read_text(encoding="utf-8")
    for text in ("執行紀錄：", "note: 命令列跑的測試", "網路：", "量暫存器寬度：", "每層暫存器寬度：", "量化模型檔："):
        assert text in log
    _assert_same_params(run.quantized_model().params, measured_run.quantized_model().params)


def test_command_line_errors(capsys):
    with pytest.raises(SystemExit):
        quant_entry.main(["best.npz", "configs/quant/b7_fa6_fv0.yaml", "--note", "少了輸出位置"])
    assert "輸出位置" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        quant_entry.main(["best.npz", "configs/quant/b7_fa6_fv0.yaml", "experiments/a/quant"])   # 沒有 --note
