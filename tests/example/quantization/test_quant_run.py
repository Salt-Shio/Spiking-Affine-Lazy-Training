"""example/quantization/quant_run.py：quant 的結果資料夾。

1. 檔名：quant_ 前綴，量化模型檔 quantized_model.npz。
2. 量化模型檔：存了讀回相同；還沒存時報找不到檔。
3. config：寫出再讀回相等；把 train 的資料夾當 quant 開，讀 config 時報找不到檔，不會讀錯別人的 config。
"""
import numpy as np
import pytest

from example.dataset import DataConfig, SplitSampling
from example.quantization.quant_config import QuantConfig
from example.quantization.quant_run import QuantRun
from example.training.train_run import TrainRun
from salt.decoders import MembraneRegression
from salt.layers.conv import ConvConfig
from salt.layers.fc import FCConfig
from salt.network import Network
from salt.quant_params import FixedRegister, MeasuredRegister, QuantSpec, make_quant_params

NETWORK = Network((1, 3, 3), [
    ConvConfig(channels=1, kernel=2, stride=1, padding=0, tau=2.0, v_th=0.5, fires=True, alpha=2.0, init_k=1.0),
    FCConfig(name="out", neurons=2, tau=2.0, fires=False, init_k=1.0)], MembraneRegression())


def _spec(register):
    return QuantSpec(weight_bits=5, granularity="per_channel", clip_percentile=100.0, f_a=4, f_V=0,
                     round_mode="round", overflow_mode="wrap", register=register)


PARAMS = {"conv1": make_quant_params(_spec(FixedRegister(bits=8)), register_bits=8, weight_codes=[[6, 2, 3, 8]],
                                     scales=[0.1], decay_table=[8, 4], v_th=[5]),
          "out": make_quant_params(_spec(MeasuredRegister(extra_bits=0)), register_bits=9,
                                   weight_codes=[[15, -10, 5, 3], [-5, 10, -15, 7]], scales=[0.05, 0.02],
                                   decay_table=[8, 4], v_th=None)}


# ---------- 1. 檔名 ----------

def test_paths(tmp_path):
    run = QuantRun.create(tmp_path / "quant_b7")
    assert run.config_path.name == "quant_config.yaml"
    assert run.record_path.name == "quant_record.yaml"
    assert run.log_path.name == "quant.log"
    assert run.quantized_model_path == run.path / "quantized_model.npz"


# ---------- 2. 量化模型檔 ----------

def test_quantized_model_round_trip(tmp_path):
    run = QuantRun.create(tmp_path / "quant_b7")
    with pytest.raises(FileNotFoundError, match="沒有 quantized_model.npz"):
        run.quantized_model()
    run.save_quantized_model(NETWORK, PARAMS)
    model = QuantRun(run.path).quantized_model()
    assert model.network == NETWORK
    for name in NETWORK.names:
        assert model.params[name].spec == PARAMS[name].spec
        assert model.params[name].register_bits == PARAMS[name].register_bits
        np.testing.assert_array_equal(model.params[name].weight_codes, PARAMS[name].weight_codes)
    assert sorted(p.name for p in run.path.iterdir()) == ["quantized_model.npz"]   # 不留暫存檔


# ---------- 3. config ----------

def test_config_round_trip_and_wrong_folder(tmp_path):
    run = QuantRun.create(tmp_path / "quant_b7")
    cfg = QuantConfig(data=DataConfig(max_events=2000, val=SplitSampling(2000, 0)), batch_size=16,
                      layers={"conv1": _spec(MeasuredRegister(extra_bits=1)), "out": _spec(FixedRegister(bits=9))})
    run.write_config(cfg)
    assert run.config() == cfg

    train_dir = TrainRun.create(tmp_path / "scale_10k").path
    with pytest.raises(FileNotFoundError, match="不是 quant 的結果資料夾"):
        QuantRun(train_dir).config()
