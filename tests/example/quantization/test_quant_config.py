"""example/quantization/quant_config.py：quant config。

1. 讀寫：configs/quant/b7_fa6_fv0.yaml 讀成 QuantConfig；寫出再讀回相等；register 寫成 {type: …}；
   全部 fixed、不寫 data、batch_size 的 config 寫出時也不出現這兩個 key。
2. 樣本跟寬度寫法配不配：有層寫 measured 要有 data、batch_size；全部 fixed 時寫了任何一個報錯。
3. data 節：剛好一個 split，只收 train、val。
4. 其他欄位：layers 的值要是 QuantSpec；batch_size 範圍；每層規格漏寫欄位由 config 讀取報錯並帶位置。
"""
import dataclasses
from pathlib import Path

import pytest

from example.config import dump_yaml, from_dict, load_yaml, read_config, to_dict
from example.dataset import DataConfig, SplitSampling
from example.quantization.quant_config import QuantConfig
from salt.quant_params import FixedRegister, MeasuredRegister, QuantSpec

B7 = Path(__file__).resolve().parents[3] / "configs" / "quant" / "b7_fa6_fv0.yaml"
VAL = DataConfig(max_events=2000, val=SplitSampling(2000, 0))


def _spec(register):
    return QuantSpec(weight_bits=7, granularity="per_channel", clip_percentile=100.0, f_a=6, f_V=0,
                     round_mode="round", overflow_mode="wrap", register=register)


MEASURED = _spec(MeasuredRegister(extra_bits=0))
FIXED = _spec(FixedRegister(bits=9))


# ---------- 1. 讀寫 ----------

def test_read_b7_fa6_fv0():
    cfg = read_config(B7, QuantConfig)
    assert cfg.data == VAL and cfg.batch_size == 16
    assert cfg.layers == {"conv1": MEASURED, "conv2": MEASURED, "out": MEASURED}
    assert cfg.measured_layers == ("conv1", "conv2", "out")
    assert cfg.split == "val"


def test_write_then_read_back_equal():
    cfg = QuantConfig(data=VAL, batch_size=16, layers={"conv1": MEASURED, "out": FIXED})
    written = to_dict(cfg)
    assert list(written) == ["data", "batch_size", "layers"]
    assert written["layers"]["conv1"]["register"] == {"type": "measured", "extra_bits": 0}
    assert written["layers"]["out"]["register"] == {"type": "fixed", "bits": 9}
    assert from_dict(load_yaml(dump_yaml(written)), QuantConfig) == cfg

    all_fixed = QuantConfig(layers={"conv1": FIXED, "out": FIXED})
    assert list(to_dict(all_fixed)) == ["layers"]
    assert from_dict(load_yaml(dump_yaml(to_dict(all_fixed))), QuantConfig) == all_fixed
    assert all_fixed.measured_layers == () and all_fixed.split is None


# ---------- 2. 樣本跟寬度寫法配不配 ----------

@pytest.mark.parametrize("data, batch_size, layers, match", [
    (None, 16, {"conv1": MEASURED, "out": FIXED}, r"measured 的層（conv1）要用樣本量.*少了 data"),
    (VAL, None, {"conv1": MEASURED, "out": MEASURED}, r"measured 的層（conv1、out）.*少了 batch_size"),
    (None, None, {"conv1": MEASURED}, "少了 data、batch_size"),
    (VAL, 16, {"conv1": FIXED, "out": FIXED}, "都是 fixed，不用樣本量.*多寫了 data、batch_size"),
    (None, 16, {"conv1": FIXED}, "多寫了 batch_size"),
])
def test_samples_match_register_kinds(data, batch_size, layers, match):
    with pytest.raises(ValueError, match=match):
        QuantConfig(data=data, batch_size=batch_size, layers=layers)


# ---------- 3. data 節 ----------

def test_data_one_split_train_or_val():
    train = DataConfig(max_events=2000, train=SplitSampling(500, 3))
    assert QuantConfig(data=train, batch_size=16, layers={"conv1": MEASURED}).split == "train"
    with pytest.raises(ValueError, match=r"剛好寫一個 split.*\['train', 'val'\]"):
        QuantConfig(data=dataclasses.replace(VAL, train=SplitSampling(500, 0)), batch_size=16,
                    layers={"conv1": MEASURED})
    with pytest.raises(ValueError, match="不收 test：test 留給最後評估"):
        QuantConfig(data=DataConfig(max_events=2000, test=SplitSampling(100, 0)), batch_size=16,
                    layers={"conv1": MEASURED})


# ---------- 4. 其他欄位 ----------

def test_field_types_and_ranges():
    with pytest.raises(TypeError, match=r"layers\['out'\] 要是 QuantSpec"):
        QuantConfig(layers={"conv1": FIXED, "out": {"weight_bits": 7}})
    with pytest.raises(TypeError, match="layers 要是「層名 → QuantSpec」的 dict"):
        QuantConfig(layers=[FIXED])
    with pytest.raises(ValueError, match="batch_size 要 ≥ 1"):
        QuantConfig(data=VAL, batch_size=0, layers={"conv1": MEASURED})
    with pytest.raises(TypeError, match="data 要是 DataConfig"):
        QuantConfig(data={"max_events": 2000}, batch_size=16, layers={"conv1": MEASURED})


def test_spec_fields_required_when_reading():
    data = load_yaml(B7.read_text(encoding="utf-8"))
    del data["layers"]["conv2"]["f_V"]
    with pytest.raises(ValueError, match=r"缺必填欄位：layers\.conv2\.f_V"):
        from_dict(data, QuantConfig)
    data = load_yaml(B7.read_text(encoding="utf-8"))
    data["layers"]["out"]["register"] = {"type": "auto"}
    with pytest.raises(ValueError, match=r"layers\.out\.register\.type 要是 \['measured', 'fixed'\]"):
        from_dict(data, QuantConfig)
