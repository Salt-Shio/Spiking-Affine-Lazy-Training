"""example/config.py：config 讀取的通用轉換、YAML 讀寫。

1. 每種型別的規則：用小的 dataclass，一條規則一個測試；錯誤訊息帶位置。
2. 可以選種類的欄位：model 節轉成 salt 的 Network、quant 的每層規格轉成 QuantSpec；種類名不認得、沒寫 type 報錯；
   建好的物件檢查值時報的錯前面加上位置。
3. 物件 → dict → YAML → 讀回：得到相等的物件；值是 None、預設也是 None 的欄位不寫；YAML 的寫法。
4. YAML：重複的 key、<< 合併報錯；讀檔。
"""
from dataclasses import dataclass
from typing import Literal

import pytest

from example.config import dump_yaml, from_dict, load_yaml, read_config, to_dict
from salt.decoders import MembraneRegression, Population, Rate
from salt.layers.conv import ConvConfig
from salt.layers.fc import FCConfig
from salt.network import Network
from salt.quant_params import FixedRegister, MeasuredRegister, QuantSpec

# 系統架構.md 第 9 項 train config 的 model 節
MODEL_YAML = """
input_shape: [2, 34, 34]
layer_configs:
  - {type: conv, channels: 8,  kernel: 3, stride: 2, padding: 1, tau: 16.0, v_th: 1.0, fires: true, alpha: 2.0, init_k: 5.0}
  - {type: conv, channels: 16, kernel: 3, stride: 2, padding: 1, tau: 16.0, v_th: 1.0, fires: true, alpha: 2.0, init_k: 5.0}
  - {type: fc, name: out, neurons: 10, tau: 16.0, fires: false, init_k: 5.0}
decoder: {type: membrane_regression}
"""


def _conv(channels):
    return ConvConfig(channels=channels, kernel=3, stride=2, padding=1, tau=16.0, v_th=1.0, fires=True,
                      alpha=2.0, init_k=5.0)


MODEL = Network((2, 34, 34), [_conv(8), _conv(16), FCConfig(name="out", neurons=10, tau=16.0, fires=False, init_k=5.0)],
                MembraneRegression())


@dataclass(frozen=True)
class _Inner:
    x: int


@dataclass(frozen=True)
class _Fields:
    count: int
    rate: float
    on: bool
    label: str
    mode: Literal["round", "truncate"]
    shape: tuple[int, ...]
    per_layer: dict[str, int]
    inner: _Inner
    items: list[_Inner]
    note: str | None = None


_GOOD = {"count": 3, "rate": 0.5, "on": True, "label": "a", "mode": "round", "shape": [2, 3],
         "per_layer": {"conv1": 4, "out": 1}, "inner": {"x": 1}, "items": [{"x": 1}, {"x": 2}]}


def _with(**changes):
    return {**_GOOD, **changes}


# ---------- 1. 每種型別的規則 ----------

def test_converts_every_kind_of_field():
    fields = from_dict(_GOOD, _Fields)
    assert fields == _Fields(count=3, rate=0.5, on=True, label="a", mode="round", shape=(2, 3),
                             per_layer={"conv1": 4, "out": 1}, inner=_Inner(1), items=[_Inner(1), _Inner(2)])
    assert type(fields.shape) is tuple


def test_field_with_default_can_be_left_out_or_written():
    assert from_dict(_GOOD, _Fields).note is None
    assert from_dict(_with(note="試試看"), _Fields).note == "試試看"


@pytest.mark.parametrize("value", [3.0, True, "3"])
def test_int_field_rejects_float_bool_and_string(value):
    with pytest.raises(ValueError, match=r"count 要是整數"):
        from_dict(_with(count=value), _Fields)


def test_float_field_accepts_int_as_float():
    rate = from_dict(_with(rate=2), _Fields).rate
    assert rate == 2.0 and type(rate) is float


def test_float_field_rejects_numeric_string_with_yaml_hint():
    """PyYAML 照 YAML 1.1 把 5e-3 讀成字串；錯誤訊息提示要寫 5.0e-3。"""
    data = load_yaml("rate: 5e-3")
    assert data == {"rate": "5e-3"}
    with pytest.raises(ValueError, match=r"rate 要是數字，拿到字串 '5e-3'.*5\.0e-3"):
        from_dict(_with(rate=data["rate"]), _Fields)


@pytest.mark.parametrize("value", [True, "abc", None])
def test_float_field_rejects_bool_string_and_none(value):
    with pytest.raises(ValueError, match=r"rate 要是數字"):
        from_dict(_with(rate=value), _Fields)


def test_bool_str_literal_rules():
    with pytest.raises(ValueError, match=r"on 要是布林"):
        from_dict(_with(on=1), _Fields)
    with pytest.raises(ValueError, match=r"label 要是字串"):
        from_dict(_with(label=3), _Fields)
    with pytest.raises(ValueError, match=r"mode 要是 \['round', 'truncate'\] 其中一個，拿到 'floor'"):
        from_dict(_with(mode="floor"), _Fields)


def test_list_and_mapping_rules_report_position():
    with pytest.raises(ValueError, match=r"shape 要是列表"):
        from_dict(_with(shape=3), _Fields)
    with pytest.raises(ValueError, match=r"shape\[1\] 要是整數"):
        from_dict(_with(shape=[2, 3.5]), _Fields)
    with pytest.raises(ValueError, match=r"per_layer\.out 要是整數"):
        from_dict(_with(per_layer={"conv1": 4, "out": "1"}), _Fields)
    with pytest.raises(ValueError, match=r"per_layer 的 key 要是字串"):
        from_dict(_with(per_layer={1: 4}), _Fields)


def test_unknown_key_reports_full_position():
    with pytest.raises(ValueError, match=r"不認得的 key：items\[1\]\.kernal"):
        from_dict(_with(items=[{"x": 1}, {"x": 2, "kernal": 3}]), _Fields)
    with pytest.raises(ValueError, match=r"不認得的 key：cuont"):
        from_dict(_with(cuont=3), _Fields)


def test_missing_required_field_reports_position():
    with pytest.raises(ValueError, match=r"缺必填欄位：inner\.x"):
        from_dict(_with(inner={}), _Fields)
    data = dict(_GOOD)
    del data["count"]
    with pytest.raises(ValueError, match=r"缺必填欄位：count"):
        from_dict(data, _Fields)


def test_section_must_be_a_mapping():
    with pytest.raises(ValueError, match=r"inner 要是「key: 值」的表"):
        from_dict(_with(inner=[1]), _Fields)
    with pytest.raises(ValueError, match=r"最上層 要是「key: 值」的表"):
        from_dict(None, _Fields)


# ---------- 2. 可以選種類的欄位 ----------

def test_model_section_becomes_network():
    """model 節照 Network 的建構參數轉：層設定查 LAYER_TYPES、解碼方式查 DECODER_TYPES，建網路時接上形狀。"""
    network = from_dict(load_yaml(MODEL_YAML), Network)
    assert network == MODEL
    assert network.names == ("conv1", "conv2", "out")
    assert [layer.output_shape for layer in network.layers] == [(8, 17, 17), (16, 9, 9), (10,)]


def test_population_decoder_with_field():
    data = load_yaml(MODEL_YAML)
    data["layer_configs"][2] = {"type": "fc", "name": "out", "neurons": 50, "tau": 16.0, "fires": True,
                                "v_th": 1.0, "alpha": 2.0, "init_k": 5.0}
    data["decoder"] = {"type": "population", "group_size": 5}
    network = from_dict(data, Network)
    assert network.decoder == Population(group_size=5)
    assert network.n_classes == 10


def test_quant_spec_register_types():
    spec = {"weight_bits": 7, "granularity": "per_channel", "clip_percentile": 100, "f_a": 6, "f_V": 0,
            "round_mode": "round", "overflow_mode": "wrap"}
    measured = from_dict({**spec, "register": {"type": "measured", "extra_bits": 1}}, QuantSpec)
    fixed = from_dict({**spec, "register": {"type": "fixed", "bits": 9}}, QuantSpec)
    assert measured.register == MeasuredRegister(extra_bits=1)
    assert fixed.register == FixedRegister(bits=9)
    assert measured.clip_percentile == 100.0 and type(measured.clip_percentile) is float


def test_unknown_or_missing_type_name():
    data = load_yaml(MODEL_YAML)
    data["layer_configs"][1]["type"] = "pool"
    with pytest.raises(ValueError, match=r"layer_configs\[1\]\.type 要是 \['conv', 'fc'\] 其中一個，拿到 'pool'"):
        from_dict(data, Network)
    data = load_yaml(MODEL_YAML)
    data["decoder"] = {}
    with pytest.raises(ValueError, match=r"decoder 要寫成 \{type: 種類名, …\}"):
        from_dict(data, Network)


def test_type_key_in_plain_section_is_unknown():
    with pytest.raises(ValueError, match=r"不認得的 key：inner\.type"):
        from_dict(_with(inner={"type": "a", "x": 1}), _Fields)


def test_object_check_error_gets_position():
    """建好的物件自己檢查值，報的錯原樣的型別再丟出，前面加上位置。"""
    data = load_yaml(MODEL_YAML)
    data["layer_configs"][0]["channels"] = 0
    with pytest.raises(ValueError, match=r"^layer_configs\[0\]：channels 要 ≥ 1，拿到 0"):
        from_dict(data, Network)
    data = load_yaml(MODEL_YAML)
    data["layer_configs"][2]["v_th"] = 1.0   # 不 fire 的層寫了 v_th
    with pytest.raises(ValueError, match=r"^layer_configs\[2\]：不 fire 的層不寫 v_th"):
        from_dict(data, Network)
    data = load_yaml(MODEL_YAML)
    data["decoder"] = {"type": "rate"}       # 頻率解碼配不 fire 的最後一層：Network 建立時報錯
    with pytest.raises(ValueError, match=r"^最上層：.*最後一層要會 fire"):
        from_dict(data, Network)


def test_target_must_be_dataclass():
    with pytest.raises(TypeError, match="要是 dataclass"):
        from_dict({}, dict)


# ---------- 3. 物件 → dict → YAML → 讀回 ----------

def test_network_to_dict():
    """種類名寫成 type；值是 None、預設也是 None 的欄位（沒取名的層的 name、不 fire 的層的 v_th、alpha）不寫。"""
    data = to_dict(MODEL)
    assert list(data) == ["input_shape", "layer_configs", "decoder"]
    assert data["input_shape"] == [2, 34, 34]
    assert data["layer_configs"][0] == {"type": "conv", "channels": 8, "kernel": 3, "stride": 2, "padding": 1,
                                        "tau": 16.0, "fires": True, "v_th": 1.0, "alpha": 2.0, "init_k": 5.0}
    assert data["layer_configs"][2] == {"type": "fc", "neurons": 10, "tau": 16.0, "fires": False, "init_k": 5.0,
                                        "name": "out"}
    assert data["decoder"] == {"type": "membrane_regression"}


@pytest.mark.parametrize("obj, cls", [
    (MODEL, Network),
    (Network((2, 34, 34), [_conv(4), FCConfig(neurons=50, tau=8.0, fires=True, v_th=0.5, alpha=1.0, init_k=2.0)],
             Population(group_size=5)), Network),
    (QuantSpec(weight_bits=7, granularity="per_tensor", clip_percentile=99.5, f_a=6, f_V=2, round_mode="truncate",
               overflow_mode="saturate", register=FixedRegister(bits=9)), QuantSpec),
    (_Fields(count=3, rate=1e-8, on=False, label="中文", mode="truncate", shape=(), per_layer={},
             inner=_Inner(0), items=[], note="兩行\n說明"), _Fields),
])
def test_yaml_round_trip_gives_equal_object(obj, cls):
    assert from_dict(load_yaml(dump_yaml(to_dict(obj))), cls) == obj


def test_dump_yaml_layout():
    """dict 展開；只有純量的列表寫成一行；有換行的字串用 | 區塊；中文原樣寫出。"""
    text = dump_yaml({"input_shape": [2, 34, 34], "changed_files": [], "note": "中文",
                      "diffs": {"start": "-a = 1\n+a = 2\n"}})
    assert text == ("input_shape: [2, 34, 34]\n"
                    "changed_files: []\n"
                    "note: 中文\n"
                    "diffs:\n"
                    "  start: |\n"
                    "    -a = 1\n"
                    "    +a = 2\n")


def test_to_dict_rejects_type_not_in_table():
    @dataclass(frozen=True)
    class Pool:
        size: int

    network = Network((1, 4, 4), [_conv(2)], Rate())
    object.__setattr__(network, "layer_configs", (Pool(2),))
    with pytest.raises(TypeError, match=r"Pool 不在對照表 \['conv', 'fc'\] 裡"):
        to_dict(network)
    with pytest.raises(TypeError, match="吃 dataclass 的物件"):
        to_dict({"a": 1})


# ---------- 4. YAML ----------

def test_duplicate_key_is_rejected():
    with pytest.raises(ValueError, match=r"第 3 行的 key 'seed' 重複"):
        load_yaml("train:\n  seed: 0\n  seed: 1\n")


@pytest.mark.parametrize("text", [
    "base: &b {n_samples: 10, seed: 0}\nval:\n  <<: *b\n",
    "base: &b {n_samples: 10, seed: 0}\nval:\n  <<: *b\n  seed: 1\n",   # 合併後再覆蓋
])
def test_merge_key_is_rejected(text):
    with pytest.raises(ValueError, match=r"第 3 行用了 << 合併"):
        load_yaml(text)


def test_read_config(tmp_path):
    path = tmp_path / "model.yaml"
    path.write_text(MODEL_YAML, encoding="utf-8")
    assert read_config(path, Network) == MODEL
