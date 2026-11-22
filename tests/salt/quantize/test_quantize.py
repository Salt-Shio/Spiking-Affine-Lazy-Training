"""salt/quantize/quantize.py、measure.py：量化轉換整條路，轉換 → 量暫存器寬度 → 建量化參數。

網路：輸入 1×3×3，conv1（1 個 channel、kernel 2、stride 1，會 fire，v_th 0.2）→ fc1 2 顆不 fire，膜電位回歸。
規格：weight_bits 5（碼 −15 ~ 15）、per_channel、f_a 4、f_V 0。權重碼 conv1 [15, 5, 10, 15]（縮放倍率 0.01、門檻 20），
fc1 [[15, −10, 5, 3], [−5, 10, −15, 7]]（縮放倍率 0.02）；8 筆隨機事件。
答案：測試自己照規格建量化參數（measured 的層開 30 位元、fixed 的層照指定的寬度），容量夠大直接呼叫整數版，
取每層寫回之前的最大最小值、有溢位的筆數。
1. 全部 fixed：不用樣本，量化參數就是轉換的結果加上指定的寬度。
2. 量寬度：寬度是答案的最大最小值換成的位數，再加 extra_bits；log 印每層寬度表。
3. 量一次就是最少位數：用量到的寬度重跑，結果跟 30 位元時逐位元相同、不溢位；任一層少一位就溢位。
4. fixed 的層是條件：照它的寬度、溢位處理跑，下游量到的跟著它；溢位數的是筆數。
5. 每批幾筆不影響結果；共用容量處理時第二次不放大。
6. 報錯：超過 30 位元、量到的寬度裝不下門檻、fixed 寫太窄、少了量寬度要的參數、handler 不對、規格型別、層名、
   轉換出錯附上層名。
"""
import dataclasses
import logging

import jax
import numpy as np
import pytest

from salt.decoders import MembraneRegression
from salt.events import make_input_events
from salt.layers.conv import ConvConfig
from salt.layers.fc import FCConfig
from salt.network import LayerCapacity, Network
from salt.quant_params import FixedRegister, MeasuredRegister, QuantSpec
from salt.quantize.convert import convert_layer
from salt.quantize.measure import bits_needed
from salt.quantize.quantize import quantize
from salt.run.capacity import CapacityHandler, max_demands

INPUT_SHAPE = (1, 3, 3)
NAMES = ("conv1", "fc1")
WEIGHTS = {"conv1": np.asarray([[0.15, 0.05, 0.10, 0.15]], dtype=np.float32),
           "fc1": np.asarray([[0.3, -0.2, 0.1, 0.06], [-0.1, 0.2, -0.3, 0.15]], dtype=np.float32)}
BIG = {"conv1": LayerCapacity(40, 200, 0), "fc1": LayerCapacity(1, 1, 0)}   # fc1 不 fire、沒有佇列容量，三項都不讀
MEASURE_LOGGER = "salt.quantize.measure"


def _network(v_th=0.2):
    return Network(INPUT_SHAPE, [ConvConfig(channels=1, kernel=2, stride=1, padding=0, tau=2.0, fires=True, v_th=v_th,
                                            alpha=2.0, init_k=1.0),
                                 FCConfig(neurons=2, tau=2.0, fires=False, init_k=1.0)], MembraneRegression())


NETWORK = _network()


def _events(n_samples=8, length=30, seed=0):
    rng = np.random.default_rng(seed)
    times = np.sort(rng.integers(0, 12, size=(n_samples, length)), axis=1)
    sources = rng.integers(0, int(np.prod(INPUT_SHAPE)), size=(n_samples, length))
    n_real = rng.integers(length // 2, length + 1, size=n_samples)
    return make_input_events(times, sources, n_real, INPUT_SHAPE)


EVENTS = _events()


def _spec(register=MeasuredRegister(extra_bits=0), **changes):
    fields = dict(weight_bits=5, granularity="per_channel", clip_percentile=100.0, f_a=4, f_V=0,
                  round_mode="round", overflow_mode="wrap", register=register)
    fields.update(changes)
    return QuantSpec(**fields)


MEASURED = {name: _spec() for name in NAMES}


def _quantize(specs=MEASURED, network=NETWORK, *, batch_size=3, **options):
    options.setdefault("handler", CapacityHandler(network))
    return quantize(network, options.pop("weights", WEIGHTS), specs, options.pop("events", EVENTS),
                    batch_size=batch_size, **options)


def _reference(specs, register_bits, network=NETWORK):
    """照規格、寬度自己建量化參數，容量夠大直接跑整數版；先確認 BIG 真的放得下。回傳 (輸出, 量化參數)。"""
    params = {name: convert_layer(layer, WEIGHTS[name], specs[name]).build_params(specs[name], register_bits[name])
              for name, layer in zip(network.names, network.layers)}
    output = network.int_forward(params, EVENTS, capacities=BIG)
    assert CapacityHandler(network, BIG).update(jax.device_get(max_demands(output)))
    return output, params


def _range(output, name):
    result = output.layers[name].result
    return int(np.min(result.v_before_write_min)), int(np.max(result.v_before_write_max))


def _overflow_samples(output, name):
    return int(np.sum(np.any(np.asarray(output.layers[name].result.overflowed), axis=(1, 2))))


def _table_rows(caplog):
    """log 裡每層寬度表的每一列，照空白切開：層名 → 欄位。"""
    messages = [record.getMessage() for record in caplog.records if record.name == MEASURE_LOGGER]
    assert len(messages) == 1
    lines = messages[0].splitlines()
    assert lines[0] == "每層暫存器寬度："
    assert lines[1].split() == ["層", "寫法", "最小", "最大", "裝得下要幾位", "最後寬度", "溢位筆數"]
    return {line.split()[0]: line.split()[1:] for line in lines[2:]}


# ---------- 1. 全部 fixed ----------

def test_all_fixed_needs_no_samples(caplog):
    """全部 fixed：不給樣本、容量處理、每批幾筆；權重碼、縮放倍率、衰減表、門檻就是轉換的結果，寬度照指定的；
    沒有量，不印寬度表。"""
    caplog.set_level(logging.INFO, logger=MEASURE_LOGGER)
    specs = {"conv1": _spec(FixedRegister(bits=8)), "fc1": _spec(FixedRegister(bits=10), overflow_mode="saturate")}
    params = quantize(NETWORK, WEIGHTS, specs)
    assert list(params) == list(NAMES)
    assert params["conv1"].register_bits == 8
    assert params["fc1"].register_bits == 10
    assert params["conv1"].weight_codes.tolist() == [[15, 5, 10, 15]]
    assert params["conv1"].v_th.tolist() == [20]
    assert params["fc1"].weight_codes.tolist() == [[15, -10, 5, 3], [-5, 10, -15, 7]]
    assert params["fc1"].v_th is None
    np.testing.assert_allclose(params["fc1"].scales, [0.02, 0.02], rtol=1e-6)
    assert params["fc1"].decay_table.tolist() == [8, 4, 2, 1, 1]   # tau 2、f_a 4：0.5^Δt × 16
    assert params["fc1"].spec == specs["fc1"]
    assert not [record for record in caplog.records if record.name == MEASURE_LOGGER]


# ---------- 2. 量寬度 ----------

def test_measured_widths(caplog):
    """寬度是 30 位元時寫回之前的最大最小值換成的位數；log 的寬度表列出每層的最大最小、位數。"""
    caplog.set_level(logging.INFO, logger=MEASURE_LOGGER)
    params = _quantize()
    wide, _ = _reference(MEASURED, {name: 30 for name in NAMES})
    rows = _table_rows(caplog)
    for name in NAMES:
        v_min, v_max = _range(wide, name)
        assert params[name].register_bits == bits_needed(v_min, v_max)
        assert rows[name] == ["measured，extra", "0", str(v_min), str(v_max), str(params[name].register_bits),
                              str(params[name].register_bits), "0"]
    assert _range(wide, "conv1")[1] >= 20   # conv1 有 fire 到門檻 20，寬度裝得下門檻


def test_extra_bits():
    """最後的寬度 = 量到的位數 + extra_bits。"""
    base = _quantize()
    params = _quantize({"conv1": _spec(MeasuredRegister(extra_bits=2)), "fc1": _spec()})
    assert params["conv1"].register_bits == base["conv1"].register_bits + 2
    assert params["fc1"].register_bits == base["fc1"].register_bits


# ---------- 3. 量一次就是最少位數 ----------

def test_measured_width_is_minimal():
    """用量到的寬度重跑同一批樣本：每層的結果跟 30 位元時逐位元相同、不溢位。任一層少一位就溢位。"""
    params = _quantize()
    wide, _ = _reference(MEASURED, {name: 30 for name in NAMES})
    narrow = NETWORK.int_forward(params, EVENTS, capacities=BIG)
    assert np.array_equal(narrow.scores, wide.scores)
    for name in NAMES:
        for field in ("fired", "v_final", "v_before_write_min", "v_before_write_max"):
            assert np.array_equal(getattr(narrow.layers[name].result, field), getattr(wide.layers[name].result, field))
        assert not np.any(narrow.layers[name].result.overflowed)

    for name in NAMES:
        one_less = dict(params)
        # 直接建 QuantParams 跳過檢查：只看寬度少一位時會不會溢位
        one_less[name] = dataclasses.replace(params[name], register_bits=params[name].register_bits - 1)
        output = NETWORK.int_forward(one_less, EVENTS, capacities=BIG)
        assert np.any(output.layers[name].result.overflowed), name


# ---------- 4. fixed 的層是條件 ----------

def test_fixed_layer_is_a_condition(caplog):
    """conv1 fixed 6 位（上限 31）、wrap：30 位元時最大值超過 31，有樣本溢位、繞回成負的就不 fire，
    送給 fc1 的 spike 跟著變。fc1 量到的寬度照 conv1 6 位跑的結果算；conv1 的溢位筆數、最大最小值照實印。"""
    caplog.set_level(logging.INFO, logger=MEASURE_LOGGER)
    specs = {"conv1": _spec(FixedRegister(bits=6)), "fc1": _spec()}
    params = _quantize(specs)
    conditioned, _ = _reference(specs, {"conv1": 6, "fc1": 30})
    wide, _ = _reference(MEASURED, {name: 30 for name in NAMES})
    n_overflow = _overflow_samples(conditioned, "conv1")
    assert n_overflow > 0
    assert not np.array_equal(conditioned.layers["conv1"].result.fired, wide.layers["conv1"].result.fired)

    assert params["conv1"].register_bits == 6
    assert params["fc1"].register_bits == bits_needed(*_range(conditioned, "fc1"))
    v_min, v_max = _range(conditioned, "conv1")
    assert _table_rows(caplog)["conv1"] == ["fixed", "6，wrap", str(v_min), str(v_max),
                                            str(bits_needed(v_min, v_max)), "6", str(n_overflow)]


def test_overflow_counts_samples(caplog):
    """溢位數的是筆數，不是步數：fc1 fixed 4 位（−8 ~ 7）、saturate，同一筆裡好幾步、好幾顆都溢位，只算一筆。"""
    caplog.set_level(logging.INFO, logger=MEASURE_LOGGER)
    specs = {"conv1": _spec(), "fc1": _spec(FixedRegister(bits=4), overflow_mode="saturate")}
    _quantize(specs)
    conditioned, _ = _reference(specs, {"conv1": 30, "fc1": 4})
    n_overflow = _overflow_samples(conditioned, "fc1")
    assert 0 < n_overflow < int(np.sum(conditioned.layers["fc1"].result.overflowed))
    assert _table_rows(caplog)["fc1"][-1] == str(n_overflow)


# ---------- 5. 每批幾筆、容量處理 ----------

@pytest.mark.parametrize("batch_size", [1, 3, 100])   # 3：8 筆分成 3、3、2；100：只有一批 8 筆
def test_batch_size_does_not_change_results(batch_size):
    expected = _quantize(batch_size=8)
    params = _quantize(batch_size=batch_size)
    for name in NAMES:
        assert params[name].register_bits == expected[name].register_bits


def test_shared_handler_keeps_capacity():
    """掃很多組規格共用一個容量處理：第一次放大後，第二次（換 extra_bits）不再放大。"""
    handler = CapacityHandler(NETWORK)
    _quantize(handler=handler)
    grown = {name: status.n_grown for name, status in handler.status().items()}
    assert grown["conv1"] >= 1
    _quantize({"conv1": _spec(MeasuredRegister(extra_bits=1)), "fc1": _spec()}, handler=handler)
    assert {name: status.n_grown for name, status in handler.status().items()} == grown


# ---------- 6. 報錯 ----------

def _notes(error_info):
    return getattr(error_info.value, "__notes__", [])


def test_over_30_bits(caplog):
    """fc1 f_V 26：權重碼 15 × 2^26 超過 30 位元的上限 2^29 − 1，量到要 31 位以上；寬度表先印出來再報錯。"""
    caplog.set_level(logging.INFO, logger=MEASURE_LOGGER)
    with pytest.raises(ValueError, match="超過上限 30") as error_info:
        _quantize({"conv1": _spec(), "fc1": _spec(f_V=26)})
    assert "出錯的層：fc1" in _notes(error_info)
    assert int(_table_rows(caplog)["fc1"][4]) > 30


def test_extra_bits_over_30():
    with pytest.raises(ValueError, match="加 extra_bits 30 是 .* 位，超過上限 30") as error_info:
        _quantize({"conv1": _spec(MeasuredRegister(extra_bits=30)), "fc1": _spec()})
    assert "出錯的層：conv1" in _notes(error_info)


def test_threshold_does_not_fit():
    """v_th 5 → 門檻 500：conv1 在 8 筆裡都沒 fire，量到的寬度裝不下門檻。"""
    network = _network(v_th=5.0)
    with pytest.raises(ValueError, match="裝不下第 0 個 channel 的門檻 500：這個 channel 在量的 8 筆樣本裡沒有 fire") \
            as error_info:
        _quantize(network=network)
    assert "出錯的層：conv1" in _notes(error_info)


@pytest.mark.parametrize("specs", [
    {"conv1": _spec(FixedRegister(bits=5)), "fc1": _spec(FixedRegister(bits=8))},   # 全部 fixed
    {"conv1": _spec(FixedRegister(bits=5)), "fc1": _spec()},                        # 量的時候建的量化參數
])
def test_fixed_too_narrow_for_threshold(specs):
    """conv1 fixed 5 位（上限 15）裝不下門檻 20。"""
    with pytest.raises(ValueError, match=r"v_th\[0\] 是 20，超出 1 ~ 15（register_bits 5）") \
            as error_info:
        _quantize(specs)
    assert "出錯的層：conv1" in _notes(error_info)


@pytest.mark.parametrize("missing, message", [
    (dict(events=None), "少了 events"),
    (dict(handler=None), "少了 handler"),
    (dict(batch_size=None), "少了 batch_size"),
    (dict(events=None, handler=None, batch_size=None), "少了 events、handler、batch_size"),
])
def test_measure_needs_samples(missing, message):
    with pytest.raises(ValueError, match=r"暫存器寬度寫 measured 的層（conv1、fc1）要用樣本量，"
                                         r"要給 events、handler、batch_size；" + message):
        _quantize(**missing)


def test_handler_of_another_network():
    with pytest.raises(ValueError, match="handler 是別的網路的容量處理"):
        _quantize(handler=CapacityHandler(_network(v_th=0.3)))


def test_handler_type():
    with pytest.raises(TypeError, match="handler 要是 CapacityHandler，拿到 Network"):
        _quantize(handler=NETWORK)


def test_network_type():
    with pytest.raises(TypeError, match="network 要是 Network"):
        quantize(WEIGHTS, WEIGHTS, MEASURED)


def test_spec_type():
    with pytest.raises(TypeError, match=r"specs\['fc1'\] 要是 QuantSpec，拿到 dict"):
        _quantize({"conv1": _spec(), "fc1": {"weight_bits": 5}})


@pytest.mark.parametrize("what", ["weights", "specs"])
def test_layer_names(what):
    values = {"conv1": WEIGHTS["conv1"]} if what == "weights" else {"conv1": _spec()}
    options = {"weights": values} if what == "weights" else {"specs": values}
    with pytest.raises(ValueError, match=rf"{what} 的層名要剛好是 \['conv1', 'fc1'\]，少了 \['fc1'\]"):
        _quantize(**options)


def test_convert_error_names_layer():
    weights = dict(WEIGHTS, fc1=np.zeros((2, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="weights 的形狀要是") as error_info:
        _quantize(weights=weights)
    assert "出錯的層：fc1" in _notes(error_info)
