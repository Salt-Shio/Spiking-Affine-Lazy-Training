"""salt/saving.py：存讀，模型檔、量化模型檔。

網路：輸入 1×3×3，conv1（1 個 channel、kernel 2、stride 1，會 fire，沒寫名字）→ out（fc 2 顆、不 fire），膜電位回歸。
答案就是存進去的東西：讀回來的網路相等、陣列逐位元相同、型別相同。
1. 模型檔：存了再讀；三種解碼、有寫跟沒寫名字的層；讀回來跑浮點版跟原本逐位元相同；檔名照給的寫、蓋過舊檔、
   不留暫存檔。
2. 量化模型檔：存了再讀（per_channel、per_tensor，measured、fixed，不 fire 的層沒有門檻、衰減表深度 0）；
   讀回來跑整數版跟原本逐位元相同。
3. 存的時候報錯：網路型別、層名對不上、權重型別或形狀、chunk_size、量化參數的型別、跟層對不上、
   值不對（不經 make_quant_params 直接建的量化參數）；報錯時不寫檔。
4. 讀的時候報錯：拿錯函式讀、記的種類不認得、格式版本不認得、種類名不認得、陣列或設定少了多了欄位、
   不是存讀寫的檔。
5. 兩種都收的 load_any_model：照檔裡記的種類交回 SavedModel、SavedQuantModel，內容跟專用的函式讀的相同；
   種類不認得、不是存讀寫的檔照樣報錯。
"""
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from salt.decoders import MembraneRegression, Population, Rate
from salt.events import make_input_events
from salt.layers.conv import ConvConfig
from salt.layers.fc import FCConfig
from salt.network import LayerCapacity, Network
from salt.quant_params import FixedRegister, MeasuredRegister, QuantParams, QuantSpec, make_quant_params
from salt.saving import (SavedModel, SavedQuantModel, load_any_model, load_model, load_quant_model, save_model,
                         save_quant_model)

INPUT_SHAPE = (1, 3, 3)
WEIGHTS = {"conv1": np.asarray([[0.6, 0.2, 0.3, 0.8]], dtype=np.float32),
           "out": np.asarray([[1.0, 0.0, 0.0, 2.0], [0.5, -0.25, 0.0, 0.125]], dtype=np.float32)}
CHUNK_SIZES = {"conv1": 2, "out": 4}
# conv1 每列最多 3 筆真事件加補的那欄；out 不 fire、沒有佇列容量，三項都不讀
CAPACITIES = {"conv1": LayerCapacity(queue_columns=4, out_spikes=6, extra_steps=4),
              "out": LayerCapacity(queue_columns=1, out_spikes=1, extra_steps=0)}


def _conv(fires=True, name=None):
    neuron = dict(v_th=0.5, alpha=2.0) if fires else {}
    return ConvConfig(channels=1, kernel=2, stride=1, padding=0, tau=2.0, fires=fires, init_k=1.0, name=name,
                      **neuron)


def _fc(neurons=2, fires=False, name="out"):
    neuron = dict(v_th=0.5, alpha=2.0) if fires else {}
    return FCConfig(neurons=neurons, tau=2.0, fires=fires, init_k=1.0, name=name, **neuron)


NETWORK = Network(INPUT_SHAPE, [_conv(), _fc()], MembraneRegression())


def _events():
    """筆數 2 的一批輸入事件。"""
    return make_input_events([[1, 3, 4, 0], [2, 2, 6, 7]], [[0, 4, 8, 0], [4, 3, 1, 5]], [3, 4], INPUT_SHAPE)


def _spec(granularity="per_channel", register=FixedRegister(bits=8)):
    return QuantSpec(weight_bits=5, granularity=granularity, clip_percentile=99.5, f_a=4, f_V=2,
                     round_mode="truncate", overflow_mode="saturate", register=register)


def _params(out_granularity="per_channel"):
    """conv1：fixed 8 位元、有門檻；out：measured、寬度 9、沒有門檻、衰減表深度 0。"""
    out_scales = [0.05, 0.02] if out_granularity == "per_channel" else [0.05, 0.05]
    return {"conv1": make_quant_params(_spec(), register_bits=8, weight_codes=[[6, 2, 3, 8]], scales=[0.1],
                                       decay_table=[12, 9, 7], v_th=[5]),
            "out": make_quant_params(_spec(out_granularity, MeasuredRegister(extra_bits=1)), register_bits=9,
                                     weight_codes=[[15, -10, 5, 3], [-5, 10, -15, 7]], scales=out_scales,
                                     decay_table=np.zeros(0, dtype=np.int32), v_th=None)}


def _assert_same_outputs(got, expected):
    """兩份 NetworkOutput 的每個陣列逐位元相同。"""
    got_leaves, expected_leaves = jax.tree.leaves(got), jax.tree.leaves(expected)
    assert len(got_leaves) == len(expected_leaves)
    for got_leaf, expected_leaf in zip(got_leaves, expected_leaves):
        np.testing.assert_array_equal(np.asarray(got_leaf), np.asarray(expected_leaf))


def _rewrite(path, change_meta=None, drop=(), add=None):
    """改寫 path 的 npz：change_meta(meta) 就地改 meta，拿掉 drop 的陣列，加上 add 的陣列。"""
    with np.load(path) as loaded:
        contents = {key: loaded[key] for key in loaded.files}
    meta = json.loads(contents["meta"].item())
    if change_meta is not None:
        change_meta(meta)
    contents["meta"] = np.asarray(json.dumps(meta))
    for key in drop:
        del contents[key]
    contents.update(add or {})
    with open(path, "wb") as file:
        np.savez(file, **contents)


# 1. 模型檔

def test_model_round_trip(tmp_path):
    path = tmp_path / "best.npz"
    save_model(path, NETWORK, WEIGHTS, chunk_sizes=CHUNK_SIZES)
    model = load_model(path)
    assert model.network == NETWORK
    assert model.network.names == ("conv1", "out")
    assert model.network.layer_configs[0].name is None   # 沒寫名字的層照樣沒寫，名字由網路照順序取
    assert model.chunk_sizes == CHUNK_SIZES
    for name in NETWORK.names:
        assert isinstance(model.weights[name], jax.Array)
        assert model.weights[name].dtype == jnp.float32
        np.testing.assert_array_equal(np.asarray(model.weights[name]), WEIGHTS[name])


@pytest.mark.parametrize("decoder, last", [(MembraneRegression(), _fc()),
                                           (Rate(), _fc(fires=True)),
                                           (Population(group_size=2), _fc(neurons=4, fires=True))])
def test_model_decoders_and_names(tmp_path, decoder, last):
    """有寫名字的 conv、沒寫名字的 conv（照順序是 conv2）接 fc；權重是 init_weights 交出的 jax 陣列。"""
    network = Network(INPUT_SHAPE, [_conv(name="first"), _conv(), last], decoder)
    weights = network.init_weights(jax.random.key(0))
    chunk_sizes = {name: 1 for name in network.names}
    path = tmp_path / "model.npz"
    save_model(path, network, weights, chunk_sizes=chunk_sizes)
    model = load_model(path)
    assert model.network == network
    assert model.network.decoder == decoder
    assert model.network.names == ("first", "conv2", "out")
    for name in network.names:
        np.testing.assert_array_equal(np.asarray(model.weights[name]), np.asarray(weights[name]))


def test_model_runs_same_as_before(tmp_path):
    path = tmp_path / "best.npz"
    save_model(path, NETWORK, WEIGHTS, chunk_sizes=CHUNK_SIZES)
    model = load_model(path)
    expected = NETWORK.float_forward(WEIGHTS, _events(), capacities=CAPACITIES, chunk_sizes=CHUNK_SIZES)
    got = model.network.float_forward(model.weights, _events(), capacities=CAPACITIES, chunk_sizes=model.chunk_sizes)
    _assert_same_outputs(got, expected)


def test_model_path_as_given_and_overwrites(tmp_path):
    """檔名照給的寫（不自動補 .npz）；同一個檔再存一次就蓋過去，資料夾裡不留暫存檔。"""
    path = tmp_path / "best"
    save_model(path, NETWORK, WEIGHTS, chunk_sizes=CHUNK_SIZES)
    newer = {name: weights * 2 for name, weights in WEIGHTS.items()}
    save_model(path, NETWORK, newer, chunk_sizes=CHUNK_SIZES)
    assert [file.name for file in tmp_path.iterdir()] == ["best"]
    np.testing.assert_array_equal(np.asarray(load_model(path).weights["out"]), newer["out"])


# 2. 量化模型檔

@pytest.mark.parametrize("out_granularity", ["per_channel", "per_tensor"])
def test_quant_model_round_trip(tmp_path, out_granularity):
    params = _params(out_granularity)
    path = tmp_path / "quantized_model.npz"
    save_quant_model(path, NETWORK, params)
    model = load_quant_model(path)
    assert model.network == NETWORK
    for name in NETWORK.names:
        got, expected = model.params[name], params[name]
        assert got.spec == expected.spec
        assert got.register_bits == expected.register_bits
        for field_name in ("weight_codes", "scales", "decay_table"):
            got_values, expected_values = getattr(got, field_name), getattr(expected, field_name)
            assert got_values.dtype == expected_values.dtype
            np.testing.assert_array_equal(got_values, expected_values)
    assert model.params["conv1"].v_th.dtype == np.int32
    np.testing.assert_array_equal(model.params["conv1"].v_th, [5])
    assert model.params["out"].v_th is None
    assert model.params["out"].decay_table.shape == (0,)


def test_quant_model_runs_same_as_before(tmp_path):
    params = _params()
    path = tmp_path / "quantized_model.npz"
    save_quant_model(path, NETWORK, params)
    model = load_quant_model(path)
    expected = NETWORK.int_forward(params, _events(), capacities=CAPACITIES)
    got = model.network.int_forward(model.params, _events(), capacities=CAPACITIES)
    _assert_same_outputs(got, expected)


# 3. 存的時候報錯

@pytest.mark.parametrize("network, weights, chunk_sizes, error, match", [
    ("conv1→out", WEIGHTS, CHUNK_SIZES, TypeError, "network 要是 Network"),
    (NETWORK, {"conv1": WEIGHTS["conv1"]}, CHUNK_SIZES, ValueError, "weights 的層名"),
    (NETWORK, {**WEIGHTS, "out": WEIGHTS["out"].astype(np.float64)}, CHUNK_SIZES, TypeError, "float32"),
    (NETWORK, {**WEIGHTS, "out": WEIGHTS["out"][:, :3]}, CHUNK_SIZES, ValueError, "weights 的形狀"),
    (NETWORK, WEIGHTS, {"conv1": 2}, ValueError, "chunk_sizes 的層名"),
    (NETWORK, WEIGHTS, {"conv1": 2, "out": 0}, ValueError, r"chunk_sizes\['out'\]"),
    (NETWORK, WEIGHTS, {"conv1": 2, "out": 4.0}, TypeError, r"chunk_sizes\['out'\]"),
])
def test_save_model_errors(tmp_path, network, weights, chunk_sizes, error, match):
    path = tmp_path / "best.npz"
    with pytest.raises(error, match=match):
        save_model(path, network, weights, chunk_sizes=chunk_sizes)
    assert list(tmp_path.iterdir()) == []


def test_save_model_error_names_layer(tmp_path):
    with pytest.raises(ValueError) as error:
        save_model(tmp_path / "best.npz", NETWORK, {**WEIGHTS, "out": WEIGHTS["out"][:, :3]}, chunk_sizes=CHUNK_SIZES)
    assert "出錯的層：out" in error.value.__notes__


def _replaced(name, **changes):
    """_params() 的 name 層換掉某些欄位，直接建 QuantParams（不經 make_quant_params 檢查）。"""
    params = _params()
    fields = {key: getattr(params[name], key)
              for key in ("spec", "register_bits", "weight_codes", "scales", "decay_table", "v_th")}
    return {**params, name: QuantParams(**{**fields, **changes})}


@pytest.mark.parametrize("network, params, error, match", [
    ("conv1→out", _params(), TypeError, "network 要是 Network"),
    (NETWORK, {"conv1": _params()["conv1"]}, ValueError, "params 的層名"),
    (NETWORK, {**_params(), "out": "params"}, TypeError, "params 要是 QuantParams"),
    (NETWORK, _replaced("conv1", weight_codes=np.asarray([[6, 2, 3]], dtype=np.int32)), ValueError,
     "weight_codes 的形狀"),
    (NETWORK, _replaced("conv1", v_th=None), ValueError, "會 fire，量化參數卻沒有門檻"),
    (NETWORK, _replaced("out", v_th=np.asarray([3, 3], dtype=np.int32)), ValueError, "不 fire，量化參數卻有門檻"),
    (NETWORK, _replaced("conv1", weight_codes=np.asarray([[99, 2, 3, 8]], dtype=np.int32)), ValueError,
     r"weight_codes\[0, 0\] 是 99"),
])
def test_save_quant_model_errors(tmp_path, network, params, error, match):
    path = tmp_path / "quantized_model.npz"
    with pytest.raises(error, match=match):
        save_quant_model(path, network, params)
    assert list(tmp_path.iterdir()) == []


# 4. 讀的時候報錯

@pytest.fixture
def model_path(tmp_path):
    path = tmp_path / "best.npz"
    save_model(path, NETWORK, WEIGHTS, chunk_sizes=CHUNK_SIZES)
    return path


@pytest.fixture
def quant_model_path(tmp_path):
    path = tmp_path / "quantized_model.npz"
    save_quant_model(path, NETWORK, _params())
    return path


def test_load_with_wrong_function(model_path, quant_model_path):
    with pytest.raises(ValueError, match="是量化模型檔，要用 load_quant_model 讀"):
        load_model(quant_model_path)
    with pytest.raises(ValueError, match="是模型檔，要用 load_model 讀"):
        load_quant_model(model_path)


def _set_layer_type(meta):
    meta["network"]["layer_configs"][0]["type"] = "pool"


def _set_decoder_type(meta):
    meta["network"]["decoder"]["type"] = "vote"


def _add_layer_field(meta):
    meta["network"]["layer_configs"][0]["bias"] = True


@pytest.mark.parametrize("change_meta, drop, add, match", [
    (lambda meta: meta.update(kind="checkpoint"), (), None, "記的種類 'checkpoint' 不認得"),
    (lambda meta: meta.update(format_version=2), (), None, "格式版本是 2"),
    (_set_layer_type, (), None, r"layer_configs\[0\] 的種類名"),
    (_set_decoder_type, (), None, "decoder 的種類名"),
    (_add_layer_field, (), None, r"layer_configs\[0\] 的欄位.*多了 \['bias'\]"),
    (lambda meta: meta.pop("chunk_sizes"), (), None, r"meta 的欄位.*少了 \['chunk_sizes'\]"),
    (None, ("out/weights",), None, r"npz 的欄位.*少了 \['out/weights'\]"),
    (None, (), {"out/bias": np.zeros(2, dtype=np.float32)}, r"npz 的欄位.*多了 \['out/bias'\]"),
])
def test_load_model_errors(model_path, change_meta, drop, add, match):
    _rewrite(model_path, change_meta, drop, add)
    with pytest.raises(ValueError, match=match):
        load_model(model_path)


def _set_register_type(meta):
    meta["specs"]["out"]["register"]["type"] = "auto"


@pytest.mark.parametrize("change_meta, drop, add, match", [
    (_set_register_type, (), None, "register 的種類名"),
    (lambda meta: meta["register_bits"].pop("out"), (), None, "register_bits 的層名"),
    (None, ("conv1/v_th",), None, r"少了 \['conv1/v_th'\]"),
    (None, (), {"out/v_th": np.asarray([3, 3], dtype=np.int32)}, r"多了 \['out/v_th'\]"),
])
def test_load_quant_model_errors(quant_model_path, change_meta, drop, add, match):
    _rewrite(quant_model_path, change_meta, drop, add)
    with pytest.raises(ValueError, match=match):
        load_quant_model(quant_model_path)


def test_load_quant_model_error_names_layer(quant_model_path):
    _rewrite(quant_model_path, _set_register_type)
    with pytest.raises(ValueError) as error:
        load_quant_model(quant_model_path)
    assert "出錯的層：out" in error.value.__notes__


def test_load_files_not_from_saving(tmp_path):
    npz_path = tmp_path / "other.npz"
    np.savez(npz_path, weights=np.zeros(3))
    with pytest.raises(ValueError, match="沒有 meta，不是存讀寫的檔"):
        load_model(npz_path)
    npy_path = tmp_path / "weights.npy"
    np.save(npy_path, np.zeros(3))
    with pytest.raises(ValueError, match="不是 npz 檔"):
        load_model(npy_path)


# 5. 兩種都收的 load_any_model

def test_load_any_model_by_kind(model_path, quant_model_path):
    model = load_any_model(model_path)
    assert type(model) is SavedModel
    expected_model = load_model(model_path)
    assert model.network == expected_model.network and model.chunk_sizes == expected_model.chunk_sizes
    for name in NETWORK.names:
        np.testing.assert_array_equal(model.weights[name], expected_model.weights[name])

    quant_model = load_any_model(quant_model_path)
    assert type(quant_model) is SavedQuantModel
    expected_quant = load_quant_model(quant_model_path)
    assert quant_model.network == expected_quant.network
    for got, expected in zip(jax.tree.leaves(quant_model.params), jax.tree.leaves(expected_quant.params)):
        np.testing.assert_array_equal(got, expected)


def test_load_any_model_errors(model_path, tmp_path):
    _rewrite(model_path, lambda meta: meta.update(kind="checkpoint"))
    with pytest.raises(ValueError, match="記的種類 'checkpoint' 不認得"):
        load_any_model(model_path)
    npz_path = tmp_path / "other.npz"
    np.savez(npz_path, weights=np.zeros(3))
    with pytest.raises(ValueError, match="沒有 meta，不是存讀寫的檔"):
        load_any_model(npz_path)
