"""存讀：模型檔、量化模型檔。讀回來就能直接跑，不用回頭翻 config。

- 模型檔：網路（輸入形狀、每層設定、解碼方式）、每層的浮點權重、train 用的 chunk_size。
  train 入口寫，quant、eval 入口、notebook 讀。
- 量化模型檔：網路、每層的量化參數（含整份量化規格、最後用的暫存器寬度）。
  quant 入口寫，eval 入口、notebook、SALT-FPGA 讀。
eval 兩種都收：load_any_model 照檔裡記的種類讀。檔名、放哪由呼叫的人決定。

檔案格式是 npz：
- meta：一個 JSON 字串，放哪種檔、格式版本、網路；模型檔另放 chunk_size，量化模型檔另放每層的規格、暫存器寬度。
- 其餘是陣列，key 是「層名/欄位名」，例如 conv1/weights、conv1/weight_codes。欄位名沒有 /，不同的
  (層名, 欄位名) 不會拼成同一個 key；陣列的 key 都有 /，不會跟 meta 撞。
有種類可選的設定（層設定、解碼方式、暫存器寬度）寫成 {"type": 種類名, 其餘欄位}，種類名照 LAYER_TYPES、
DECODER_TYPES、REGISTER_TYPES 查。讀回時用建構式建，建立時的檢查照樣跑；量化參數經 make_quant_params 建。
存之前做跟讀回時同一套檢查，寫錯就報錯，不留下讀不回來的檔。
"""
import dataclasses
import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from salt.decoders import DECODER_TYPES
from salt.layers.forward import check_quant_params, check_weight_shape
from salt.layers.layer_types import LAYER_TYPES
from salt.network import Network, about_layer
from salt.quant_params import REGISTER_TYPES, QuantParams, QuantSpec, make_quant_params

_META_KEY = "meta"
_PARAM_ARRAYS = ("weight_codes", "scales", "decay_table", "v_th")   # 量化參數存成陣列的欄位；v_th 是 None 時不存


@dataclass(frozen=True)
class _FileKind:
    """一種檔在 meta 記的資訊。"""
    version: int                  # 格式版本：格式改了就加 1，讀到不認得的版本報錯
    title: str                    # 錯誤訊息裡的名字
    loader: str                   # 讀這種檔的函式，拿錯函式讀時提示該用哪個
    meta_keys: tuple[str, ...]    # meta 裡除了 kind、format_version 以外的欄位


# meta 的 kind → 這種檔的資訊
_FILE_KINDS = {"model": _FileKind(version=1, title="模型檔", loader="load_model",
                                  meta_keys=("network", "chunk_sizes")),
               "quant_model": _FileKind(version=1, title="量化模型檔", loader="load_quant_model",
                                        meta_keys=("network", "specs", "register_bits"))}


@dataclass(frozen=True, eq=False)
class SavedModel:
    """load_model 讀回來的模型檔。"""
    network: Network
    weights: dict[str, jax.Array]   # 層名 → (channel 數, 權重位置數) float32 浮點權重表
    chunk_sizes: dict[str, int]     # 層名 → train 用的 chunk_size，eval 評浮點模型時交給整批跑


@dataclass(frozen=True, eq=False)
class SavedQuantModel:
    """load_quant_model 讀回來的量化模型檔。"""
    network: Network
    params: dict[str, QuantParams]  # 層名 → 量化參數


def save_model(path: str | os.PathLike, network: Network, weights: Mapping[str, jax.Array | np.ndarray], *,
               chunk_sizes: Mapping[str, int]) -> None:
    """存模型檔：網路、浮點權重、train 用的 chunk_size。path 已經有檔時蓋過去（best 換了就重寫同一個檔）。

    weights: 層名 → 浮點權重表，float32，形狀是那一層的 (channel 數, 權重位置數)。
    chunk_sizes: 層名 → train 用的 chunk_size，≥ 1。
    network 不是 Network、權重不是 float32、chunk_size 不是 int 時 raise TypeError；層名對不上、權重形狀不對、
    chunk_size 小於 1 時 raise ValueError，出錯的是某一層的權重時錯誤附上層名。報錯時不寫檔。
    """
    _check_network(network)
    weights = _checked_weights(network, weights)
    network.check_chunk_sizes(chunk_sizes)
    meta = {"network": _network_to_json(network),
            "chunk_sizes": {name: chunk_sizes[name] for name in network.names}}
    _write(path, "model", meta, {_array_key(name, "weights"): weights[name] for name in network.names})


def load_model(path: str | os.PathLike) -> SavedModel:
    """讀 save_model 存的模型檔，權重轉成 jax 陣列。

    不是存讀寫的檔、是量化模型檔、格式版本不認得、種類名不認得、缺或多欄位時 raise ValueError；
    網路、權重、chunk_size 不合時照建網路、save_model 的檢查報錯。
    """
    _, meta, arrays = _read(path, ("model",))
    return _model_from(meta, arrays)


def _model_from(meta: dict, arrays: dict[str, np.ndarray]) -> SavedModel:
    """模型檔的 meta、陣列 → SavedModel。"""
    network = _network_from_json(meta["network"])
    _check_keys("npz", arrays, [_array_key(name, "weights") for name in network.names])
    weights = _checked_weights(network, {name: arrays[_array_key(name, "weights")] for name in network.names})
    chunk_sizes = meta["chunk_sizes"]
    network.check_chunk_sizes(chunk_sizes)
    return SavedModel(network=network, weights={name: jnp.asarray(weights[name]) for name in network.names},
                      chunk_sizes={name: chunk_sizes[name] for name in network.names})


def save_quant_model(path: str | os.PathLike, network: Network, params: Mapping[str, QuantParams]) -> None:
    """存量化模型檔：網路、每層的量化參數。path 已經有檔時蓋過去。

    params: 層名 → 量化參數。權重碼形狀要是那一層的 (channel 數, 權重位置數)，會 fire 的層要有門檻、
        不 fire 的層不能有；每個值再經 make_quant_params 檢查一次（QuantParams 可以不經它直接建）。
    network、量化參數的型別不對時 raise TypeError；層名對不上、跟層對不上、值不對時 raise ValueError，
    出錯的是某一層時錯誤附上層名。報錯時不寫檔。
    """
    _check_network(network)
    params = _checked_params(network, params)
    meta = {"network": _network_to_json(network),
            "specs": {name: _spec_to_json(params[name].spec) for name in network.names},
            "register_bits": {name: params[name].register_bits for name in network.names}}
    arrays = {}
    for name in network.names:
        for field_name in _PARAM_ARRAYS:
            values = getattr(params[name], field_name)
            if values is not None:
                arrays[_array_key(name, field_name)] = values
    _write(path, "quant_model", meta, arrays)


def load_quant_model(path: str | os.PathLike) -> SavedQuantModel:
    """讀 save_quant_model 存的量化模型檔。量化參數經 make_quant_params 建，陣列是 numpy。

    不是存讀寫的檔、是模型檔、格式版本不認得、種類名不認得、缺或多欄位時 raise ValueError；
    網路、規格、量化參數不合時照建網路、QuantSpec、save_quant_model 的檢查報錯。
    """
    _, meta, arrays = _read(path, ("quant_model",))
    return _quant_model_from(meta, arrays)


def load_any_model(path: str | os.PathLike) -> SavedModel | SavedQuantModel:
    """讀模型檔或量化模型檔，照檔裡記的種類交回 SavedModel 或 SavedQuantModel。
    eval 入口評的模型兩種都收、看檔決定是浮點還是量化時用；檔只讀一次。

    不是存讀寫的檔、記的種類不認得時 raise ValueError；其餘錯誤同 load_model、load_quant_model。
    """
    kind, meta, arrays = _read(path, tuple(_FILE_KINDS))
    return _model_from(meta, arrays) if kind == "model" else _quant_model_from(meta, arrays)


def _quant_model_from(meta: dict, arrays: dict[str, np.ndarray]) -> SavedQuantModel:
    """量化模型檔的 meta、陣列 → SavedQuantModel。"""
    network = _network_from_json(meta["network"])
    specs, register_bits = meta["specs"], meta["register_bits"]
    network.check_layer_keys("specs", specs)
    network.check_layer_keys("register_bits", register_bits)
    _check_keys("npz", arrays, [_array_key(name, field_name)
                                 for name, layer in zip(network.names, network.layers)
                                 for field_name in _PARAM_ARRAYS if field_name != "v_th" or layer.config.fires])
    params = {}
    for name in network.names:
        with about_layer(name):
            params[name] = QuantParams(spec=_spec_from_json(specs[name]), register_bits=register_bits[name],
                                       weight_codes=arrays[_array_key(name, "weight_codes")],
                                       scales=arrays[_array_key(name, "scales")],
                                       decay_table=arrays[_array_key(name, "decay_table")],
                                       v_th=arrays.get(_array_key(name, "v_th")))
    return SavedQuantModel(network=network, params=_checked_params(network, params))


def _check_network(network) -> None:
    """network 要是 Network，不是時 raise TypeError。"""
    if not isinstance(network, Network):
        raise TypeError(f"network 要是 Network，拿到 {type(network).__name__}")


def _checked_weights(network: Network, weights) -> dict[str, np.ndarray]:
    """層名對得上、每層是 float32、形狀對的權重，照層的順序轉成 numpy。存、讀模型檔都經它。"""
    network.check_layer_keys("weights", weights)
    checked = {}
    for name, layer in zip(network.names, network.layers):
        with about_layer(name):
            values = np.asarray(weights[name])
            if values.dtype != np.float32:
                raise TypeError(f"weights 要是 float32，拿到 {values.dtype}")
            check_weight_shape("weights", values.shape, layer)
        checked[name] = values
    return checked


def _checked_params(network: Network, params) -> dict[str, QuantParams]:
    """層名對得上、跟每層對得上、每個值都在範圍內的量化參數，照層的順序。存、讀量化模型檔都經它。

    先查跟層對不對得上，再經 make_quant_params 重建一次查值：QuantParams 可以不經它直接建，
    存的時候不查，值不對的參數會存成讀不回來的檔。
    """
    network.check_layer_keys("params", params)
    checked = {}
    for name, layer in zip(network.names, network.layers):
        with about_layer(name):
            layer_params = params[name]
            check_quant_params(layer, layer_params)
            checked[name] = make_quant_params(
                layer_params.spec, register_bits=layer_params.register_bits, weight_codes=layer_params.weight_codes,
                scales=layer_params.scales, decay_table=layer_params.decay_table, v_th=layer_params.v_th)
    return checked


def _array_key(layer_name: str, field_name: str) -> str:
    """陣列在 npz 裡的 key：層名/欄位名。"""
    return f"{layer_name}/{field_name}"


def _network_to_json(network: Network) -> dict:
    """網路 → JSON 寫得下的 dict：輸入形狀、每層設定、解碼方式。沒寫名字的層照樣不寫，讀回時由網路照順序取一樣的名字。"""
    return {"input_shape": list(network.input_shape),
            "layer_configs": [_typed_to_json(config, LAYER_TYPES) for config in network.layer_configs],
            "decoder": _typed_to_json(network.decoder, DECODER_TYPES)}


def _network_from_json(data) -> Network:
    """_network_to_json 的反方向，用 Network 的建構式建，建網路的檢查照樣跑。"""
    _check_keys("network", data, ("input_shape", "layer_configs", "decoder"))
    return Network(input_shape=data["input_shape"],
                   layer_configs=[_typed_from_json(f"layer_configs[{i}]", config, LAYER_TYPES)
                                  for i, config in enumerate(data["layer_configs"])],
                   decoder=_typed_from_json("decoder", data["decoder"], DECODER_TYPES))


def _spec_to_json(spec: QuantSpec) -> dict:
    """量化規格 → JSON 寫得下的 dict；暫存器寬度有兩種寫法，寫成 {"type": 種類名, 其餘欄位}。"""
    return {**_fields_to_json(spec), "register": _typed_to_json(spec.register, REGISTER_TYPES)}


def _spec_from_json(data) -> QuantSpec:
    """_spec_to_json 的反方向，用 QuantSpec 的建構式建，規格的檢查照樣跑。"""
    _check_keys("spec", data, [field.name for field in dataclasses.fields(QuantSpec)])
    return QuantSpec(**{**data, "register": _typed_from_json("register", data["register"], REGISTER_TYPES)})


def _typed_to_json(settings, types: Mapping[str, type]) -> dict:
    """有種類可選的設定 → {"type": 種類名, 其餘欄位}，種類名在 types（種類名 → 型別）裡反查。

    型別不在 types 裡（例如對照表裡某個型別的子類別）時 raise TypeError。
    """
    for type_name, settings_type in types.items():
        if type(settings) is settings_type:
            return {"type": type_name, **_fields_to_json(settings)}
    raise TypeError(f"{type(settings).__name__} 不在對照表 {list(types)} 裡，存不進檔")


def _typed_from_json(where: str, data, types: Mapping[str, type]):
    """{"type": 種類名, 其餘欄位} → 那個種類的設定，用它的建構式建。

    種類名不在 types 裡、欄位不是剛好那個型別的每個欄位時 raise ValueError。
    """
    type_name = data.get("type") if isinstance(data, dict) else None
    if type_name not in types:
        raise ValueError(f"{where} 的種類名要是 {list(types)} 其中一個，拿到 {type_name!r}")
    settings_type = types[type_name]
    fields = {key: value for key, value in data.items() if key != "type"}
    _check_keys(where, fields, [field.name for field in dataclasses.fields(settings_type)])
    return settings_type(**fields)


def _fields_to_json(settings) -> dict:
    """dataclass 的每個欄位 → dict。salt 的設定欄位都是數字、字串、布林或 None，JSON 直接寫得下。"""
    return {field.name: getattr(settings, field.name) for field in dataclasses.fields(settings)}


def _check_keys(what: str, data, expected: Iterable[str]) -> None:
    """data 要是 dict，key 剛好是 expected。不是 dict、少了或多了 key 時 raise ValueError（讀到的檔內容不對）。"""
    expected = list(expected)
    if not isinstance(data, dict):
        raise ValueError(f"{what} 要是 dict，拿到 {type(data).__name__}")
    missing = [key for key in expected if key not in data]
    extra = sorted(key for key in data if key not in expected)
    if missing or extra:
        raise ValueError(f"{what} 的欄位要剛好是 {expected}，少了 {missing}、多了 {extra}")


def _write(path: str | os.PathLike, kind: str, meta: dict, arrays: Mapping[str, np.ndarray]) -> None:
    """meta 加上哪種檔、格式版本寫成 JSON，連同陣列存成 npz。

    先寫到同一個資料夾的暫存檔再改名蓋過 path：改名一步完成，存到一半中斷時 path 原本的檔還在。
    """
    path = Path(path)
    header = {"kind": kind, "format_version": _FILE_KINDS[kind].version}
    contents = {_META_KEY: np.asarray(json.dumps({**header, **meta}, allow_nan=False)), **arrays}
    handle, temp_path = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as file:
            np.savez(file, **contents)
        os.replace(temp_path, path)
    except BaseException:
        Path(temp_path).unlink(missing_ok=True)
        raise


def _read(path: str | os.PathLike, kinds: tuple[str, ...]) -> tuple[str, dict, dict[str, np.ndarray]]:
    """讀 npz，檢查是哪種檔、格式版本、meta 的欄位，回傳 (哪種檔, meta, 其餘的陣列)。陣列全部讀進記憶體，讀完就關檔。

    kinds: 收哪幾種檔（_FILE_KINDS 的 key）。
    不是 npz、沒有 meta、種類不認得或不在 kinds 裡、格式版本不認得、meta 少了或多了欄位時 raise ValueError。
    """
    loaded = np.load(path, allow_pickle=False)
    if not isinstance(loaded, np.lib.npyio.NpzFile):
        raise ValueError(f"{path} 不是 npz 檔，存讀寫的檔都是 npz")
    with loaded:
        arrays = {key: loaded[key] for key in loaded.files}
    if _META_KEY not in arrays:
        raise ValueError(f"{path} 沒有 {_META_KEY}，不是存讀寫的檔")
    meta = json.loads(arrays.pop(_META_KEY).item())
    if not isinstance(meta, dict):
        raise ValueError(f"{path} 的 {_META_KEY} 要是 JSON 物件，拿到 {type(meta).__name__}")
    kind = meta.get("kind")
    file_kind = _FILE_KINDS.get(kind) if isinstance(kind, str) else None
    if file_kind is None:
        raise ValueError(f"{path} 記的種類 {kind!r} 不認得，存讀寫的是 {list(_FILE_KINDS)}")
    if kind not in kinds:   # 只會是只收一種的 load_model、load_quant_model：load_any_model 每種都收
        expected = _FILE_KINDS[kinds[0]]
        raise ValueError(f"{path} 是{file_kind.title}，要用 {file_kind.loader} 讀（{expected.loader} 讀的是{expected.title}）")
    if meta.get("format_version") != file_kind.version:
        raise ValueError(f"{path} 的格式版本是 {meta.get('format_version')!r}，"
                         f"這版 salt 只讀得懂{file_kind.title}第 {file_kind.version} 版")
    _check_keys("meta", meta, ("kind", "format_version", *file_kind.meta_keys))
    return kind, meta, arrays
