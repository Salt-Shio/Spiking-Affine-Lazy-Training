"""config 讀取：YAML ↔ dict ↔ config 物件。

一個通用的轉換：照目標 class（dataclass）的建構參數一欄一欄轉，不認得任何一份 config。
同一套轉換也給結果資料夾裡的 config、執行紀錄用。規則：
- 不認得的 key、缺必填欄位、型別不對：raise ValueError，訊息帶位置，例如 model.layer_configs[0].kernal。
- int 欄位不收小數、布林、字串；float 欄位收整數（轉成 float），不收字串。
- 欄位是 dataclass：往下一層照同樣規則轉。
- 可以選種類的欄位寫成 {type: 種類名, 其餘欄位}：查 TYPE_TABLES 知道這個欄位用哪張種類名對照表，
  拿掉 type，其餘欄位照同樣規則轉成那個種類的 class。
- 有預設值的欄位可以不寫（例如不 fire 的層的 v_th、沒取名的層的 name）；寫出時值是 None、預設也是 None
  的欄位不寫。
值的範圍由建好的物件自己檢查（例如 ConvConfig 的欄位範圍、Network 的形狀），錯誤訊息前面加上位置。
"""
import dataclasses
import os
import types
import typing
from collections.abc import Hashable, Mapping
from pathlib import Path

import yaml

from example.training.train_config import LR_TYPES, OPTIMIZER_TYPES, AdamW, TrainSettings
from salt.decoders import DECODER_TYPES
from salt.layers.layer_types import LAYER_TYPES
from salt.network import Network
from salt.quant_params import REGISTER_TYPES, QuantSpec

# (哪個 class, 哪個欄位) → 種類名對照表；欄位是 tuple、list 時，對照表套在每個元素上。
# 新寫的 class 有可以選種類的欄位時這裡加一行；沒加的話，讀到那個欄位會 raise TypeError。
TYPE_TABLES: dict[tuple[type, str], Mapping[str, type]] = {
    (Network, "layer_configs"): LAYER_TYPES,
    (Network, "decoder"): DECODER_TYPES,
    (QuantSpec, "register"): REGISTER_TYPES,
    (TrainSettings, "optimizer"): OPTIMIZER_TYPES,
    (AdamW, "lr"): LR_TYPES,
}

_FLOAT_HINT = "PyYAML 照 YAML 1.1，5e-3、1.0e9 會讀成字串，要寫成 5.0e-3、1.0e+9"
_SCALARS = (bool, int, float, str)


def read_config(path: str | os.PathLike, cls: type):
    """讀 YAML 檔，轉成 cls 的物件。"""
    return from_dict(load_yaml(Path(path).read_text(encoding="utf-8")), cls)


def load_yaml(text: str):
    """YAML 文字 → dict、list、純量。同一層有重複的 key 時 raise ValueError：PyYAML 預設留後面那個、不報錯。
    用了 << 合併時 raise ValueError。"""
    return yaml.load(text, Loader=_StrictLoader)


def dump_yaml(data) -> str:
    """dict → YAML 文字。dict 一律展開；只有純量的列表寫成一行，例如 [2, 34, 34]；
    有換行的字串用 | 區塊（字串有行尾空白、空白行時 PyYAML 不肯用區塊，退回雙引號，讀回來一樣）。"""
    return yaml.dump(data, Dumper=_Dumper, allow_unicode=True, sort_keys=False, default_flow_style=False)


def from_dict(data, cls: type):
    """YAML 讀出的 dict → cls 的物件。cls 是 dataclass，例如 TrainConfig、Network、QuantSpec。

    內容不對（見模組說明的規則）時 raise ValueError，訊息帶位置；建好的物件檢查值時 raise 的錯誤原樣的型別
    再丟出，訊息前面加上位置。cls 不是 dataclass、欄位的型別標註這個轉換不認得時 raise TypeError。
    """
    return _from_dict(data, cls, "")


def to_dict(obj) -> dict:
    """config 物件 → dict，from_dict 的反方向：寫出再讀回得到相等的物件。

    可以選種類的欄位寫成 {type: 種類名, 其餘欄位}，種類名從 TYPE_TABLES 的對照表反查。
    obj 不是 dataclass 的物件、可以選種類的欄位的型別不在對照表裡時 raise TypeError。
    """
    if not dataclasses.is_dataclass(obj) or isinstance(obj, type):
        raise TypeError(f"to_dict 吃 dataclass 的物件，拿到 {obj!r}")
    return _dataclass_to_dict(obj)


# ---------- dict → 物件 ----------

def _from_dict(data, cls: type, where: str):
    if not (isinstance(cls, type) and dataclasses.is_dataclass(cls)):
        raise TypeError(f"{_place(where)} 的目標要是 dataclass，拿到 {cls!r}")
    if not isinstance(data, dict):
        raise ValueError(f"{_place(where)} 要是「key: 值」的表，拿到 {data!r}")
    fields = [f for f in dataclasses.fields(cls) if f.init]
    names = [f.name for f in fields]
    unknown = [key for key in data if key not in names]
    if unknown:
        raise ValueError(f"不認得的 key：{'、'.join(_join(where, key) for key in unknown)}；"
                         f"{_place(where)} 認得的是 {names}")
    hints = typing.get_type_hints(cls)
    kwargs = {}
    for f in fields:
        at = _join(where, f.name)
        if f.name not in data:
            if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
                raise ValueError(f"缺必填欄位：{at}")
            continue
        kwargs[f.name] = _convert(data[f.name], hints[f.name], at, TYPE_TABLES.get((cls, f.name)))
    try:
        return cls(**kwargs)
    except (TypeError, ValueError) as err:
        raise type(err)(f"{_place(where)}：{err}") from err


def _convert(value, hint, where: str, table: Mapping[str, type] | None):
    """value 照型別標註 hint 轉換。table 不是 None 時，到了不是容器的那一層改查種類名對照表。"""
    origin = typing.get_origin(hint)
    args = typing.get_args(hint)
    if origin in (typing.Union, types.UnionType):
        members = [arg for arg in args if arg is not type(None)]
        if value is None and len(members) < len(args):
            return None
        if len(members) == 1:
            return _convert(value, members[0], where, table)
        if table is None:
            raise TypeError(f"{where} 的型別 {hint} 有好幾種可選，TYPE_TABLES 沒有這個欄位的對照表")
        return _typed_from_dict(value, where, table)
    if origin in (tuple, list):
        if origin is tuple and not (len(args) == 2 and args[1] is Ellipsis):
            raise TypeError(f"{where} 的型別 {hint}：tuple 只認 tuple[型別, ...]")
        if not isinstance(value, list):
            raise ValueError(f"{where} 要是列表，拿到 {value!r}")
        items = [_convert(item, args[0], f"{where}[{i}]", table) for i, item in enumerate(value)]
        return tuple(items) if origin is tuple else items
    if table is not None:
        return _typed_from_dict(value, where, table)
    if origin is dict:
        return _convert_mapping(value, args, where)
    if origin is typing.Literal:
        if not any(type(value) is type(arg) and value == arg for arg in args):
            raise ValueError(f"{where} 要是 {list(args)} 其中一個，拿到 {value!r}")
        return value
    if hint is bool:
        if not isinstance(value, bool):
            raise ValueError(f"{where} 要是布林（true、false），拿到 {value!r}")
        return value
    if hint is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{where} 要是整數，拿到 {value!r}")
        return value
    if hint is float:
        return _convert_float(value, where)
    if hint is str:
        if not isinstance(value, str):
            raise ValueError(f"{where} 要是字串，拿到 {value!r}")
        return value
    if isinstance(hint, type) and dataclasses.is_dataclass(hint):
        return _from_dict(value, hint, where)
    raise TypeError(f"{where} 的型別 {hint} 這個轉換不認得")


def _convert_float(value, where: str) -> float:
    """float 欄位：整數轉成 float；布林、字串報錯，字串讀得成數字時提示 YAML 的寫法。"""
    if isinstance(value, bool):
        raise ValueError(f"{where} 要是數字，拿到 {value!r}")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            float(value)
        except ValueError:
            pass
        else:
            raise ValueError(f"{where} 要是數字，拿到字串 {value!r}；{_FLOAT_HINT}")
    raise ValueError(f"{where} 要是數字，拿到 {value!r}")


def _convert_mapping(value, args: tuple, where: str) -> dict:
    """dict[str, 型別] 欄位，例如層名 → 值：key 要是字串，值照型別轉。"""
    key_type, value_type = args
    if key_type is not str:
        raise TypeError(f"{where} 的型別：dict 只認 dict[str, 型別]")
    if not isinstance(value, dict):
        raise ValueError(f"{where} 要是「key: 值」的表，拿到 {value!r}")
    bad_keys = [key for key in value if not isinstance(key, str)]
    if bad_keys:
        raise ValueError(f"{where} 的 key 要是字串，拿到 {bad_keys[0]!r}")
    return {key: _convert(item, value_type, _join(where, key), None) for key, item in value.items()}


def _typed_from_dict(value, where: str, table: Mapping[str, type]):
    """{type: 種類名, 其餘欄位} → 那個種類的物件，其餘欄位照同樣規則轉。"""
    if not isinstance(value, dict) or "type" not in value:
        raise ValueError(f"{where} 要寫成 {{type: 種類名, …}}，種類名是 {list(table)} 其中一個，拿到 {value!r}")
    type_name = value["type"]
    if not isinstance(type_name, str) or type_name not in table:
        raise ValueError(f"{_join(where, 'type')} 要是 {list(table)} 其中一個，拿到 {type_name!r}")
    return _from_dict({key: item for key, item in value.items() if key != "type"}, table[type_name], where)


# ---------- 物件 → dict ----------

def _dataclass_to_dict(obj) -> dict:
    out = {}
    for f in dataclasses.fields(obj):
        if not f.init:
            continue
        value = getattr(obj, f.name)
        if value is None and f.default is None:
            continue
        out[f.name] = _to_plain(value, TYPE_TABLES.get((type(obj), f.name)))
    return out


def _to_plain(value, table: Mapping[str, type] | None):
    if isinstance(value, (tuple, list)):
        return [_to_plain(item, table) for item in value]
    if table is not None:
        for type_name, settings_type in table.items():
            if type(value) is settings_type:
                return {"type": type_name, **_dataclass_to_dict(value)}
        raise TypeError(f"{type(value).__name__} 不在對照表 {list(table)} 裡，寫不出種類名")
    if isinstance(value, dict):
        return {key: _to_plain(item, None) for key, item in value.items()}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _dataclass_to_dict(value)
    return value


# ---------- 位置、YAML ----------

def _join(where: str, key) -> str:
    return f"{where}.{key}" if where else str(key)


def _place(where: str) -> str:
    return where or "最上層"


class _StrictLoader(yaml.SafeLoader):
    """SafeLoader 加上兩條：同一層的 key 不能重複；不收 YAML 的 << 合併。

    << 合併就是「共用值 + 覆蓋」，config 不這樣寫：每個欄位照實寫出，只看一處就知道值是多少。
    """

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                raise ValueError(f"第 {key_node.start_mark.line + 1} 行用了 << 合併；config 不收 << 合併，"
                                 f"每個欄位照實寫出")
            key = self.construct_object(key_node, deep=deep)
            if isinstance(key, Hashable):
                if key in seen:
                    raise ValueError(f"第 {key_node.start_mark.line + 1} 行的 key {key!r} 重複")
                seen.add(key)
        return super().construct_mapping(node, deep=deep)


class _Dumper(yaml.SafeDumper):
    pass


def _represent_str(dumper, data: str):
    return dumper.represent_scalar("tag:yaml.org,2002:str", data, style="|" if "\n" in data else None)


def _represent_list(dumper, data: list):
    flow = all(item is None or isinstance(item, _SCALARS) for item in data)
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=flow)


_Dumper.add_representer(str, _represent_str)
_Dumper.add_representer(list, _represent_list)
