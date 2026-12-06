"""結果資料夾讀寫：一個結果資料夾一個物件，入口寫結果、notebook 讀結果都經過它，不自己組路徑。

RunDir 放三種結果都有的：實際跑的 config、執行紀錄、log 的位置。檔名前面加入口名，例如 train_config.yaml、
train_record.yaml、train.log：quant、eval 慣例放在 train 底下，同一棵樹裡不會有三份同名的檔；
class 開錯資料夾時直接報找不到檔，不會把 quant 的 config 當 train config 讀。
TrainRun、QuantRun、EvalRun 繼承它，設定 entry、config_type，各加自己的檔，寫檔都經 write_text、write_atomically。
"""
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import IO, ClassVar, Self

from example.config import dump_yaml, load_yaml, read_config, to_dict


class RunDir:
    """一個結果資料夾。用子類別建立，子類別設定兩項：

    entry: 入口名（train、quant、eval），檔名的前綴。
    config_type: 這種結果的 config class，config() 讀回來的型別。
    """
    entry: ClassVar[str]
    config_type: ClassVar[type]

    def __init__(self, path: str | os.PathLike):
        """打開已經存在的結果資料夾。資料夾不存在時 raise FileNotFoundError；直接用 RunDir 時 raise TypeError。"""
        if not hasattr(type(self), "entry") or not hasattr(type(self), "config_type"):
            raise TypeError("RunDir 要用設定了 entry、config_type 的子類別，例如 TrainRun")
        self.path = Path(path)
        if not self.path.is_dir():
            raise FileNotFoundError(f"找不到結果資料夾 {self.path}")

    @classmethod
    def create(cls, path: str | os.PathLike) -> Self:
        """入口用：建新的結果資料夾（上層資料夾不存在時一起建）。已經存在時 raise FileExistsError，打錯位置不會蓋掉別的結果。"""
        try:
            Path(path).mkdir(parents=True, exist_ok=False)
        except FileExistsError as err:
            raise FileExistsError(f"{path} 已經存在；輸出位置要給新的，免得蓋掉別的結果") from err
        return cls(path)

    @property
    def config_path(self) -> Path:
        return self.path / f"{self.entry}_config.yaml"

    @property
    def record_path(self) -> Path:
        return self.path / f"{self.entry}_record.yaml"

    @property
    def log_path(self) -> Path:
        return self.path / f"{self.entry}.log"

    def config(self):
        """實際跑的 config → config_type 的物件。檔案不存在時 raise FileNotFoundError。"""
        return read_config(self._existing(self.config_path), self.config_type)

    def write_config(self, config) -> None:
        """寫出實際跑的 config。config 不是 config_type 的物件時 raise TypeError。"""
        if type(config) is not self.config_type:
            raise TypeError(f"{self.entry} 的 config 要是 {self.config_type.__name__}，拿到 {type(config).__name__}")
        write_text(self.config_path, dump_yaml(to_dict(config)))

    def record(self) -> dict:
        """執行紀錄 → dict。檔案不存在時 raise FileNotFoundError；內容不是「key: 值」的表時 raise ValueError。"""
        record = load_yaml(self._existing(self.record_path).read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            raise ValueError(f"{self.record_path} 的內容要是「key: 值」的表，拿到 {type(record).__name__}")
        return record

    def write_record(self, record: dict) -> None:
        """寫出執行紀錄，整份蓋過去（續練時讀回來、加一筆、整份寫回）。"""
        write_text(self.record_path, dump_yaml(record))

    def _existing(self, path: Path) -> Path:
        if not path.is_file():
            raise FileNotFoundError(f"{self.path} 沒有 {path.name}：不是 {self.entry} 的結果資料夾，或那個檔還沒寫")
        return path


def write_text(path: Path, text: str) -> None:
    """文字檔（UTF-8、換行 LF）照 write_atomically 寫出。"""
    write_atomically(path, lambda file: file.write(text))


def write_atomically(path: Path, write: Callable[[IO], None], *, binary: bool = False) -> None:
    """write(file) 先寫到同一個資料夾的暫存檔，再改名蓋過 path：改名一步完成，寫到一半中斷時 path 原本的檔還在。
    binary 時 file 是二進位檔，否則是 UTF-8、換行 LF 的文字檔。出錯時刪掉暫存檔再原樣丟出。"""
    handle, temp_path = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") if binary else os.fdopen(handle, "w", encoding="utf-8", newline="\n") as file:
            write(file)
        os.replace(temp_path, path)
    except BaseException:
        Path(temp_path).unlink(missing_ok=True)
        raise
