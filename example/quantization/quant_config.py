"""quant config：一次量化的全部設定，三節 data、batch_size、layers。

layers 照層名寫每層完整的量化規格（salt 的 QuantSpec）。data、batch_size 是量暫存器寬度用的樣本、每批幾筆，
有層的寬度寫 measured 才寫，全部 fixed 時不寫：只有量寬度時才讀資料。
不寫用哪個模型：模型檔由命令列給，同一份 quant config 可以量化任何模型。layers 的層名跟網路對不對得上，
要讀了模型檔才知道，由 quant 入口檢查；其餘不用讀模型、資料的檢查在建立 QuantConfig 時做。
"""
from dataclasses import dataclass

from example.dataset import DataConfig
from salt.checks import check_int
from salt.quant_params import MeasuredRegister, QuantSpec


@dataclass(frozen=True, kw_only=True)
class QuantConfig:
    """quant config。例：

        data:                     # 量寬度用的樣本
          max_events: 2000
          val: {n_samples: 2000, seed: 0}
        batch_size: 16
        layers:
          conv1: {weight_bits: 7, granularity: per_channel, clip_percentile: 100.0, f_a: 6, f_V: 0,
                  round_mode: round, overflow_mode: wrap, register: {type: measured, extra_bits: 0}}
          ...

    建立時檢查：
    - layers 每層是 QuantSpec；
    - 有層寫 measured 就一定要有 data、batch_size；全部 fixed 時寫了任何一個就報錯；
    - data 剛好寫一個 split，只收 train、val：test 留給最後評估，拿它決定暫存器寬度等於讓 test 影響模型。
    型別不對 raise TypeError，其餘 raise ValueError。
    """
    data: DataConfig | None = None
    batch_size: int | None = None   # ≥ 1，只影響速度、記憶體，不影響量到的寬度
    layers: dict[str, QuantSpec]

    def __post_init__(self):
        if not isinstance(self.layers, dict):
            raise TypeError(f"layers 要是「層名 → QuantSpec」的 dict，拿到 {type(self.layers).__name__}")
        for name, spec in self.layers.items():
            if not isinstance(spec, QuantSpec):
                raise TypeError(f"layers[{name!r}] 要是 QuantSpec，拿到 {type(spec).__name__}")
        if self.data is not None and not isinstance(self.data, DataConfig):
            raise TypeError(f"data 要是 DataConfig，拿到 {type(self.data).__name__}")
        if self.batch_size is not None:
            check_int("batch_size", self.batch_size, 1)

        measured = self.measured_layers
        sample_fields = (("data", self.data), ("batch_size", self.batch_size))
        if measured:
            missing = [name for name, value in sample_fields if value is None]
            if missing:
                raise ValueError(f"暫存器寬度寫 measured 的層（{'、'.join(measured)}）要用樣本量，"
                                 f"要寫 data、batch_size；少了 {'、'.join(missing)}")
        else:
            written = [name for name, value in sample_fields if value is not None]
            if written:
                raise ValueError(f"每層的暫存器寬度都是 fixed，不用樣本量，不寫 data、batch_size；"
                                 f"多寫了 {'、'.join(written)}")

        if self.data is not None:
            splits = self.data.splits
            if len(splits) != 1:
                raise ValueError(f"data 節要剛好寫一個 split（量暫存器寬度用的樣本），拿到 {list(splits)}")
            if splits[0] == "test":
                raise ValueError("data 節不收 test：test 留給最後評估，拿它決定暫存器寬度等於讓 test 影響模型；"
                                 "寫 train 或 val")

    @property
    def measured_layers(self) -> tuple[str, ...]:
        """暫存器寬度寫 measured 的層名，照 layers 寫的順序。"""
        return tuple(name for name, spec in self.layers.items() if isinstance(spec.register, MeasuredRegister))

    @property
    def split(self) -> str | None:
        """量寬度用哪個 split（train 或 val）；全部 fixed、沒寫 data 時是 None。"""
        return None if self.data is None else self.data.splits[0]
