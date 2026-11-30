"""資料集轉接：config 的 data 節 → salt 的輸入事件、整數標籤。整個 example 只有這裡知道 N-MNIST。

data 抽樣交出時間、x、y、c；這裡把座標攤平成來源編號 c × 34 × 34 + y × 34 + x，交給 salt 建輸入事件
（建立時檢查時間、來源編號的範圍）。網路的輸入形狀、類別數要跟資料集相同：以 config 為準，只比對、不蓋掉。
train、quant、eval 三份 config 的 data 節是同一種寫法（DataConfig），各入口能寫哪幾個 split 由各自的 config 檢查。
"""
from dataclasses import dataclass

import jax
import numpy as np

from data.nmnist import INFO, load_split
from salt.checks import check_int
from salt.events import InputEvents, make_input_events
from salt.network import Network

SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class SplitSampling:
    """從一個 split 抽幾筆、用哪個亂數種子。同一個種子抽 n 筆，就是抽更多筆時的前 n 筆。"""
    n_samples: int   # ≥ 1；不超過那個 split 的筆數，讀檔時才查得到
    seed: int        # ≥ 0

    def __post_init__(self):
        check_int("n_samples", self.n_samples, 1)
        check_int("seed", self.seed, 0)


@dataclass(frozen=True, kw_only=True)
class DataConfig:
    """config 的 data 節：每筆取幾筆事件，加上要抽的 split，寫哪個 split 就抽哪個。例：

        data:
          max_events: 2000
          train: {n_samples: 10000, seed: 0}
          val:   {n_samples: 2000,  seed: 0}
    """
    max_events: int                      # 每筆最多取幾筆事件，超過只留最早的，≥ 1
    train: SplitSampling | None = None
    val: SplitSampling | None = None
    test: SplitSampling | None = None

    def __post_init__(self):
        check_int("max_events", self.max_events, 1)
        for split in SPLITS:
            sampling = getattr(self, split)
            if sampling is not None and not isinstance(sampling, SplitSampling):
                raise TypeError(f"{split} 要是 SplitSampling，拿到 {sampling!r}")

    @property
    def splits(self) -> tuple[str, ...]:
        """有寫的 split，照 train、val、test 的順序。"""
        return tuple(split for split in SPLITS if getattr(self, split) is not None)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class Samples:
    """抽出來的樣本：salt 的輸入事件跟整數標籤，第 i 筆標籤是第 i 筆輸入事件的。

    是 JAX 的 pytree：epoch 迴圈用 jax.tree.map 取一批交給 train step，可以直接傳進編譯過的函式。
    """
    events: InputEvents
    labels: np.ndarray   # (筆數,) int32


def check_dataset_match(network: Network) -> None:
    """網路的輸入形狀、類別數跟 N-MNIST 對不上時 raise ValueError。不讀檔，入口在建結果資料夾之前呼叫。

    類別數：膜電位回歸、頻率是最後一層的神經元數，群體是神經元數 ÷ 每組幾顆。
    """
    dataset_shape = (INFO.channels, INFO.height, INFO.width)
    if network.input_shape != dataset_shape:
        raise ValueError(f"網路的輸入形狀 {network.input_shape} 跟 N-MNIST 的 {dataset_shape} 對不上，"
                         f"model.input_shape 要照資料集寫")
    if network.n_classes != INFO.n_classes:
        raise ValueError(f"網路解碼出 {network.n_classes} 類，N-MNIST 是 {INFO.n_classes} 類，"
                         f"最後一層的神經元數（群體解碼要除以每組幾顆）要照資料集寫")


def load_samples(network: Network, data: DataConfig, split: str) -> Samples:
    """照 data 節抽 split（train、val、test）的樣本，交出 salt 的輸入事件跟標籤。

    split 不是 train、val、test，或 data 節沒寫這個 split 時 raise ValueError；
    網路跟資料集對不上時同 check_dataset_match；筆數超出 split 的筆數時由 data raise ValueError。
    """
    if split not in SPLITS:
        raise ValueError(f"split 只收 {list(SPLITS)}，拿到 {split!r}")
    sampling = getattr(data, split)
    if sampling is None:
        raise ValueError(f"data 節沒寫 {split}，有寫的是 {list(data.splits)}")
    check_dataset_match(network)
    split_data = load_split(split, sampling.n_samples, sampling.seed, data.max_events)
    sources = split_data.c * (INFO.height * INFO.width) + split_data.y * INFO.width + split_data.x
    events = make_input_events(split_data.times, sources, split_data.n_real_events, network.input_shape)
    return Samples(events=events, labels=split_data.labels)
