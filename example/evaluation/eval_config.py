"""eval config：一次評估的全部設定，兩節 data、batch_size。

只寫「怎麼評」：要評的模型檔由命令列給，評浮點、評量化是同一份 config。沒有 chunk_size：浮點模型用模型檔裡存的
train 用的 chunk_size，eval config 不用知道網路結構。
"""
from dataclasses import dataclass

from example.dataset import DataConfig
from salt.checks import check_int


@dataclass(frozen=True)
class EvalConfig:
    """eval config。例：

        data:
          max_events: 2000
          test: {n_samples: 10000, seed: 0}
        batch_size: 16

    建立時檢查 data 剛好寫一個 split，train、val、test 都收。型別不對 raise TypeError，其餘 raise ValueError。
    """
    data: DataConfig
    batch_size: int   # ≥ 1，只影響速度、記憶體，不影響結果

    def __post_init__(self):
        if not isinstance(self.data, DataConfig):
            raise TypeError(f"data 要是 DataConfig，拿到 {type(self.data).__name__}")
        check_int("batch_size", self.batch_size, 1)
        if len(self.data.splits) != 1:
            raise ValueError(f"data 節要剛好寫一個 split（要評的樣本），拿到 {list(self.data.splits)}")

    @property
    def split(self) -> str:
        """評哪個 split。"""
        return self.data.splits[0]
