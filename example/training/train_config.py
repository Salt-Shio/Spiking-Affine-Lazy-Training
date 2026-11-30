"""train config：一次訓練的全部設定，四節 model、data、train、record。

model 節直接是 salt 的網路，data 節是資料集轉接的 DataConfig；train 節是 epoch 數、每批幾筆、亂數種子、
每層的 chunk_size、optimizer；record 節是權重快照每幾個 epoch 存一份。每個欄位都要寫，沒有預設值：
漏寫的話會靜靜變成別人的預設（例如 optax adamw 的 weight_decay 預設 1e-4）。

optimizer、學習率排程依 type: 查這裡的對照表（OPTIMIZER_TYPES、LR_TYPES），config 讀取的 TYPE_TABLES 指到它們。
lr 的起始值跟排程寫在 optimizer 的 lr 小節：lr 小節就是 optax adamw 的 learning_rate 參數。
不用讀資料的跨欄位檢查在建立 TrainConfig 時做，讀 config 時就擋下來，不會建了結果資料夾才發現。
"""
from collections.abc import Callable
from dataclasses import dataclass

import optax

from example.dataset import DataConfig
from salt.checks import check_int, check_number
from salt.network import Network


@dataclass(frozen=True)
class ConstantLR:
    """每一步都用同一個 lr。"""
    value: float   # > 0

    def __post_init__(self):
        check_number("value", self.value, 0, low_inclusive=False)


@dataclass(frozen=True)
class CosineLR:
    """照餘弦從 init_value 降到 init_value × final_ratio，總步數由程式算（epochs × 每個 epoch 的批數）。"""
    init_value: float    # > 0
    final_ratio: float   # 0 ~ 1，最後剩起始值的幾倍

    def __post_init__(self):
        check_number("init_value", self.init_value, 0, low_inclusive=False)
        check_number("final_ratio", self.final_ratio, 0, low_inclusive=True, high=1)


LR_TYPES = {"constant": ConstantLR, "cosine": CosineLR}


@dataclass(frozen=True)
class AdamW:
    """標準 AdamW（optax.adamw），eps_root、nesterov、mu_dtype、mask 不開放。"""
    lr: ConstantLR | CosineLR
    weight_decay: float   # ≥ 0
    b1: float             # 0 ~ 1（不含 1）
    b2: float             # 0 ~ 1（不含 1）
    eps: float            # > 0

    def __post_init__(self):
        if type(self.lr) not in LR_TYPES.values():
            raise TypeError(f"lr 要是 {[t.__name__ for t in LR_TYPES.values()]} 其中一種（LR_TYPES），"
                            f"拿到 {type(self.lr).__name__}")
        check_number("weight_decay", self.weight_decay, 0, low_inclusive=True)
        _check_decay_rate("b1", self.b1)
        _check_decay_rate("b2", self.b2)
        check_number("eps", self.eps, 0, low_inclusive=False)


OPTIMIZER_TYPES = {"adamw": AdamW}


@dataclass(frozen=True)
class TrainSettings:
    """train 節。"""
    epochs: int                  # ≥ 1
    batch_size: int              # ≥ 1，湊不滿一批的尾巴丟掉；val 每批也用它
    seed: int                    # ≥ 0，分成兩把 key：一把給初始權重、一把給打亂順序
    chunk_size: dict[str, int]   # 層名 → 一步最多拿幾欄，每層都要寫；層名在 TrainConfig 檢查
    optimizer: AdamW

    def __post_init__(self):
        check_int("epochs", self.epochs, 1)
        check_int("batch_size", self.batch_size, 1)
        check_int("seed", self.seed, 0)
        if type(self.optimizer) not in OPTIMIZER_TYPES.values():
            raise TypeError(f"optimizer 要是 {[t.__name__ for t in OPTIMIZER_TYPES.values()]} 其中一種"
                            f"（OPTIMIZER_TYPES），拿到 {type(self.optimizer).__name__}")


@dataclass(frozen=True)
class RecordSettings:
    """record 節。"""
    weight_snapshot_every: int   # 每幾個 epoch 存一份權重快照，≥ 1；不用 0 代表不存，best、final 照樣存

    def __post_init__(self):
        check_int("weight_snapshot_every", self.weight_snapshot_every, 1)


@dataclass(frozen=True)
class TrainConfig:
    """train config。建立時做不用讀資料的跨欄位檢查：
    - data 節剛好寫 train、val 兩個 split；
    - chunk_size 的層名跟網路的層一模一樣，值都是 ≥ 1 的 int；
    - batch_size 不超過 train 的筆數：一批都湊不滿時餘弦的總步數會是 0。
    型別不對 raise TypeError，其餘 raise ValueError。
    """
    model: Network
    data: DataConfig
    train: TrainSettings
    record: RecordSettings

    def __post_init__(self):
        for name, value, cls in (("model", self.model, Network), ("data", self.data, DataConfig),
                                 ("train", self.train, TrainSettings), ("record", self.record, RecordSettings)):
            if not isinstance(value, cls):
                raise TypeError(f"{name} 要是 {cls.__name__}，拿到 {type(value).__name__}")
        if self.data.splits != ("train", "val"):
            raise ValueError(f"train config 的 data 節要剛好寫 train、val，拿到 {list(self.data.splits)}；"
                             f"test 留給最後的評估")
        self.model.check_chunk_sizes(self.train.chunk_size)
        if self.train.batch_size > self.data.train.n_samples:
            raise ValueError(f"batch_size {self.train.batch_size} 比 train 的筆數 {self.data.train.n_samples} 大，"
                             f"一批都湊不滿")

    @property
    def batches_per_epoch(self) -> int:
        """每個 epoch 幾批：train 筆數 ÷ batch_size 取整數，湊不滿一批的尾巴丟掉。"""
        return self.data.train.n_samples // self.train.batch_size

    @property
    def total_steps(self) -> int:
        """總共更新幾步：epochs × 每個 epoch 的批數。餘弦排程用它當總步數。"""
        return self.train.epochs * self.batches_per_epoch


def build_optimizer(optimizer: AdamW, total_steps: int
                    ) -> tuple[optax.GradientTransformation, Callable[[int], float]]:
    """optimizer 節 → (optax 的 optimizer, 學習率排程)。排程吃第幾步（從 0 算），交回那一步的 lr。

    步數記在 optimizer 狀態裡；容量放不下那一步的更新被丟掉時步數也沒前進，排程不受重跑影響。
    total_steps 不是 ≥ 1 的 int 時 raise TypeError、ValueError。
    """
    check_int("total_steps", total_steps, 1)
    lr = optimizer.lr
    if isinstance(lr, ConstantLR):
        schedule = optax.constant_schedule(lr.value)
    else:
        schedule = optax.cosine_decay_schedule(init_value=lr.init_value, decay_steps=total_steps,
                                               alpha=lr.final_ratio)
    adamw = optax.adamw(learning_rate=schedule, b1=optimizer.b1, b2=optimizer.b2, eps=optimizer.eps,
                        weight_decay=optimizer.weight_decay)
    return adamw, schedule


def _check_decay_rate(name: str, value) -> None:
    """Adam 的 b1、b2 要在 0 ~ 1、不含 1：等於 1 時偏差修正要除以 0。"""
    check_number(name, value, 0, low_inclusive=True, high=1)
    if value == 1:
        raise ValueError(f"{name} 要小於 1（偏差修正要除以 1 − {name}），拿到 {value}")
