"""fc 層：設定 FCConfig、接上輸入形狀的 FCLayer、建佇列。

建佇列：整層只有一列，每顆輸出神經元收整串輸入。每一欄是一筆輸入事件：Δt 是跟前一筆的時間差
（第一筆跟 0 比）、權重位置是來源編號、事件編號就是第幾筆。沒有佇列容量，欄數就是輸入事件流的長度。
"""
import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from salt.checks import check_int
from salt.events import EventStream, InputEvents
from salt.layers.layer import check_common_settings, sample_event_arrays
from salt.scan.scan_queue import ScanQueue


@dataclass(frozen=True, kw_only=True)
class FCConfig:
    """fc 層的設定。除了 name，每個欄位都要寫；不 fire 的層不寫 v_th、alpha。建立時檢查每個欄位。"""
    neurons: int                # 輸出神經元數
    tau: float                  # 衰減的時間常數，≥ 1
    fires: bool                 # 會不會 fire
    v_th: float | None = None   # 門檻，> 0；不 fire 的層不寫
    alpha: float | None = None  # 替代梯度的銳度，> 0；不 fire 的層不寫
    init_k: float               # 初始權重的尺度，> 0
    name: str | None = None     # 沒寫時由網路照順序取 fc1、fc2…

    def __post_init__(self):
        check_int("neurons", self.neurons, 1)
        check_common_settings(self)

    def build(self, input_shape: tuple[int, ...]) -> "FCLayer":
        """接在輸出形狀 input_shape 後面的 FCLayer，輸入任何形狀都攤平成一串。接不上時 raise ValueError。"""
        return FCLayer(config=self, input_shape=input_shape)


@dataclass(frozen=True)
class FCLayer:
    """fc 層：設定加上輸入形狀。輸入照列優先攤平，第 j 個輸入就是來源編號 j。"""
    config: FCConfig
    input_shape: tuple[int, ...]

    def __post_init__(self):
        if not isinstance(self.config, FCConfig):
            raise TypeError(f"config 要是 FCConfig，拿到 {type(self.config).__name__}")
        object.__setattr__(self, "input_shape", tuple(self.input_shape))
        if not self.input_shape:
            raise ValueError("fc 的輸入形狀至少要一維")
        for dim in self.input_shape:
            check_int("輸入形狀的每一維", dim, 1)

    @property
    def output_shape(self) -> tuple[int]:
        """(輸出神經元數,)。"""
        return (self.config.neurons,)

    @property
    def weight_shape(self) -> tuple[int, int]:
        """(輸出神經元數, 輸入數)：第 i 顆神經元收第 j 個輸入的權重在第 i 列、第 j 格。"""
        return (self.config.neurons, math.prod(self.input_shape))

    def build_queue(self, events: InputEvents | EventStream, queue_columns: int | None
                    ) -> tuple[ScanQueue, None]:
        """一筆樣本的輸入事件排成一列的表，回傳 (表, None)：fc 沒有佇列容量，不回報佇列要幾欄。

        events: 一筆樣本的輸入事件或事件流。
        queue_columns: 要是 None，不是時 raise ValueError。
        """
        if queue_columns is not None:
            raise ValueError(f"fc 層沒有佇列容量，queue_columns 要是 None（佇列長度就是輸入事件流的長度），"
                             f"拿到 {queue_columns}")
        times, sources, n_real_events = sample_event_arrays(events)

        length = times.shape[0]
        is_real = jnp.arange(length) < n_real_events
        real_times = jnp.where(is_real, times, 0)
        previous = jnp.concatenate([jnp.zeros(1, dtype=jnp.int32), real_times[:-1]])
        queue = ScanQueue(delta_t=jnp.where(is_real, real_times - previous, 0)[None, :],
                          weight_index=jnp.where(is_real, sources, 0)[None, :],
                          event_index=jnp.arange(length, dtype=jnp.int32)[None, :],
                          n_real=jnp.reshape(n_real_events, (1,)))
        return queue, None
