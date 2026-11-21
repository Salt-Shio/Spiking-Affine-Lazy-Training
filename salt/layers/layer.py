"""conv、fc 共用的部分：層的約定、兩種層都有的設定欄位檢查、初始權重、神經元編號跟座標互換。

層分兩個型別：設定（例如 ConvConfig）只放「算什麼」，開發者寫在 config；設定接上輸入形狀
（config.build(input_shape)）才是完整的層（例如 ConvLayer），算得出輸出形狀、權重表形狀，會建佇列。
兩個都是 frozen dataclass、沒有陣列，可以當 jit 的固定參數。
權重表一律是 (channel 數, 權重位置數)：第 c 個輸出 channel 用第 c 列。
"""
import math
from typing import Protocol

import jax
import jax.numpy as jnp
import numpy as np

from salt.checks import check_number
from salt.events import EventStream, InputEvents
from salt.scan.scan_queue import ScanQueue


class LayerConfig(Protocol):
    """層設定的約定。只當文件用，實際靠 duck typing。"""
    tau: float            # 衰減的時間常數，每 ms 衰減成 1 − 1/tau 倍
    fires: bool           # 會不會 fire
    v_th: float | None    # 門檻；不 fire 的層是 None
    alpha: float | None   # 替代梯度的銳度；不 fire 的層是 None
    init_k: float         # 初始權重的尺度
    name: str | None      # 沒寫時由網路照順序取

    def build(self, input_shape: tuple[int, ...]) -> "Layer":
        """接在輸出形狀 input_shape 後面的完整的層。接不上時 raise ValueError。"""
        ...


class Layer(Protocol):
    """完整的層的約定：層的 forward、初始權重、神經元編號互換用到這些。只當文件用，實際靠 duck typing。"""
    config: LayerConfig
    input_shape: tuple[int, ...]

    @property
    def output_shape(self) -> tuple[int, ...]:
        """輸出形狀。神經元編號是它照列優先攤平。"""
        ...

    @property
    def weight_shape(self) -> tuple[int, int]:
        """權重表形狀 (channel 數, 權重位置數)。"""
        ...

    def build_queue(self, events: InputEvents | EventStream, queue_columns: int
                    ) -> tuple[ScanQueue, jax.Array | None]:
        """一筆樣本的輸入事件排成表，回傳 (表, 佇列要幾欄)。
        佇列長度由輸入決定、用不到佇列容量的層（fc）不讀 queue_columns，第二個是 None。"""
        ...


def check_common_settings(config: LayerConfig) -> None:
    """conv、fc 都有的設定欄位：tau、fires、v_th、alpha、init_k、name。

    型別不對 raise TypeError；範圍不對、會不會 fire 跟 v_th、alpha 對不上時 raise ValueError。
    """
    check_number("tau", config.tau, 1, low_inclusive=True)
    if not isinstance(config.fires, bool):
        raise TypeError(f"fires 要是 bool，拿到 {config.fires!r}")
    if config.fires:
        if config.v_th is None or config.alpha is None:
            raise ValueError(f"會 fire 的層要寫 v_th、alpha，拿到 v_th={config.v_th}、alpha={config.alpha}")
        check_number("v_th", config.v_th, 0, low_inclusive=False)
        check_number("alpha", config.alpha, 0, low_inclusive=False)
    elif config.v_th is not None or config.alpha is not None:
        raise ValueError(f"不 fire 的層不寫 v_th、alpha（用不到門檻跟替代梯度），"
                         f"拿到 v_th={config.v_th}、alpha={config.alpha}")
    check_number("init_k", config.init_k, 0, low_inclusive=False)
    if config.name is not None:
        if not isinstance(config.name, str):
            raise TypeError(f"name 要是字串，拿到 {config.name!r}")
        if not config.name:
            raise ValueError("name 不能是空字串；不想取名就不寫，由網路照順序取")


def sample_event_arrays(events: InputEvents | EventStream) -> tuple[jax.Array, jax.Array, jax.Array]:
    """建佇列吃的一筆樣本：(時間, 來源編號, 真事件數)，轉成 int32 的 jax 陣列。

    建佇列一次建一筆，一批用 vmap；拿到一批（時間不是一維）時 raise ValueError。
    """
    times = jnp.asarray(events.times, dtype=jnp.int32)
    if times.ndim != 1:
        raise ValueError(f"一次建一筆樣本的佇列（一批用 vmap），拿到時間的形狀 {times.shape}")
    return (times, jnp.asarray(events.sources, dtype=jnp.int32),
            jnp.asarray(events.n_real_events, dtype=jnp.int32))


def init_weights(layer: Layer, key: jax.Array) -> jax.Array:
    """這層的初始權重，形狀 layer.weight_shape，float32。

    每格從 U(−limit, limit) 抽，limit = init_k ÷ √(權重位置數)：權重位置數就是一顆神經元收的輸入數（fan_in）。
    """
    n_positions = layer.weight_shape[1]
    limit = layer.config.init_k / math.sqrt(n_positions)
    return jax.random.uniform(key, layer.weight_shape, minval=-limit, maxval=limit)


def unravel_neurons(layer: Layer, neuron_ids) -> tuple[np.ndarray, ...]:
    """神經元編號換成輸出形狀上的座標，例如 conv 是 (channel, y, x)、fc 是 (第幾顆,)。

    神經元編號是輸出形狀照列優先攤平：conv 是 channel × H × W + y × W + x（H、W 是輸出面的高寬）。
    給 notebook 畫圖用，在 jit 外面呼叫。編號超出範圍時 numpy raise ValueError。
    """
    return np.unravel_index(np.asarray(neuron_ids), layer.output_shape)


def ravel_neurons(layer: Layer, coords: tuple) -> np.ndarray:
    """輸出形狀上的座標換成神經元編號，unravel_neurons 的反方向。座標超出範圍時 numpy raise ValueError。"""
    return np.ravel_multi_index(tuple(np.asarray(c) for c in coords), layer.output_shape)
