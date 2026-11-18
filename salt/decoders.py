"""解碼：最後一層每顆神經元的值 → 每個類別一個分數。三種：膜電位回歸、頻率、群體。

解碼不知道是浮點版還是整數版：網路把最後一層整理成兩個「每顆神經元一個數」的陣列才交給它：
- 最後的 V，物理尺度：整數版的暫存器值已經由網路換回。
- 強度總和：浮點版是每一步強度加總的總和，整數版沒有 fire 強度，是 fire 次數。浮點版的強度在 forward
  時只有 0 或 1，加總就是 fire 次數，兩者一致。
解碼方式是網路的一部分：建網路時用 check 檢查最後一層配不配。解碼方式是 frozen dataclass、沒有陣列，
跟網路一起當 jit 的固定參數。
"""
import math
from dataclasses import dataclass
from typing import Protocol

import jax
import jax.numpy as jnp

from salt.checks import check_int
from salt.layers.layer import Layer


class Decoder(Protocol):
    """解碼方式的約定。只當文件用，實際靠 duck typing。"""

    def check(self, last_layer: Layer, name: str) -> None:
        """最後一層（名字 name）跟這種解碼不配時 raise ValueError。"""
        ...

    def n_classes(self, last_layer: Layer) -> int:
        """接在 last_layer 後面時有幾個類別。"""
        ...

    def scores(self, v_final: jax.Array, total_strength: jax.Array) -> jax.Array:
        """(..., 神經元數) 的最後的 V、強度總和 → (..., 類別數) 的分數。"""
        ...


@dataclass(frozen=True)
class MembraneRegression:
    """膜電位回歸：每顆輸出神經元最後的 V 就是那一類的分數。最後一層要不 fire：fire 時 V 歸 0，
    分數會變成最後一次 fire 之後剩下的 V。"""

    def check(self, last_layer: Layer, name: str) -> None:
        if last_layer.config.fires:
            raise ValueError(f"膜電位回歸的分數是最後一層最後的 V，最後一層要不 fire，{name} 卻會 fire")

    def n_classes(self, last_layer: Layer) -> int:
        return math.prod(last_layer.output_shape)

    def scores(self, v_final: jax.Array, total_strength: jax.Array) -> jax.Array:
        return v_final


@dataclass(frozen=True)
class Rate:
    """頻率：每顆輸出神經元的強度總和就是那一類的分數。最後一層要會 fire：不 fire 時分數都是 0。"""

    def check(self, last_layer: Layer, name: str) -> None:
        _check_fires("頻率", last_layer, name)

    def n_classes(self, last_layer: Layer) -> int:
        return math.prod(last_layer.output_shape)

    def scores(self, v_final: jax.Array, total_strength: jax.Array) -> jax.Array:
        return total_strength


@dataclass(frozen=True)
class Population:
    """群體：輸出神經元依序每 group_size 顆一組，一組的強度總和是一個類別的分數。
    例：50 顆、每組 5 顆是 10 個類別，神經元 0 ~ 4 是第 0 類。最後一層要會 fire，神經元數要是 group_size 的倍數。"""
    group_size: int   # 每組幾顆，≥ 1

    def __post_init__(self):
        check_int("group_size", self.group_size, 1)

    def check(self, last_layer: Layer, name: str) -> None:
        _check_fires("群體", last_layer, name)
        n_neurons = math.prod(last_layer.output_shape)
        if n_neurons % self.group_size != 0:
            raise ValueError(f"群體解碼每 {self.group_size} 顆一組，最後一層 {name} 的 {n_neurons} 顆分不成整組")

    def n_classes(self, last_layer: Layer) -> int:
        return math.prod(last_layer.output_shape) // self.group_size

    def scores(self, v_final: jax.Array, total_strength: jax.Array) -> jax.Array:
        groups = total_strength.reshape(total_strength.shape[:-1] + (-1, self.group_size))
        return jnp.sum(groups, axis=-1)


# 種類名 → 解碼方式的型別。config 讀取照 `decoder: {type: ...}` 查這張表，存讀存網路時記種類名、讀回時也查它
DECODER_TYPES = {"membrane_regression": MembraneRegression, "rate": Rate, "population": Population}


def predict(scores: jax.Array) -> jax.Array:
    """預測：分數最大的類別，同分時取編號小的（要跟硬體一致）。scores (..., 類別數) → (...) int32。"""
    return jnp.argmax(scores, axis=-1).astype(jnp.int32)


def _check_fires(kind: str, last_layer: Layer, name: str) -> None:
    """頻率、群體加總的是 fire 強度，最後一層不 fire 時 raise ValueError。"""
    if not last_layer.config.fires:
        raise ValueError(f"{kind}解碼加總最後一層的 fire 強度，最後一層要會 fire，{name} 卻不 fire")
