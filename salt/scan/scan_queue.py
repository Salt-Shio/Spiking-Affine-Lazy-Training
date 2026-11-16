"""掃描吃的表：conv、fc 的建佇列都交出這一種，浮點版、整數版掃描都吃它。

一列是一批共用同一串事件的神經元，一欄是一筆事件。第 c 個 channel 在第 r 列第 j 欄用的權重是
權重表第 c 列、第 weight_index[r, j] 格。只有前 n_real[r] 欄是真事件，之後的欄權重當 0：
空欄的 Δt 由建佇列填 0，衰減後 V 不變；conv 真事件後補的那欄 Δt 不是 0，只衰減、不加權重。
神經元編號 = channel × 列數 + 列：conv 的列是輸出位置 y × W + x，fc 只有一列。
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class ScanQueue:
    """一層的表。由建佇列在 jit 裡產生，不檢查。"""
    delta_t: jax.Array       # (列數, 欄數) int32，跟前一欄的時間差（ms），第一欄跟 0 比；空欄是 0
    weight_index: jax.Array  # (列數, 欄數) int32，這欄用權重表的哪一格；只有真事件的欄有意義
    event_index: jax.Array   # (列數, 欄數) int32，這欄是輸入事件流的第幾筆；只有真事件的欄有意義
    n_real: jax.Array        # (列數,) int32，前幾欄是真事件；容量不夠時會超過欄數

    @property
    def n_rows(self) -> int:
        return self.delta_t.shape[0]

    @property
    def n_columns(self) -> int:
        return self.delta_t.shape[1]


def per_neuron(row_values: jax.Array, n_channels: int) -> jax.Array:
    """每一列一份的值 (列數, ...) 展開成每顆神經元一份 (channel 數 × 列數, ...)：同一列的各個 channel 同一個值。"""
    return jnp.tile(row_values, (n_channels,) + (1,) * (row_values.ndim - 1))


def take_weights(queue: ScanQueue, weights: jax.Array) -> jax.Array:
    """每顆神經元每一欄的權重，(channel 數 × 列數, 欄數)，dtype 跟 weights 一樣。

    weights: (channel 數, 權重位置數) 權重表，浮點權重、整數權重碼都可以。
    前 n_real 欄取權重表的值，之後的欄是 0；那些欄的 weight_index 是什麼都不影響。
    """
    n_channels = weights.shape[0]
    taken = jnp.take(weights, queue.weight_index, axis=1, mode="clip")  # (channel 數, 列數, 欄數)
    is_real = jnp.arange(queue.n_columns)[None, :] < queue.n_real[:, None]
    taken = jnp.where(is_real[None, :, :], taken, jnp.zeros((), dtype=weights.dtype))
    return taken.reshape(n_channels * queue.n_rows, queue.n_columns)
