"""訓練監測：從 forward 的結果算 loss、每層的 firing rate、每顆神經元 fire 幾次、dormant 比例。

train step 跟 val 共用同一份：fire 的統計在編譯過的函式裡從 forward 結果算出來，只有算好的數搬出 GPU。
只算會 fire 的層：不 fire 的層（例如膜電位回歸的輸出層）沒有 fire，記了一直是 0。
- firing rate：每筆 fire 加總 ÷（神經元數 × 這層輸入的真事件數）。第一層的輸入是輸入事件，之後是上一層
  的輸出事件流。輸入一筆真事件都沒有時分母當 1，firing rate 是 0。
- dormant：每顆神經元的 fire 次數 ÷ 這層平均，≤ DORMANT_RATIO 算 dormant，報比例。firing rate 正常不代表
  神經元都在工作，兩者原料都是 fire 次數，差在縮減方式。
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from salt.events import InputEvents
from salt.network import Network, NetworkOutput

DORMANT_RATIO = 0.1   # fire 次數 ÷ 這層平均 ≤ 這個值就算 dormant


class LayerFires(NamedTuple):
    """一批樣本一層的 fire 統計。"""
    firing_rate: jax.Array   # (筆數,) float32，每筆的 firing rate
    fire_counts: jax.Array   # (筆數, 神經元數) float32，每筆每顆神經元 fire 幾次


def sample_losses(scores, labels) -> jax.Array:
    """每筆的 cross entropy：(筆數, 類別數) 的分數、(筆數,) 的整數標籤 → (筆數,)。
    train step 取平均當 loss；val loss、eval 的逐筆 loss 也用它，算法跟訓練一樣。"""
    return optax.softmax_cross_entropy_with_integer_labels(jnp.asarray(scores), jnp.asarray(labels))


def layer_fires(network: Network, events: InputEvents, output: NetworkOutput) -> dict[str, LayerFires]:
    """一批 forward 的結果 → 會 fire 的層名 → 這層每筆的 firing rate、每顆神經元 fire 幾次，照層的順序。

    events: 這批的輸入事件，第一層輸入的真事件數從這裡拿。
    在編譯過的函式裡呼叫。output.layers 的順序不一定是層的順序（JAX 攤開 dict 時照 key 排序），照 network.names 走。
    """
    stats = {}
    n_real_in = events.n_real_events
    for name, layer in zip(network.names, network.layers):
        layer_output = output.layers[name]
        if layer.config.fires:
            fire_counts = jnp.sum(layer_output.result.fired, axis=-1, dtype=jnp.float32)
            n_neurons = fire_counts.shape[-1]
            total = jnp.sum(fire_counts, axis=-1)
            firing_rate = total / (n_neurons * jnp.maximum(n_real_in, 1).astype(jnp.float32))
            stats[name] = LayerFires(firing_rate=firing_rate, fire_counts=fire_counts)
            n_real_in = layer_output.out_events.n_real_events
    return stats


def dormant_frac(fire_counts) -> float:
    """一層每顆神經元的 fire 次數（取平均或加總都可以，只看比值）→ dormant 的比例。

    每顆 ÷ 這層平均，≤ DORMANT_RATIO 算 dormant。例：平均 100 次、某顆 8 次，比值 0.08，算 dormant。
    整層都沒 fire（平均 0）時全部算 dormant，回 1.0。
    """
    counts = np.abs(np.asarray(fire_counts, dtype=np.float64))
    if counts.ndim != 1 or counts.size == 0:
        raise ValueError(f"fire_counts 要是 (神經元數,) 的陣列，拿到形狀 {counts.shape}")
    mean = counts.mean()
    if mean <= 0.0:
        return 1.0
    return float(np.mean(counts / mean <= DORMANT_RATIO))


def val_batch_stats(network: Network, events: InputEvents, output: NetworkOutput) -> dict:
    """val 交給整批跑的那段計算：這批的分數、每層每筆 firing rate 的和、每顆神經元 fire 幾次的和。

    交回的各批，分數往下接，後兩者相加，最後在外面算 val_accuracy、val_loss、val_firing_rate（和 ÷ 筆數）、
    val_dormant_frac。整批跑的 compute 只吃 (events, output)：epoch 迴圈一個 run 用 partial 綁一次 network，
    之後每個 epoch 傳同一個函式物件，不重新編譯。
    """
    fires = layer_fires(network, events, output)
    return {"scores": output.scores,
            "firing_rate_sum": {name: jnp.sum(f.firing_rate) for name, f in fires.items()},
            "fire_counts": {name: jnp.sum(f.fire_counts, axis=0) for name, f in fires.items()}}
