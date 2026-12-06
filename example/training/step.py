"""train step：一批資料跑網路、解碼、算 loss、求梯度、更新權重，另外算好這批要記的數（metrics）。

salt 的訓練包裝負責編譯、容量；這裡只寫一批怎麼算。forward 由訓練包裝交進來（綁好容量、chunk_size），
包在 loss 裡才能求梯度；forward 交出的輸出原樣當第 4 樣交回，訓練包裝從裡面取需求量。
metrics 是 dict，名字 → 這批算好的數；多記一個數在這裡加一行，epoch 迴圈照 key 統一處理：
- loss：這批 cross entropy 的平均。
- <層名>/firing_rate：會 fire 的層，這批每筆 firing rate 的平均。
- <層名>/fire_counts：會 fire 的層，每顆神經元這批 fire 幾次（陣列），epoch 迴圈合成 dormant 比例，不進 csv。
- <層名>/grad_norm：每層，梯度裡那層的部分取範數。
"""
from collections.abc import Callable

import jax
import jax.numpy as jnp
import optax

from example.dataset import Samples
from example.eval_metrics import sample_losses
from example.training.monitor import layer_fires
from salt.network import Network

FIRE_COUNTS = "fire_counts"   # metrics 裡每顆神經元 fire 次數的指標名，epoch 迴圈把它換成 dormant 比例


def make_train_step(network: Network, optimizer: optax.GradientTransformation) -> Callable:
    """交回 train_step(weights, opt_state, batch, forward) → (新權重, 新 optimizer 狀態, metrics, forward 交出的輸出)。

    一個 run 建一次：訓練包裝照函式物件留編譯結果，每批傳同一個 train_step 只編譯一次。
    batch 是 Samples（這批的輸入事件跟整數標籤）。
    """
    def train_step(weights, opt_state, batch: Samples, forward):
        def loss_fn(weights):
            output = forward(weights, batch.events)
            return jnp.mean(sample_losses(output.scores, batch.labels)), output

        (loss, output), grads = jax.value_and_grad(loss_fn, has_aux=True)(weights)
        updates, new_opt_state = optimizer.update(grads, opt_state, weights)
        new_weights = optax.apply_updates(weights, updates)

        metrics = {"loss": loss}
        for name, fires in layer_fires(network, batch.events, output).items():
            metrics[f"{name}/firing_rate"] = jnp.mean(fires.firing_rate)
            metrics[f"{name}/{FIRE_COUNTS}"] = jnp.sum(fires.fire_counts, axis=0)
        for name in network.names:
            metrics[f"{name}/grad_norm"] = jnp.linalg.norm(grads[name])
        return new_weights, new_opt_state, metrics, output

    return train_step
