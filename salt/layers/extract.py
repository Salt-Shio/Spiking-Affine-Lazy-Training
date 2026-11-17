"""抽輸出：conv、fc 共用。把掃描結果裡 fire 的格子換成輸出事件流，記軌跡時另算每一步的時間。

fire 的那一格知道是第幾欄，用表上這一欄的事件編號找到觸發它的輸入事件：spike 的時間是那筆事件的時間，
來源是 fire 的神經元編號（channel × 列數 + 列），增益是 fire 那筆自己的強度。
排序照觸發事件在輸入裡的順序；同一筆事件讓好幾顆神經元 fire 時，照神經元編號由小到大。
"""
import jax
import jax.numpy as jnp

from salt.checks import check_int
from salt.events import EventStream
from salt.scan.scan_queue import ScanQueue, per_neuron


def extract_spikes(queue: ScanQueue, fired: jax.Array, fire_column: jax.Array, spike_gains: jax.Array,
                   event_times: jax.Array, out_spikes: int) -> tuple[EventStream, jax.Array]:
    """一筆樣本一層的 fire → 輸出事件流，回傳 (事件流, fire 了幾次)。

    queue: 這層的表。
    fired、fire_column: (神經元數, 步數)，掃描結果的有沒有 fire、fire 的是第幾欄。
    spike_gains: (神經元數, 步數) 每個 spike 的增益：浮點版是 fire 那筆自己的強度，整數版傳全 1。
    event_times: (輸入事件流長度,) 這層輸入事件的時間。
    out_spikes: 輸出事件流的容量，≥ 1。
    fire 了幾次是 int32 純量，就是輸出 spike 數的需求量。超過 out_spikes 時事件流只裝得下 out_spikes 筆、
    而且不是最早的那幾筆，這次的結果不能用，要放大容量重跑。
    """
    check_int("out_spikes", out_spikes, 1)
    n_fired = jnp.sum(fired, dtype=jnp.int32)
    neuron, step = jnp.nonzero(fired, size=out_spikes, fill_value=0)
    is_real = jnp.arange(out_spikes) < n_fired

    column = jnp.clip(fire_column[neuron, step], 0, queue.n_columns - 1)
    event = queue.event_index[neuron % queue.n_rows, column]
    # 空位排到最後；同一筆事件照神經元編號（lexsort 最後一個鍵是主鍵）
    order = jnp.lexsort((neuron, jnp.where(is_real, event, event_times.shape[0])))
    times = jnp.where(is_real, jnp.take(event_times, event, mode="clip"), 0)
    sources = jnp.where(is_real, neuron, 0)
    gains = jnp.where(is_real, spike_gains[neuron, step], 0.0)
    stream = EventStream(times=times[order].astype(jnp.int32), sources=sources[order].astype(jnp.int32),
                         gains=gains[order].astype(jnp.float32), n_real_events=jnp.minimum(n_fired, out_spikes))
    return stream, n_fired


def step_times(queue: ScanQueue, event_times: jax.Array, n_neurons: int, n_steps: int
               ) -> tuple[jax.Array, jax.Array]:
    """記軌跡時每一步的時間、這一步是不是真事件，回傳兩個 (神經元數, 步數)：int32 的時間、bool。

    記軌跡時一步一欄（浮點版 chunk_size 是 1、整數版本來就是），第 k 步就是第 k 欄。這一步處理的是真事件時，
    時間是那筆輸入事件的時間；不是時（conv 真事件後補的那欄、空欄、浮點版多掃的步）標成不是真事件，時間填 0。
    """
    n_channels = n_neurons // queue.n_rows
    step = jnp.arange(n_steps)
    column = jnp.minimum(step, queue.n_columns - 1)
    is_real = step[None, :] < jnp.minimum(queue.n_real, queue.n_columns)[:, None]   # (列數, 步數)
    times = jnp.where(is_real, jnp.take(event_times, queue.event_index[:, column], mode="clip"), 0)
    return per_neuron(times.astype(jnp.int32), n_channels), per_neuron(is_real, n_channels)
