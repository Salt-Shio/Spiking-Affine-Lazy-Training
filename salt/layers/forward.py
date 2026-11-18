"""一層的 forward：建佇列 → 掃描 → 抽輸出。浮點版吃浮點權重，整數版吃量化參數，conv、fc 都走這裡。

層把層設定（浮點版）或量化參數（整數版）拆開交給掃描。容量由呼叫的人傳進來：conv 有佇列欄數；會 fire 的層
有輸出 spike 數，浮點版另有多掃次數。不 fire 的層沒有輸出事件流，這兩項都是 None。浮點版另外要 chunk_size。
一次跑一筆樣本，一批用 vmap。
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from salt.events import EventStream, InputEvents
from salt.layers.extract import extract_spikes, step_times
from salt.layers.layer import Layer
from salt.quant_params import QuantParams
from salt.scan.float_scan import FloatScanResult, float_scan
from salt.scan.int_scan import IntScanResult, int_scan
from salt.scan.scan_queue import ScanQueue


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class LayerDemand:
    """一筆樣本一層的需求量，跟容量同名、同單位，給容量處理判斷夠不夠。"""
    queue_columns: jax.Array | None  # int32 純量，佇列要幾欄（最擠的位置真事件數 + 1）；fc 沒有，是 None
    out_spikes: jax.Array | None     # int32 純量，fire 了幾次；不 fire 的層是 None
    extra_steps: jax.Array | None    # int32 純量，浮點版要掃幾次的上界減掉沒 fire 時的步數；
                                     # 整數版、不 fire 的層是 None


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class LayerOutput:
    """一筆樣本一層 forward 交出的東西。"""
    out_events: EventStream | None             # 輸出事件流，給下一層；不 fire 的層沒有，是 None
    result: FloatScanResult | IntScanResult    # 掃描的結果
    demand: LayerDemand                        # 需求量
    step_times: jax.Array | None    # (神經元數, 步數) int32，每一步處理的輸入事件的時間；記軌跡才有
    step_is_real: jax.Array | None  # (神經元數, 步數) bool，這一步是不是真事件（conv 補的那欄、空欄不是）；記軌跡才有


def float_forward(layer: Layer, weights: jax.Array, events: InputEvents | EventStream, *,
                  queue_columns: int | None, out_spikes: int | None, extra_steps: int | None, chunk_size: int,
                  trace: bool = False) -> LayerOutput:
    """浮點版一層的 forward。

    weights: 浮點權重表，形狀 layer.weight_shape。
    events: 一筆樣本的輸入：網路的第一層是輸入事件（沒有增益），之後是上一層的輸出事件流（增益乘進權重）。
    queue_columns: conv 的佇列容量；fc 是 None。
    out_spikes: 輸出 spike 數的容量；extra_steps: 多掃次數。不 fire 的層兩個都是 None。
    chunk_size: 一步最多拿幾欄。trace: True 時多交每一步的 V、時間、是不是真事件，chunk_size 要是 1。
    權重形狀不對、會不會 fire 跟 out_spikes 對不上時 raise ValueError；其他容量、設定不合時由建佇列、掃描報錯。
    """
    _check_events(events)
    weights = jnp.asarray(weights, dtype=jnp.float32)
    _check_weight_shape("weights", weights.shape, layer)
    _check_out_spikes(layer, out_spikes)
    queue, queue_columns_needed = layer.build_queue(events, queue_columns)
    gains = events.gains if isinstance(events, EventStream) else None
    cfg = layer.config
    result = float_scan(queue, weights, gains, tau=cfg.tau, v_th=cfg.v_th, alpha=cfg.alpha,
                        chunk_size=chunk_size, extra_steps=extra_steps, trace=trace)
    return _finish(queue, events, result, result.spike_strength, queue_columns_needed, result.extra_steps_needed,
                   out_spikes, trace)


def int_forward(layer: Layer, params: QuantParams, events: InputEvents | EventStream, *,
                queue_columns: int | None, out_spikes: int | None, trace: bool = False) -> LayerOutput:
    """整數版一層的 forward。V 是暫存器值，換回物理尺度不在這裡做。

    params: 這層的量化參數。權重碼形狀要是 layer.weight_shape；會 fire 的層要有門檻，不 fire 的層不能有。
    events: 一筆樣本的輸入，同 float_forward；事件流的增益不用（整數版一律是 1）。
    queue_columns、out_spikes: 同 float_forward。整數版一欄一步，沒有多掃次數、chunk_size。
    trace: True 時多交每一步寫回之後的值、時間、是不是真事件。
    params 不是 QuantParams 時 raise TypeError；權重碼形狀、門檻、out_spikes 跟層對不上時 raise ValueError。
    """
    _check_events(events)
    if not isinstance(params, QuantParams):
        raise TypeError(f"params 要是 QuantParams，拿到 {type(params).__name__}")
    _check_weight_shape("weight_codes", params.weight_codes.shape, layer)
    if layer.config.fires and params.v_th is None:
        raise ValueError("這層會 fire，量化參數卻沒有門檻")
    if not layer.config.fires and params.v_th is not None:
        raise ValueError("這層不 fire，量化參數卻有門檻")
    _check_out_spikes(layer, out_spikes)
    queue, queue_columns_needed = layer.build_queue(events, queue_columns)
    spec = params.spec
    result = int_scan(queue, params.weight_codes, params.decay_table, v_th=params.v_th, f_a=spec.f_a, f_V=spec.f_V,
                      register_bits=params.register_bits, round_mode=spec.round_mode,
                      overflow_mode=spec.overflow_mode, trace=trace)
    spike_gains = jnp.ones(result.fired.shape, dtype=jnp.float32)   # 整數版的增益一律是 1
    return _finish(queue, events, result, spike_gains, queue_columns_needed, None, out_spikes, trace)


def _check_events(events) -> None:
    """events 要是 InputEvents 或 EventStream，不是時 raise TypeError。"""
    if not isinstance(events, (InputEvents, EventStream)):
        raise TypeError(f"events 要是 InputEvents 或 EventStream，拿到 {type(events).__name__}")


def _check_weight_shape(name: str, shape: tuple[int, ...], layer: Layer) -> None:
    """權重表形狀要等於 layer.weight_shape，不是時 raise ValueError。"""
    if tuple(shape) != layer.weight_shape:
        raise ValueError(f"{name} 的形狀要是 (channel 數, 權重位置數) {layer.weight_shape}，拿到 {tuple(shape)}")


def _check_out_spikes(layer: Layer, out_spikes: int | None) -> None:
    """會 fire 的層要給 out_spikes；不 fire 的層沒有輸出事件流，要是 None。對不上時 raise ValueError。"""
    if layer.config.fires and out_spikes is None:
        raise ValueError("會 fire 的層要給輸出 spike 數的容量 out_spikes")
    if not layer.config.fires and out_spikes is not None:
        raise ValueError(f"不 fire 的層沒有輸出事件流，out_spikes 要是 None，拿到 {out_spikes}")


def _finish(queue: ScanQueue, events: InputEvents | EventStream, result: FloatScanResult | IntScanResult,
            spike_gains: jax.Array, queue_columns_needed: jax.Array | None, extra_steps_needed: jax.Array | None,
            out_spikes: int | None, trace: bool) -> LayerOutput:
    """掃描之後兩種算法共用的部分：抽輸出、整理需求量、記軌跡時算每一步的時間。
    out_spikes 是 None 就是不 fire 的層（_check_out_spikes 檢查過），不抽輸出。"""
    event_times = jnp.asarray(events.times, dtype=jnp.int32)
    out_events = n_fired = None
    if out_spikes is not None:
        out_events, n_fired = extract_spikes(queue, result.fired, result.fire_column, spike_gains, event_times,
                                             out_spikes)
    demand = LayerDemand(queue_columns=queue_columns_needed, out_spikes=n_fired, extra_steps=extra_steps_needed)
    times = is_real = None
    if trace:
        times, is_real = step_times(queue, event_times, *result.fired.shape)
    return LayerOutput(out_events=out_events, result=result, demand=demand, step_times=times, step_is_real=is_real)
