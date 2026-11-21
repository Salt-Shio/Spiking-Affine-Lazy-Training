"""整批跑：一份輸入事件自己分批跑網路，每批執行呼叫的人交給它的計算，交回每一批算出來的數。

forward 跟那段計算一起編譯，完整陣列留在 GPU，只有算出來的數跟需求量搬出來。每批跑完把需求量交給容量處理，
放不下就用放大後的容量、同一份權重重跑這一批，交出的值保證沒有被截掉。跨批要相加還是往下接，由呼叫的人自己做。
val、eval、量暫存器寬度、notebook 用它；訓練每批要先更新權重才跑下一批，用訓練包裝。
"""
from collections.abc import Callable, Mapping
from functools import partial
from typing import Any

import jax
import numpy as np

from salt.checks import check_int
from salt.events import InputEvents
from salt.network import LayerCapacity, Network, hashable_chunk_sizes
from salt.run.capacity import CapacityHandler, max_demands


def float_run_batches(handler: CapacityHandler, weights: Mapping[str, Any], events: InputEvents, *,
                      batch_size: int, compute: Callable[[InputEvents, Any], Any],
                      chunk_sizes: Mapping[str, int] | None = None, trace: bool = False) -> list[Any]:
    """浮點版：全部樣本分批跑網路，交回每一批 compute 算出來的數。

    weights: 層名 → 浮點權重，每一批都用這一份。
    chunk_sizes: 層名 → 一步最多拿幾欄；記軌跡時可以不給（一律 1），給了不是 1 的值由網路報錯。
    其他參數、回傳、錯誤見 _run_batches。chunk_sizes 不是 dict 時 raise TypeError。
    """
    return _run_batches(handler, partial(_float_batch, chunk_sizes=hashable_chunk_sizes(chunk_sizes)), weights,
                        events, batch_size=batch_size, compute=compute, trace=trace)


def int_run_batches(handler: CapacityHandler, params: Mapping[str, Any], events: InputEvents, *,
                    batch_size: int, compute: Callable[[InputEvents, Any], Any],
                    trace: bool = False) -> list[Any]:
    """整數版：全部樣本分批跑網路，交回每一批 compute 算出來的數。整數版一欄一步，沒有 chunk_size。

    params: 層名 → 量化參數，每一批都用這一份。
    其他參數、回傳、錯誤見 _run_batches。
    """
    return _run_batches(handler, _int_batch, params, events, batch_size=batch_size, compute=compute, trace=trace)


def _run_batches(handler: CapacityHandler, run_batch: Callable, values, events: InputEvents, *, batch_size: int,
                 compute: Callable, trace: bool) -> list[Any]:
    """分批 → 每一批交給容量處理的 run_until_fits 跑（放不下就放大容量、同一份權重重跑）。浮點版、整數版共用這一份。

    handler: 容量處理，帶著要跑的網路；跑的時候放大的容量留在它身上，下次接著用。
    run_batch: 跑一批的編譯過的函式（_float_batch 或 _int_batch），交出 (compute 的結果, 這批最大的需求量)。
    values: 浮點權重或量化參數，原樣交給 run_batch。
    events: 全部樣本的輸入事件，時間、來源編號是 (筆數, 長度)。
    batch_size: 每批幾筆，≥ 1；只影響速度、記憶體，不影響結果。湊不滿的最後一批照跑：形狀不同，多編譯一次。
    compute: compute(這批的輸入事件, 這批 forward 交出的 NetworkOutput) → 這批要的數：陣列，或陣列組成的
        dict、tuple。在 GPU 上把完整陣列縮減成要的數，只有這些數搬出 GPU。跟 forward 一起編譯：
        同一個函式物件、同一組容量、同樣筆數的批只編譯一次；每次傳新的 lambda 每次都重新編譯。
    trace: True 時 forward 多交每一步的 V、時間、是不是真事件。
    回傳 list，照批的順序，每一批是 compute 交出的數（numpy 陣列）。跨批要相加還是往下接由呼叫的人做，例如
    np.concatenate([p["scores"] for p in parts])、sum(p["fires"] for p in parts)。要注意：
    - 最後一批湊不滿時筆數比較少；每筆一列的數只能往下接，相加會被 numpy 自動延展，只有 1 筆時不報錯、結果錯。
    - 容量放大後，後面的批步數、事件流長度會變，形狀跟著容量變的陣列（例如每一步的 V）每批形狀不一定一樣。

    型別不對 raise TypeError；沒有樣本時 raise ValueError。權重、容量、chunk_sizes 跟網路對不上時由網路報錯。
    """
    if not isinstance(handler, CapacityHandler):
        raise TypeError(f"handler 要是 CapacityHandler，拿到 {type(handler).__name__}")
    _check_events(events)
    check_int("batch_size", batch_size, 1)
    if not callable(compute):
        raise TypeError(f"compute 要是函式，拿到 {type(compute).__name__}")
    if not isinstance(trace, bool):
        raise TypeError(f"trace 要是 bool，拿到 {trace!r}")
    parts = []
    n_samples = events.times.shape[0]
    for start in range(0, n_samples, batch_size):
        batch = InputEvents(times=events.times[start:start + batch_size],
                            sources=events.sources[start:start + batch_size],
                            n_real_events=events.n_real_events[start:start + batch_size])
        computed = handler.run_until_fits(partial(run_batch, values, batch, network=handler.network, trace=trace,
                                                  compute=compute))
        parts.append(jax.device_get(computed))
    return parts


@partial(jax.jit, static_argnames=("network", "chunk_sizes", "trace", "compute"))
def _float_batch(weights, events: InputEvents, capacities: dict[str, LayerCapacity], *, network: Network,
                 chunk_sizes: tuple | None, trace: bool, compute: Callable):
    """浮點版跑一批：forward、呼叫的人的計算、這批最大的需求量，一起編譯。
    容量的欄位是 static，dict 直接傳進來；chunk_sizes 是 (層名, 值) 的 tuple。"""
    output = network.float_forward(weights, events, capacities=capacities,
                                   chunk_sizes=None if chunk_sizes is None else dict(chunk_sizes), trace=trace)
    return compute(events, output), max_demands(output)


@partial(jax.jit, static_argnames=("network", "trace", "compute"))
def _int_batch(params, events: InputEvents, capacities: dict[str, LayerCapacity], *, network: Network,
               trace: bool, compute: Callable):
    """整數版跑一批：forward、呼叫的人的計算、這批最大的需求量，一起編譯。"""
    output = network.int_forward(params, events, capacities=capacities, trace=trace)
    return compute(events, output), max_demands(output)


def _check_events(events) -> None:
    """events 要是一批輸入事件、至少一筆：不是 InputEvents 時 raise TypeError，形狀不對、沒有樣本時 raise ValueError。"""
    if not isinstance(events, InputEvents):
        raise TypeError(f"events 要是 InputEvents，拿到 {type(events).__name__}")
    if np.ndim(events.times) != 2:
        raise ValueError(f"events 要是全部樣本：時間、來源編號是 (筆數, 長度)，拿到形狀 {np.shape(events.times)}")
    if np.shape(events.times)[0] == 0:
        raise ValueError("events 沒有樣本")
