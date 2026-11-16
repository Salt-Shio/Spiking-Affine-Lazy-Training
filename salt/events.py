"""輸入事件、事件流：網路入口收的事件，跟層與層之間傳的事件。

輸入事件只經 make_input_events 建立：建立時檢查時間跟來源編號，jit 裡沒辦法報錯，
時間或來源編號不對時網路會照樣算完、結果是錯的。事件流只由 salt 的抽輸出產生，不檢查。
兩種都登記給 JAX，可以整個當參數傳進編譯過的函式、對一批樣本 vmap。
"""
import math
from dataclasses import dataclass

import jax
import numpy as np

_MAX_TIME = np.iinfo(np.int32).max   # 時間存 int32


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class InputEvents:
    """網路的輸入事件。用 make_input_events 建立；直接建就跳過檢查。

    一筆：times、sources 是 (長度,)，n_real_events 是純量；一批時最前面多一個筆數的維度。
    每筆前 n_real_events 格是真事件，後面是空位。空位的值沒有意義，用到的人靠 n_real_events 排除。
    """
    times: np.ndarray          # (..., 長度) int32，整數毫秒，真事件不遞減
    sources: np.ndarray        # (..., 長度) int32，來源編號：輸入形狀照列優先攤平，例如 c × 34 × 34 + y × 34 + x
    n_real_events: np.ndarray  # (...) int32，0 ~ 長度


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class EventStream:
    """層與層之間的事件流：上一層 fire 的每個 spike 是一筆事件，由 salt 的抽輸出產生。

    長度是上一層輸出 spike 的容量；前 n_real_events 格是真的 spike，空位的時間、來源、增益都是 0。
    順序照觸發事件在輸入裡的順序；同一筆事件觸發好幾顆神經元時，照神經元編號由小到大。
    """
    times: jax.Array          # (..., 容量) int32，觸發這個 spike 的輸入事件的時間
    sources: jax.Array        # (..., 容量) int32，上一層 fire 的神經元編號
    gains: jax.Array          # (..., 容量) float32，增益：浮點版的 fire 強度（forward 是 1），整數版一律 1
    n_real_events: jax.Array  # (...) int32，不超過容量


def make_input_events(times, sources, n_real_events, input_shape: tuple[int, ...]) -> InputEvents:
    """檢查過才交出 InputEvents，陣列轉成 numpy int32。

    times、sources: 整數型別的陣列。一筆是 (長度,)，一批是 (筆數, 長度)；長度至少 1，
        沒有事件的樣本用 n_real_events = 0 表示。
    n_real_events: 整數型別。一筆是純量，一批是 (筆數,)。
    input_shape: 網路的輸入形狀，例如 (2, 34, 34)；來源編號要在 0 ~ 各維相乘 − 1。
    只檢查真事件，空位不檢查。

    陣列不是整數型別時 raise TypeError。形狀對不上、真事件數超出 0 ~ 長度、真事件的時間不在
    0 ~ 2³¹ − 1、真事件的時間遞減、真事件的來源編號超出範圍時 raise ValueError，
    訊息帶第幾筆樣本、第幾格、值（只報第一個錯）。
    """
    times = np.asarray(times)
    sources = np.asarray(sources)
    n_real = np.asarray(n_real_events)
    for name, values in (("times", times), ("sources", sources), ("n_real_events", n_real)):
        if not np.issubdtype(values.dtype, np.integer):
            raise TypeError(f"{name} 要是整數型別的陣列，拿到 {values.dtype}")
    n_sources = _count_sources(input_shape)
    times_2d, sources_2d, n_real_1d = _as_sample_rows(times, sources, n_real)

    length = times_2d.shape[1]
    bad_count = (n_real_1d < 0) | (n_real_1d > length)
    if bad_count.any():
        sample = int(np.argmax(bad_count))
        raise ValueError(f"第 {sample} 筆樣本的真事件數 {n_real_1d[sample]} 超出 0 ~ {length}")
    is_real = np.arange(length) < n_real_1d[:, None]

    # 範圍先用原本的型別比，確定放得進 int32 才轉，免得 int64 的大數轉型時繞回成別的值
    bad_time = _first_true(is_real & ((times_2d < 0) | (times_2d > _MAX_TIME)))
    if bad_time is not None:
        sample, slot = bad_time
        raise ValueError(f"第 {sample} 筆樣本第 {slot} 格的時間 {times_2d[sample, slot]} 超出 0 ~ {_MAX_TIME}")
    real_times = np.where(is_real, times_2d, 0).astype(np.int64)
    # 第 j 格是真事件時第 j − 1 格一定也是（真事件在前面），只看第 j 格
    decreasing = _first_true(is_real[:, 1:] & (np.diff(real_times, axis=1) < 0))
    if decreasing is not None:
        sample, slot = decreasing[0], decreasing[1] + 1
        raise ValueError(f"第 {sample} 筆樣本第 {slot} 格的時間 {real_times[sample, slot]} "
                         f"比前一格 {real_times[sample, slot - 1]} 小")
    bad_source = _first_true(is_real & ((sources_2d < 0) | (sources_2d >= n_sources)))
    if bad_source is not None:
        sample, slot = bad_source
        raise ValueError(f"第 {sample} 筆樣本第 {slot} 格的來源編號 {sources_2d[sample, slot]} "
                         f"超出 0 ~ {n_sources - 1}（輸入形狀 {tuple(input_shape)}）")

    return InputEvents(times=times.astype(np.int32), sources=sources.astype(np.int32),
                       n_real_events=n_real.astype(np.int32))


def _count_sources(input_shape: tuple[int, ...]) -> int:
    """輸入形狀各維相乘，就是來源編號的個數。形狀是空的、或有一維小於 1 時 raise ValueError。"""
    dims = tuple(input_shape)
    if not dims or any(d < 1 for d in dims):
        raise ValueError(f"input_shape 每一維要是 1 以上，拿到 {dims}")
    return math.prod(dims)


def _as_sample_rows(times: np.ndarray, sources: np.ndarray, n_real: np.ndarray
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """一筆、一批都整理成 (筆數, 長度)、(筆數,)，錯誤訊息的「第幾筆」才一致。形狀對不上時 raise ValueError。"""
    if times.ndim not in (1, 2):
        raise ValueError(f"times 一筆是 (長度,)、一批是 (筆數, 長度)，拿到形狀 {times.shape}")
    if sources.shape != times.shape:
        raise ValueError(f"sources 的形狀 {sources.shape} 跟 times 的 {times.shape} 不同")
    if n_real.shape != times.shape[:-1]:
        raise ValueError(f"n_real_events 的形狀要是 {times.shape[:-1]}（每筆一個數），拿到 {n_real.shape}")
    if times.shape[-1] < 1:
        raise ValueError("每筆至少要 1 格；沒有事件的樣本用 n_real_events = 0 表示")
    return times.reshape(-1, times.shape[-1]), sources.reshape(-1, times.shape[-1]), n_real.reshape(-1)


def _first_true(mask: np.ndarray) -> tuple[int, int] | None:
    """(筆數, 格數) 的布林陣列裡第一個 True 的位置，先比筆再比格；沒有就是 None。"""
    hits = np.argwhere(mask)
    if hits.size == 0:
        return None
    return int(hits[0, 0]), int(hits[0, 1])
