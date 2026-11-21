"""訓練包裝：每一批跑開發者寫的 train step，放不下就放大容量、用同一份權重重跑這一批。

train step 裡的 forward 包在 loss 裡求梯度，salt 不自己呼叫 forward：訓練包裝交給 train step 一個綁好容量、
chunk_size 的 forward，開發者手上沒有容量；train step 把 forward 交出的輸出原樣 return 回來，訓練包裝在同一個
編譯過的函式裡取需求量，其餘丟掉。JAX 裡的值要離開 value_and_grad 只能靠 return，所以要經 train step 交回來。
訓練每批跑完要先更新權重才跑下一批，而且要求梯度，不用整批跑。
"""
from collections.abc import Callable, Mapping
from functools import partial
from typing import Any

import jax

from salt.events import InputEvents
from salt.network import LayerCapacity, Network, NetworkOutput, hashable_chunk_sizes
from salt.run.capacity import CapacityHandler, max_demands


def run_train_step(handler: CapacityHandler, train_step: Callable, weights: Any, opt_state: Any, batch: Any, *,
                   chunk_sizes: Mapping[str, int]) -> tuple[Any, Any, Any]:
    """浮點版跑一批訓練，交回 (新權重, 新 optimizer 狀態, metrics)。

    handler: 容量處理，帶著要跑的網路；放大的容量留在它身上，下一批接著用。
    train_step: 開發者寫的、沒編譯過的 train step：
        train_step(weights, opt_state, batch, forward) → (新權重, 新 optimizer 狀態, metrics, forward 交出的輸出)。
        forward(weights, events) → NetworkOutput 是綁好容量、chunk_size 的網路浮點版 forward，train step 在 loss
        裡呼叫它求梯度，把它交出的輸出原樣當第 4 樣 return。train step 跟 forward、取需求量一起編譯：同一個函式
        物件、同一組容量只編譯一次；每次傳新的函式物件（例如 lambda）每次都重新編譯。
    weights、opt_state、batch: 原樣交給 train_step。batch 是開發者自己組的一批資料，訓練包裝不看內容。
    chunk_sizes: 層名 → 一步最多拿幾欄。
    放得下時交回 train step 交出的前三樣，metrics 原樣交回、不搬出 GPU，怎麼合成每個 epoch 一個值由 epoch 迴圈決定。
    放不下時丟掉這次的結果、放大容量，用同一份 weights、opt_state 重跑這一批：丟掉的那次沒有更新權重，
    optimizer 的步數也沒前進，結果跟一開始容量就夠大時相同。

    型別不對、train step 交出的不是 4 樣、第 4 樣不是 forward 的輸出時 raise TypeError；
    權重、chunk_sizes 跟網路對不上時由網路報錯。
    """
    if not isinstance(handler, CapacityHandler):
        raise TypeError(f"handler 要是 CapacityHandler，拿到 {type(handler).__name__}")
    if not callable(train_step):
        raise TypeError(f"train_step 要是函式，拿到 {type(train_step).__name__}")
    return handler.run_until_fits(partial(_train_batch, weights, opt_state, batch, network=handler.network,
                                          train_step=train_step, chunk_sizes=hashable_chunk_sizes(chunk_sizes)))


@partial(jax.jit, static_argnames=("network", "train_step", "chunk_sizes"))
def _train_batch(weights, opt_state, batch, capacities: dict[str, LayerCapacity], *, network: Network,
                 train_step: Callable, chunk_sizes: tuple | None):
    """跑一次 train step，交出 ((新權重, 新 optimizer 狀態, metrics), 這批最大的需求量)，一起編譯。
    容量的欄位是 static，dict 直接傳進來；chunk_sizes 是 (層名, 值) 的 tuple。"""
    def forward(weights, events: InputEvents) -> NetworkOutput:
        return network.float_forward(weights, events, capacities=capacities,
                                     chunk_sizes=None if chunk_sizes is None else dict(chunk_sizes))

    step_result = train_step(weights, opt_state, batch, forward)
    _check_step_result(step_result)
    new_weights, new_opt_state, metrics, output = step_result
    return (new_weights, new_opt_state, metrics), max_demands(output)


def _check_step_result(step_result) -> None:
    """train step 要交出 (新權重, 新 optimizer 狀態, metrics, forward 交出的輸出)，不是時 raise TypeError。"""
    if not isinstance(step_result, tuple) or len(step_result) != 4:
        count = f"{len(step_result)} 樣的 tuple" if isinstance(step_result, tuple) else type(step_result).__name__
        raise TypeError(f"train_step 要交出 (新權重, 新 optimizer 狀態, metrics, forward 交出的輸出) 4 樣，"
                        f"拿到 {count}；第 4 樣是訓練包裝拿來取需求量的")
    if not isinstance(step_result[3], NetworkOutput):
        raise TypeError(f"train_step 交出的第 4 樣要是 forward 交出的輸出（NetworkOutput），"
                        f"拿到 {type(step_result[3]).__name__}")
