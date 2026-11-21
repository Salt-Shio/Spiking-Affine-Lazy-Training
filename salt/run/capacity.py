"""容量處理：記著每層目前的容量，每跑完一批拿這批最大的需求量跟容量比，放不下就放大；epoch 結束時可以縮小。

容量放不下時 forward 的結果會被截掉、卻不報錯，所以由 salt 記著、檢查，開發者看不到容量。
整批跑、訓練包裝都靠它：每一批交給 run_until_fits 跑，放不下就丟掉這批的結果，用放大後的容量、
同一份權重重跑這一批；「放大、重跑」只寫在這一份。容量是 forward 的 jit 固定參數，容量變了就重新編譯；
同一組容量只編譯一次，靠 jit 照固定參數留的編譯結果。

每層一律三項（LayerCapacity），從各項最小的合法值 (1, 1, 0) 開始。forward 只對這層用得到的項目交需求量，
用不到的是 None（例如 fc 的佇列欄數），只比有需求量的項目，用不到的項目一直停在起始值。
容量處理不分浮點版、整數版：整數版不交多掃次數的需求量，那一項一直停在起始值。

縮小（end_epoch）：放大只會往上，訓練初期的高點會一直留著，每批都多算。epoch 結束時拿這個 epoch 的最大需求
算 ⌈最大需求 × 1.5⌉，比目前容量的一半還小才縮到這個值。放大、縮小用同一個倍率，需求沒變時縮小算出的值就是
放大留下的值，不會縮了又放大；要縮小，需求要掉到放大那次的一半以下，每縮一次容量至少減半，重新編譯的次數有上限。
"""
import logging
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from salt.layers.forward import LayerDemand
from salt.network import LayerCapacity, Network, NetworkOutput

logger = logging.getLogger(__name__)

GROWTH_FACTOR = 1.5     # 放不下時放大到 ⌈需求 × 1.5⌉：留餘裕，下一批需求多一點時不用又重新編譯；縮小也縮到同樣的值
SHRINK_THRESHOLD = 0.5  # ⌈最大需求 × 1.5⌉ 比目前容量的這個比例還小才縮：容量至少減半才值得付一次重新編譯

# 各項最小的合法值：起始容量用它，放大一次就到 ⌈需求 × 1.5⌉，起始值只影響第一批重新編譯幾次；也是縮小的下限
_MINIMUM_CAPACITY = LayerCapacity(queue_columns=1, out_spikes=1, extra_steps=0)


@dataclass(frozen=True)
class CapacityStatus:
    """一層容量的唯讀查詢結果。"""
    capacity: LayerCapacity          # 目前的容量
    max_demand: LayerDemand | None   # 放得下的批裡每項最大的需求量（整數），用不到的項目是 None；還沒有放得下的批時是 None
    n_grown: int                     # 放大過幾次，同一批放大好幾項算一次
    n_shrunk: int                    # 縮小過幾次，同一次 end_epoch 縮好幾項算一次


class CapacityHandler:
    """容量處理：一個網路每層目前的容量。

    network: 要跑的網路。
    initial: 層名 → 起始容量，續練時用 checkpoint 帶回來的值；None 時每層都是 (1, 1, 0)，第一批放大到夠。
    network 不是 Network、initial 不是 dict 或值不是 LayerCapacity 時 raise TypeError；
    initial 的層名對不上時 raise ValueError。
    """

    def __init__(self, network: Network, initial: Mapping[str, LayerCapacity] | None = None):
        if not isinstance(network, Network):
            raise TypeError(f"network 要是 Network，拿到 {type(network).__name__}")
        self._network = network
        if initial is None:
            self._capacities = {name: _MINIMUM_CAPACITY for name in network.names}
        else:
            self._capacities = self._checked_initial(initial)
        self._max_demand: dict[str, LayerDemand | None] = {name: None for name in network.names}
        self._epoch_max_demand: dict[str, LayerDemand | None] = {name: None for name in network.names}
        self._n_grown = {name: 0 for name in network.names}
        self._n_shrunk = {name: 0 for name in network.names}

    @property
    def network(self) -> Network:
        return self._network

    @property
    def capacities(self) -> dict[str, LayerCapacity]:
        """層名 → 目前的容量，照層的順序。跑資料傳給 forward；存 checkpoint 時存它，續練時當 initial 帶回來。"""
        return dict(self._capacities)

    def run_until_fits(self, run: Callable[[dict[str, LayerCapacity]], tuple[Any, Mapping[str, LayerDemand]]]
                       ) -> Any:
        """用目前的容量跑一次，放不下就放大、重跑，交回放得下那次的結果。

        run(capacities) → (結果, 需求量)：用這組容量跑一次，通常是編譯過的函式。需求量是 max_demands 算出的
        「層名 → LayerDemand」，可以還在 GPU 上，這裡只把它搬出來；結果原樣交回，不搬。
        放不下那次的結果丟掉，再用放大後的容量呼叫 run，所以 run 每次都要從同樣的輸入算起，
        例如訓練用同一份權重、optimizer 狀態。
        """
        while True:
            result, demands = run(self.capacities)
            if self.update(jax.device_get(demands)):
                return result

    def update(self, demands: Mapping[str, LayerDemand]) -> bool:
        """拿一批的需求量跟目前的容量比。

        demands: 層名 → 這批每項最大的需求量，由 max_demands 從這批 forward 的結果算出、搬出 GPU。
        都放得下（需求 ≤ 容量）時記下最大需求，回 True。有放不下的項目時放大到 ⌈需求 × 1.5⌉、寫進 log，
        回 False：這批的結果被截掉了，要丟掉、用新的容量、同一份權重重跑這一批（run_until_fits 做這件事）。
        放不下那次的需求不記：上游被截掉時，下游拿到的輸入不完整，需求量也不準。
        """
        demands = {name: jax.tree.map(int, demands[name]) for name in self._network.names}
        grown = self._changed(_grown, demands)
        if grown:
            self._apply("放大", grown, demands, "需求", self._n_grown)
            return False
        for name, demand in demands.items():
            self._max_demand[name] = _larger(self._max_demand[name], demand)
            self._epoch_max_demand[name] = _larger(self._epoch_max_demand[name], demand)
        return True

    def end_epoch(self) -> None:
        """epoch 結束時呼叫：拿這個 epoch 的最大需求決定要不要縮小。

        這個 epoch 指上次 end_epoch（或建立）之後，所有放得下的批，訓練、val 都算。每項算 ⌈最大需求 × 1.5⌉
        （不低於最小的合法值），比目前容量的一半還小就縮到這個值，寫進 log；縮了的批都放得下最大需求。
        這個 epoch 沒有放得下的批的層不動。呼叫完重新開始記下一個 epoch 的最大需求。
        """
        epoch_max = {name: demand for name, demand in self._epoch_max_demand.items() if demand is not None}
        shrunk = self._changed(_shrunk, epoch_max)
        if shrunk:
            self._apply("縮小", shrunk, epoch_max, "這個 epoch 最大需求", self._n_shrunk)
        self._epoch_max_demand = {name: None for name in self._network.names}

    def status(self) -> dict[str, CapacityStatus]:
        """層名 → 這層目前的容量、最大需求、放大過幾次、縮小過幾次，照層的順序。"""
        return {name: CapacityStatus(capacity=self._capacities[name], max_demand=self._max_demand[name],
                                     n_grown=self._n_grown[name], n_shrunk=self._n_shrunk[name])
                for name in self._network.names}

    def _changed(self, rule: Callable[[LayerCapacity, LayerDemand], LayerCapacity],
                 demands: Mapping[str, LayerDemand]) -> dict[str, LayerCapacity]:
        """每層照 rule(目前的容量, 需求量) 算新的容量，交回有變的那幾層。"""
        changed = {}
        for name, demand in demands.items():
            capacity = rule(self._capacities[name], demand)
            if capacity != self._capacities[name]:
                changed[name] = capacity
        return changed

    def _apply(self, action: str, changed: Mapping[str, LayerCapacity], demands: Mapping[str, LayerDemand],
               demand_text: str, counts: dict[str, int]) -> None:
        """把 changed 的容量換上去、寫一行 log、改了的層 counts 加 1。"""
        texts = [text for name, capacity in changed.items()
                 for text in _change_texts(name, self._capacities[name], capacity, demands[name], demand_text)]
        logger.info("容量%s：%s", action, "、".join(texts))
        self._capacities.update(changed)
        for name in changed:
            counts[name] += 1

    def _checked_initial(self, initial) -> dict[str, LayerCapacity]:
        """檢查 initial 的層名跟網路對得上、值都是 LayerCapacity，回傳照層的順序排好的 dict。"""
        if not isinstance(initial, Mapping):
            raise TypeError(f"initial 要是「層名 → LayerCapacity」的 dict，拿到 {type(initial).__name__}")
        names = self._network.names
        missing = [name for name in names if name not in initial]
        extra = [key for key in initial if key not in names]
        if missing or extra:
            raise ValueError(f"initial 的層名要剛好是 {list(names)}，少了 {missing}、多了 {extra}")
        for name in names:
            if not isinstance(initial[name], LayerCapacity):
                raise TypeError(f"initial[{name!r}] 要是 LayerCapacity，拿到 {type(initial[name]).__name__}")
        return {name: initial[name] for name in names}


def max_demands(output: NetworkOutput) -> dict[str, LayerDemand]:
    """一批 forward 的結果 → 層名 → 這批每項最大的需求量（int32 純量），用不到的項目照樣是 None。

    一批裡只要有一筆放不下，這批就放不下，所以取最大。在編譯過的函式裡呼叫，只有這幾個數搬出 GPU。
    """
    return {name: jax.tree.map(jnp.max, layer.demand) for name, layer in output.layers.items()}


def _larger(seen: LayerDemand | None, demand: LayerDemand) -> LayerDemand:
    """每項取大的；seen 是 None（還沒記過）時就是 demand。用不到的項目兩邊都是 None，照樣是 None。"""
    return demand if seen is None else jax.tree.map(max, seen, demand)


def _grown(capacity: LayerCapacity, demand: LayerDemand) -> LayerCapacity:
    """每項各自比：放得下、或這層用不到（需求量是 None）就不變，放不下就放大。都不變時交出同樣的容量。"""
    return LayerCapacity(queue_columns=_grow(capacity.queue_columns, demand.queue_columns),
                         out_spikes=_grow(capacity.out_spikes, demand.out_spikes),
                         extra_steps=_grow(capacity.extra_steps, demand.extra_steps))


def _grow(current: int, need: int | None) -> int:
    """need 是 None 或 ≤ current 時不變；超過時放大到 ⌈need × 1.5⌉。"""
    if need is None or need <= current:
        return current
    return math.ceil(need * GROWTH_FACTOR)


def _shrunk(capacity: LayerCapacity, epoch_max: LayerDemand) -> LayerCapacity:
    """每項各自看要不要縮：這層用不到（最大需求是 None）就不變。都不變時交出同樣的容量。"""
    return LayerCapacity(
        queue_columns=_shrink(capacity.queue_columns, epoch_max.queue_columns, _MINIMUM_CAPACITY.queue_columns),
        out_spikes=_shrink(capacity.out_spikes, epoch_max.out_spikes, _MINIMUM_CAPACITY.out_spikes),
        extra_steps=_shrink(capacity.extra_steps, epoch_max.extra_steps, _MINIMUM_CAPACITY.extra_steps))


def _shrink(current: int, epoch_max: int | None, minimum: int) -> int:
    """epoch_max 是 None 時不變；⌈epoch_max × 1.5⌉（不低於 minimum）比 current × 0.5 還小時縮到它，否則不變。"""
    if epoch_max is None:
        return current
    target = max(math.ceil(epoch_max * GROWTH_FACTOR), minimum)
    return target if target < current * SHRINK_THRESHOLD else current


def _change_texts(name: str, old: LayerCapacity, new: LayerCapacity, demand: LayerDemand,
                  demand_text: str) -> list[str]:
    """log 用：這層改了哪幾項，例如「conv1 佇列欄數 185 → 287（需求 191）」。"""
    items = (("佇列欄數", old.queue_columns, new.queue_columns, demand.queue_columns),
             ("輸出 spike 數", old.out_spikes, new.out_spikes, demand.out_spikes),
             ("多掃次數", old.extra_steps, new.extra_steps, demand.extra_steps))
    return [f"{name} {text} {before} → {after}（{demand_text} {need}）"
            for text, before, after, need in items if after != before]
