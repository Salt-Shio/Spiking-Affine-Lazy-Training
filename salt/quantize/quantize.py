"""量化轉換：浮點網路的權重換成整數版吃的量化參數，結果跟 FPGA 算的一模一樣。

轉換 → 量暫存器寬度（有層寫 measured 才做）→ 建量化參數，三步只在這裡串一份：quant 入口、notebook 掃參數都呼叫
quantize，量寬度的步驟（measured 先開 30 位元、fixed 當條件、加 extra_bits）不會各寫一份、漏掉一步。
"""
from collections.abc import Mapping
from typing import Any

from salt.events import InputEvents
from salt.network import Network, about_layer
from salt.quant_params import FixedRegister, QuantParams, QuantSpec
from salt.quantize.convert import convert_layer
from salt.quantize.measure import measure_registers
from salt.run.capacity import CapacityHandler


def quantize(network: Network, weights: Mapping[str, Any], specs: Mapping[str, QuantSpec],
             events: InputEvents | None = None, *, handler: CapacityHandler | None = None,
             batch_size: int | None = None) -> dict[str, QuantParams]:
    """浮點權重照每層的量化規格換成量化參數，交回層名 → 量化參數，照層的順序。

    network: 浮點權重的網路。
    weights: 層名 → 浮點權重 (channel 數, 權重位置數)。
    specs: 層名 → 這層的量化規格。
    events、handler、batch_size: 量寬度用的樣本、這個網路的容量處理、每批幾筆。有層的暫存器寬度寫 measured 才讀，
        全部 fixed 時不讀。容量放大後留在 handler 上，掃很多組規格時共用一個，每組不用從最小的容量重新放大。
    量到的每層寬度表寫進 log（logger salt.quantize.measure）。
    network 不是 Network、規格不是 QuantSpec、handler 不是 CapacityHandler 時 raise TypeError；層名對不上、
    有層寫 measured 卻少了 events、handler、batch_size、handler 是別的網路的容量處理時 raise ValueError。
    轉換、量寬度、建量化參數的錯誤附上層名。
    """
    if not isinstance(network, Network):
        raise TypeError(f"network 要是 Network，拿到 {type(network).__name__}")
    network.check_layer_keys("weights", weights)
    network.check_layer_keys("specs", specs)
    for name in network.names:
        if not isinstance(specs[name], QuantSpec):
            raise TypeError(f"specs[{name!r}] 要是 QuantSpec，拿到 {type(specs[name]).__name__}")

    converted = {}
    for name, layer in zip(network.names, network.layers):
        with about_layer(name):
            converted[name] = convert_layer(layer, weights[name], specs[name])

    measured = [name for name in network.names if not isinstance(specs[name].register, FixedRegister)]
    if measured:
        _check_measure_inputs(network, measured, events, handler, batch_size)
        measurements = measure_registers(network, converted, specs, events, handler=handler, batch_size=batch_size)
        register_bits = {name: measurement.register_bits for name, measurement in measurements.items()}
    else:
        register_bits = {name: specs[name].register.bits for name in network.names}

    params = {}
    for name in network.names:
        with about_layer(name):
            params[name] = converted[name].build_params(specs[name], register_bits[name])
    return params


def _check_measure_inputs(network: Network, measured: list[str], events, handler, batch_size) -> None:
    """有層寫 measured 時，量寬度要的三樣都要給，handler 要是這個網路的容量處理。

    少了哪樣時 raise ValueError；handler 不是 CapacityHandler 時 raise TypeError；handler 帶的是別的網路時
    raise ValueError：整批跑跑的是 handler 帶的網路，量到的就不是這個網路的寬度。
    events、batch_size 的型別、範圍由整批跑檢查。
    """
    missing = [what for what, value in (("events", events), ("handler", handler), ("batch_size", batch_size))
               if value is None]
    if missing:
        raise ValueError(f"暫存器寬度寫 measured 的層（{'、'.join(measured)}）要用樣本量，"
                         f"要給 events、handler、batch_size；少了 {'、'.join(missing)}")
    if not isinstance(handler, CapacityHandler):
        raise TypeError(f"handler 要是 CapacityHandler，拿到 {type(handler).__name__}")
    if handler.network != network:
        raise ValueError("handler 是別的網路的容量處理：整批跑跑的是 handler 帶的網路，量到的不是這個網路的寬度")
