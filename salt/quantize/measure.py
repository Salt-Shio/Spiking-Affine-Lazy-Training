"""量暫存器寬度：用量的樣本跑一次整數版，記每層寫回之前的最大、最小值，換成裝得下的位數。

- 寬度寫 measured 的層暫存器先開 30 位元（上限），保證不溢位；寫 fixed 的層照它的寬度、溢位處理跑，它是條件：
  每層量到的值取決於上游所有的層，包括 fixed 的層。fixed 的層溢位不報錯，溢位的筆數印在寬度表上。
- 沒溢位的樣本，暫存器加寬後結果逐位元不變，所以量一次就是最少位數：用量到的位數重跑這批樣本，結果跟 30 位元時
  一樣、不溢位，少一位就裝不下。measured 的層之間不互相影響寬度，跑一次就拿到全部。
- 量完把每層寬度表寫進 log，只給人看；程式要的寬度在量化參數裡。用哪個 split、幾筆樣本由呼叫的人印。
"""
import logging
from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from salt.events import InputEvents
from salt.network import Network, NetworkOutput, about_layer
from salt.quant_params import FixedRegister, QuantSpec
from salt.quantize.convert import ConvertedLayer
from salt.run.batches import int_run_batches
from salt.run.capacity import CapacityHandler
from salt.scan.int_scan import MAX_REGISTER_BITS
from salt.text_table import format_table

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RegisterMeasurement:
    """一層量到的結果。"""
    v_min: int             # 寫回之前的值（含起始的 0）在量的樣本裡最小的
    v_max: int             # 同上，最大的
    bits_needed: int       # 裝得下 v_min ~ v_max 要幾位
    register_bits: int     # 最後用的寬度：measured 是 bits_needed + extra_bits，fixed 是指定的寬度
    overflow_samples: int  # 有溢位的筆數；measured 的層開 30 位元，超過時報錯，所以只有 fixed 的層可能不是 0


def bits_needed(v_min: int, v_max: int) -> int:
    """裝得下 v_min ~ v_max 的有號暫存器最少要幾位：最小的 n，−2^(n−1) ≤ v_min 而且 v_max ≤ 2^(n−1) − 1。

    n 至少是 2（暫存器寬度的下限）。例：最大 1100、最小 −300 → 12 位（−2048 ~ 2047）。
    """
    return max(2, max(v_max, 0).bit_length() + 1, max(-v_min - 1, 0).bit_length() + 1)


def measure_registers(network: Network, converted: Mapping[str, ConvertedLayer], specs: Mapping[str, QuantSpec],
                      events: InputEvents, *, handler: CapacityHandler, batch_size: int
                      ) -> dict[str, RegisterMeasurement]:
    """量每層的暫存器寬度，交回層名 → 量到的結果，照層的順序。

    network: 要量的網路；handler 要是這個網路的容量處理（整批跑跑的是 handler 帶的網路）。
    converted: 層名 → 這層轉換的結果。specs: 層名 → 這層的量化規格。
    events、handler、batch_size: 交給整數版整批跑；batch_size 只影響速度、記憶體，不影響結果。
    寬度表印進 log 之後才檢查，錯誤附上層名：measured 的層最後的寬度超過 30 位元、量到的寬度裝不下某個 channel 的
    門檻（那個 channel 在量的樣本裡沒有 fire）時 raise ValueError。fixed 的層寫太窄、裝不下門檻時，
    建量的時候用的量化參數就報錯。
    """
    trial_params = {}
    for name in network.names:
        with about_layer(name):
            trial_params[name] = converted[name].build_params(specs[name], _trial_bits(specs[name]))
    parts = int_run_batches(handler, trial_params, events, batch_size=batch_size, compute=_register_ranges)

    measurements = {}
    for name in network.names:
        spec = specs[name]
        v_min = int(min(part[name]["v_min"] for part in parts))
        v_max = int(max(part[name]["v_max"] for part in parts))
        needed = bits_needed(v_min, v_max)
        register_bits = spec.register.bits if isinstance(spec.register, FixedRegister) \
            else needed + spec.register.extra_bits
        measurements[name] = RegisterMeasurement(
            v_min=v_min, v_max=v_max, bits_needed=needed, register_bits=register_bits,
            overflow_samples=int(sum(part[name]["overflow_samples"] for part in parts)))
    logger.info("每層暫存器寬度：\n%s", _width_table(measurements, specs))

    n_samples = events.times.shape[0]
    for name in network.names:
        if not isinstance(specs[name].register, FixedRegister):
            with about_layer(name):
                _check_measured(measurements[name], specs[name], converted[name].v_th, n_samples)
    return measurements


def _trial_bits(spec: QuantSpec) -> int:
    """量的時候用的寬度：fixed 的層照它指定的寬度（它是條件），measured 的層開 30 位元。"""
    return spec.register.bits if isinstance(spec.register, FixedRegister) else MAX_REGISTER_BITS


def _register_ranges(events: InputEvents, output: NetworkOutput) -> dict[str, dict[str, jax.Array]]:
    """整批跑每批的計算：每層這批寫回之前的最小、最大值，跟這批有溢位的筆數。

    寫在模組層級：整批跑照函式物件留編譯結果，每次傳同一個才不會每次重新編譯。
    """
    return {name: {"v_min": jnp.min(layer.result.v_before_write_min),
                   "v_max": jnp.max(layer.result.v_before_write_max),
                   "overflow_samples": jnp.sum(jnp.any(layer.result.overflowed, axis=(1, 2)))}
            for name, layer in output.layers.items()}


def _width_table(measurements: Mapping[str, RegisterMeasurement], specs: Mapping[str, QuantSpec]) -> str:
    """給 log 的每層寬度表，例：

          層     寫法               最小  最大  裝得下要幾位  最後寬度  溢位筆數
          conv1  measured，extra 0  -300  1100  12            12        0
          out    fixed 9，saturate  -412  380   10            9         37
    """
    rows = [("層", "寫法", "最小", "最大", "裝得下要幾位", "最後寬度", "溢位筆數")]
    for name, measurement in measurements.items():
        spec = specs[name]
        register = (f"fixed {spec.register.bits}，{spec.overflow_mode}" if isinstance(spec.register, FixedRegister)
                    else f"measured，extra {spec.register.extra_bits}")
        rows.append((name, register, str(measurement.v_min), str(measurement.v_max), str(measurement.bits_needed),
                     str(measurement.register_bits), str(measurement.overflow_samples)))
    return "\n".join("  " + line for line in format_table(rows))


def _check_measured(measurement: RegisterMeasurement, spec: QuantSpec, v_th, n_samples: int) -> None:
    """measured 的層最後的寬度不超過 30 位元、裝得下每個 channel 的門檻，不合時 raise ValueError。"""
    if measurement.register_bits > MAX_REGISTER_BITS:
        raise ValueError(f"暫存器寬度量到要 {measurement.bits_needed} 位（寫回之前的值 {measurement.v_min} ~ "
                         f"{measurement.v_max}），加 extra_bits {spec.register.extra_bits} 是 "
                         f"{measurement.register_bits} 位，超過上限 {MAX_REGISTER_BITS}")
    if v_th is None:
        return
    register_max = 2 ** (measurement.register_bits - 1) - 1
    over = [channel for channel, value in enumerate(v_th) if value > register_max]
    if over:
        channel = over[0]
        raise ValueError(f"量到的寬度 {measurement.register_bits} 位（上限 {register_max}）裝不下第 {channel} 個 "
                         f"channel 的門檻 {v_th[channel]}：這個 channel 在量的 {n_samples} 筆樣本裡沒有 fire"
                         f"（寫回之前的值都沒到門檻）")
