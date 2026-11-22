"""轉換：照量化規格把一層的浮點權重、層設定換成權重碼、縮放倍率、衰減表、門檻，不用跑資料。

這時還沒有暫存器寬度：寬度寫 measured 的層要等量寬度跑完才知道，拿到寬度才經 make_quant_params 建成量化參數。
浮點數換成整數碼一律四捨五入、卡在正中間時往離 0 的方向（2.5 → 3、−2.5 → −3），不用 numpy 預設的逢五取偶。
縮放倍率先轉成 float32（量化參數存的、整數版換回物理尺度用的就是這個值），權重碼、門檻都用轉過的值算。
"""
import math
from dataclasses import dataclass

import numpy as np

from salt.layers.layer import Layer
from salt.quant_params import QuantParams, QuantSpec, make_quant_params


@dataclass(frozen=True, eq=False)
class ConvertedLayer:
    """一層轉換的結果，還沒有暫存器寬度。欄位同量化參數的同名欄位。"""
    weight_codes: np.ndarray  # (channel 數, 權重位置數) int64 權重碼
    scales: np.ndarray        # (channel 數,) float32 縮放倍率 s；per_tensor 時每格相同
    decay_table: np.ndarray   # (表深度,) int64，第 i 格是 Δt = i + 1 的衰減碼
    v_th: np.ndarray | None   # (channel 數,) int64 整數門檻；不 fire 的層是 None

    def build_params(self, spec: QuantSpec, register_bits: int) -> QuantParams:
        """加上暫存器寬度，經 make_quant_params 建成量化參數；值不合時由它報錯。"""
        return make_quant_params(spec, register_bits=register_bits, weight_codes=self.weight_codes,
                                 scales=self.scales, decay_table=self.decay_table, v_th=self.v_th)


def convert_layer(layer: Layer, weights, spec: QuantSpec) -> ConvertedLayer:
    """一層的轉換。

    layer: 網路裡接好輸入形狀的層，讀權重表形狀跟設定的 tau、fires、v_th。
    weights: 這層的浮點權重，形狀 layer.weight_shape；轉成 float32 再算，同浮點版 forward。
    spec: 這層的量化規格，用 weight_bits、granularity、clip_percentile、f_a、f_V。
    權重形狀不對、權重有 NaN 或無限大、tau 大到每 ms 的衰減在 float64 裡是 1 時 raise ValueError。
    """
    weights = np.asarray(weights, dtype=np.float32)
    if weights.shape != tuple(layer.weight_shape):
        raise ValueError(f"weights 的形狀要是 (channel 數, 權重位置數) {tuple(layer.weight_shape)}，"
                         f"拿到 {weights.shape}")
    not_finite = np.argwhere(~np.isfinite(weights))
    if not_finite.size:
        channel, position = (int(i) for i in not_finite[0])
        raise ValueError(f"weights[{channel}, {position}] 是 {weights[channel, position]}，要是有限值")
    weight_codes, scales = _weight_codes(weights, spec)
    config = layer.config
    return ConvertedLayer(weight_codes=weight_codes, scales=scales, decay_table=_decay_table(config.tau, spec.f_a),
                          v_th=_threshold_codes(config.v_th, scales, spec.f_V) if config.fires else None)


def _weight_codes(weights: np.ndarray, spec: QuantSpec) -> tuple[np.ndarray, np.ndarray]:
    """權重碼跟每個 channel 的縮放倍率。

    上限 T：權重絕對值的第 clip_percentile 百分位（numpy 的線性內插，100 是最大值）；per_channel 每個 channel
    （權重表的一列）一個，per_tensor 整層一個。s = T ÷ (2^(weight_bits − 1) − 1)；權重夾在 ±T 之間，除以 s 再四捨五入。
    T 是 0 時縮放倍率會是 0、除不下去，當成 T = 1，算縮放倍率、夾權重都用 1：整個 channel 都是 0 時碼全是 0；
    截斷百分位小於 100、很多權重剛好是 0 時，不是 0 的權重照縮放倍率 1/(2^(weight_bits − 1) − 1) 換成碼，
    不會被夾成 0 消失（1 跟權重實際的大小無關，大於 1 的夾成 1）。
    """
    max_code = 2 ** (spec.weight_bits - 1) - 1
    weights = weights.astype(np.float64)
    if spec.granularity == "per_channel":
        limits = np.percentile(np.abs(weights), spec.clip_percentile, axis=1)
    else:
        limits = np.full(weights.shape[0], np.percentile(np.abs(weights), spec.clip_percentile))
    limits = np.where(limits > 0, limits, 1.0)
    scales = (limits / max_code).astype(np.float32)
    clipped = np.clip(weights, -limits[:, None], limits[:, None])
    codes = _round_half_away_from_zero(clipped / scales.astype(np.float64)[:, None])
    return codes.astype(np.int64), scales


def _decay_table(tau: float, f_a: int) -> np.ndarray:
    """衰減表：第 i 格是 Δt = i + 1 的碼，(1 − 1/tau)^Δt × 2^f_a 四捨五入，夾在 2^f_a − 1 以下（碼只有小數位元，存不下 1）。

    表深度是碼不是 0 的最大 Δt，也就是 (1 − 1/tau)^Δt ≥ 2^−(f_a + 1)：更大的 Δt 碼是 0，整數版查不到表時就用 0。
    tau = 1 時每 ms 衰減成 0，表深度 0。
    """
    decay = 1.0 - 1.0 / tau
    if decay == 0.0:
        return np.zeros(0, dtype=np.int64)
    if decay >= 1.0:
        raise ValueError(f"tau {tau} 太大：每 ms 衰減成 1 − 1/tau 倍，在 float64 裡就是 1，衰減表會無限長")
    # 用對數估表深度，多算一格再照實際的碼截：浮點誤差可能讓估計值在邊界上差一格
    estimate = math.floor(math.log(2.0 ** -(f_a + 1)) / math.log(decay))
    delta_t = np.arange(1, estimate + 2, dtype=np.float64)
    codes = np.minimum(_round_half_away_from_zero(decay ** delta_t * 2.0 ** f_a), 2 ** f_a - 1)
    return codes[codes >= 1].astype(np.int64)


def _threshold_codes(v_th: float, scales: np.ndarray, f_V: int) -> np.ndarray:
    """每個 channel 的整數門檻：v_th ÷ s × 2^f_V 四捨五入。"""
    return _round_half_away_from_zero(v_th / scales.astype(np.float64) * 2.0 ** f_V).astype(np.int64)


def _round_half_away_from_zero(values: np.ndarray) -> np.ndarray:
    """四捨五入，卡在正中間時往離 0 的方向：2.5 → 3、−2.5 → −3。"""
    return np.sign(values) * np.floor(np.abs(values) + 0.5)
