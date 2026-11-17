"""量化規格、量化參數：整數版掃描吃的一層參數，跟開發者寫的、產生它的規格。

量化規格（QuantSpec）是開發者每層寫一份的「怎麼量化」，建立時檢查每個欄位。
量化參數（QuantParams）是量化轉換照規格算出的權重碼、縮放倍率、衰減表、門檻，帶著整份規格跟最後用的
暫存器寬度，層把它拆開交給 int_scan。量化參數只經 make_quant_params 建立：int_scan 在 jit 裡沒辦法檢查
陣列的值，值不對時照樣算完、結果是錯的，所以建立時在 jit 外面檢查。
量化參數登記給 JAX：陣列每次傳進去可以不同，規格跟寬度是 jit 的固定參數。
"""
from dataclasses import dataclass, field
from typing import Literal, get_args

import jax
import numpy as np

from salt.scan.int_scan import MAX_DECAY_FRAC_BITS, MAX_REGISTER_BITS, OverflowMode, RoundMode

Granularity = Literal["per_channel", "per_tensor"]

# 權重碼 × 2^f_V 的絕對值小於 2^(weight_bits − 1 + f_V)，要不超過 2^30，
# 加上 30 位元暫存器的值（絕對值不超過 2^29）才放得進 int32
_MAX_WEIGHT_BITS_PLUS_F_V = 31


@dataclass(frozen=True)
class MeasuredRegister:
    """暫存器寬度用量的：量化轉換量出裝得下的位數，再加 extra_bits。"""
    extra_bits: int

    def __post_init__(self):
        _check_int("extra_bits", self.extra_bits, 0)


@dataclass(frozen=True)
class FixedRegister:
    """暫存器寬度直接指定，例如硬體固定 16 位元，或故意設窄搭配飽和。"""
    bits: int

    def __post_init__(self):
        _check_int("bits", self.bits, 2, MAX_REGISTER_BITS)


# 種類名 → 暫存器寬度的寫法。config 讀取照 `register: {type: measured, ...}` 的 type 查這張表
REGISTER_TYPES = {"measured": MeasuredRegister, "fixed": FixedRegister}


@dataclass(frozen=True)
class QuantSpec:
    """一層的量化規格。建立時檢查每個欄位，型別不對 raise TypeError，範圍不對 raise ValueError。"""
    weight_bits: int            # 權重位元數，權重碼範圍 −(2^(weight_bits − 1) − 1) ~ 2^(weight_bits − 1) − 1
    granularity: Granularity    # per_channel：每個輸出 channel 一個縮放倍率；per_tensor：整層一個
    clip_percentile: float      # 權重絕對值取第幾百分位當上限，超過的夾到上限；100 是不截斷
    f_a: int                    # 衰減碼的小數位元數
    f_V: int                    # 暫存器的小數位元數
    round_mode: RoundMode       # 衰減乘完後 round（四捨五入）或 truncate（直接捨去）
    overflow_mode: OverflowMode  # 超出暫存器範圍時 wrap（繞回）或 saturate（飽和）
    register: MeasuredRegister | FixedRegister  # 暫存器寬度：量出來再加幾位，或直接指定

    def __post_init__(self):
        _check_int("weight_bits", self.weight_bits, 2)
        _check_choice("granularity", self.granularity, Granularity)
        clip = self.clip_percentile
        if isinstance(clip, bool) or not isinstance(clip, (int, float)):
            raise TypeError(f"clip_percentile 要是數字，拿到 {clip!r}")
        if not 0 < clip <= 100:
            raise ValueError(f"clip_percentile 要在 0（不含）~ 100，拿到 {clip}")
        _check_int("f_a", self.f_a, 1, MAX_DECAY_FRAC_BITS)
        _check_int("f_V", self.f_V, 0)
        if self.weight_bits + self.f_V > _MAX_WEIGHT_BITS_PLUS_F_V:
            raise ValueError(f"weight_bits + f_V 要 ≤ {_MAX_WEIGHT_BITS_PLUS_F_V}（權重碼 × 2^f_V 加上暫存器的值"
                             f"要放得進 int32），拿到 {self.weight_bits} + {self.f_V}")
        _check_choice("round_mode", self.round_mode, RoundMode)
        _check_choice("overflow_mode", self.overflow_mode, OverflowMode)
        if not isinstance(self.register, (MeasuredRegister, FixedRegister)):
            raise TypeError(f"register 要是 MeasuredRegister 或 FixedRegister，拿到 {self.register!r}")


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class QuantParams:
    """一層的量化參數。用 make_quant_params 建立；直接建就跳過檢查。

    per_tensor 時 scales、v_th 也是每個 channel 一份，每格的值相同。
    """
    spec: QuantSpec = field(metadata=dict(static=True))     # 整份規格
    register_bits: int = field(metadata=dict(static=True))  # 最後用的暫存器寬度（含正負號）
    weight_codes: np.ndarray  # (channel 數, 權重位置數) int32 權重碼
    scales: np.ndarray        # (channel 數,) float32 縮放倍率 s：權重 ≈ 權重碼 × s；整數版交給解碼前換回物理尺度用
    decay_table: np.ndarray   # (表深度,) int32，第 i 格是 Δt = i + 1 的衰減碼
    v_th: np.ndarray | None   # (channel 數,) int32 整數門檻；不 fire 的層是 None


def make_quant_params(spec: QuantSpec, *, register_bits: int, weight_codes, scales, decay_table,
                      v_th) -> QuantParams:
    """檢查過才交出 QuantParams；權重碼、衰減表、門檻轉成 numpy int32，縮放倍率轉成 numpy float32。

    spec: 這層的量化規格。
    register_bits: 最後用的暫存器寬度，2 ~ 30。規格寫 FixedRegister 時要等於它的 bits；
        寫 MeasuredRegister 時不限，量寬度時先開 30 位元、量完換成量到的寬度，都經這個函式。
    weight_codes: (channel 數, 權重位置數) 整數型別，絕對值不超過 2^(weight_bits − 1) − 1。
    scales: (channel 數,) 浮點型別，轉成 float32 後每格 > 0 且是有限值。
    decay_table: (表深度,) 整數型別，第 i 格是 Δt = i + 1 的碼，每格在 0 ~ 2^f_a − 1；表深度可以是 0。
    v_th: (channel 數,) 整數型別，每格在 1 ~ 2^(register_bits − 1) − 1；不 fire 的層是 None。
    per_tensor 時 scales、v_th 每個 channel 都要相同。

    spec 不是 QuantSpec、register_bits 不是 int、陣列型別不對時 raise TypeError；
    形狀、值不對時 raise ValueError，訊息帶第幾個 channel、第幾格、值（只報第一個錯）。
    """
    if not isinstance(spec, QuantSpec):
        raise TypeError(f"spec 要是 QuantSpec，拿到 {type(spec).__name__}")
    _check_int("register_bits", register_bits, 2, MAX_REGISTER_BITS)
    if isinstance(spec.register, FixedRegister) and register_bits != spec.register.bits:
        raise ValueError(f"規格的暫存器寬度直接指定 {spec.register.bits} 位元，register_bits 卻是 {register_bits}")

    codes = _as_int_array("weight_codes", weight_codes, ndim=2)
    n_channels, n_positions = codes.shape
    if n_channels < 1 or n_positions < 1:
        raise ValueError(f"weight_codes 的 channel 數、權重位置數都要 ≥ 1，拿到形狀 {codes.shape}")
    max_code = 2 ** (spec.weight_bits - 1) - 1
    _check_range("weight_codes", codes, -max_code, max_code, ("個 channel", "格"), f"weight_bits {spec.weight_bits}")

    scales = np.asarray(scales)
    if not np.issubdtype(scales.dtype, np.floating):
        raise TypeError(f"scales 要是浮點型別，拿到 {scales.dtype}")
    _check_per_channel_shape("scales", scales, n_channels)
    scales = scales.astype(np.float32)
    bad_scale = _first_true(~(np.isfinite(scales) & (scales > 0)))
    if bad_scale is not None:
        raise ValueError(f"scales 第 {bad_scale[0]} 個 channel 是 {scales[bad_scale]!s}，要 > 0 且是有限值（轉成 float32 後）")

    table = _as_int_array("decay_table", decay_table, ndim=1)
    _check_range("decay_table", table, 0, 2 ** spec.f_a - 1, ("格",), f"f_a {spec.f_a}")

    if v_th is not None:
        v_th = _as_int_array("v_th", v_th, ndim=1)
        _check_per_channel_shape("v_th", v_th, n_channels)
        _check_range("v_th", v_th, 1, 2 ** (register_bits - 1) - 1, ("個 channel",), f"register_bits {register_bits}")

    if spec.granularity == "per_tensor":
        _check_same_across_channels("scales", scales)
        if v_th is not None:
            _check_same_across_channels("v_th", v_th)

    return QuantParams(spec=spec, register_bits=register_bits, weight_codes=codes.astype(np.int32), scales=scales,
                       decay_table=table.astype(np.int32), v_th=None if v_th is None else v_th.astype(np.int32))


def _check_int(name: str, value, low: int, high: int | None = None) -> None:
    """value 要是 int（不收 bool）、在 low ~ high；high 是 None 時只看下限。型別不對 TypeError，範圍不對 ValueError。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} 要是 int，拿到 {value!r}")
    if high is None and value < low:
        raise ValueError(f"{name} 要 ≥ {low}，拿到 {value}")
    if high is not None and not low <= value <= high:
        raise ValueError(f"{name} 要在 {low} ~ {high}，拿到 {value}")


def _check_choice(name: str, value, choices) -> None:
    """value 要是 Literal 型別 choices 列的其中一個字串，不是就 raise ValueError。"""
    allowed = get_args(choices)
    if value not in allowed:
        raise ValueError(f"{name} 要是 {' 或 '.join(repr(c) for c in allowed)}，拿到 {value!r}")


def _as_int_array(name: str, values, ndim: int) -> np.ndarray:
    """轉成 numpy 陣列，保留原本的整數型別（範圍檢查完才轉 int32，免得大數轉型時繞回成範圍內的值）。

    不是整數型別時 raise TypeError，維度不對時 raise ValueError。
    """
    values = np.asarray(values)
    if not np.issubdtype(values.dtype, np.integer):
        raise TypeError(f"{name} 要是整數型別，拿到 {values.dtype}")
    if values.ndim != ndim:
        raise ValueError(f"{name} 要是 {ndim} 維，拿到形狀 {values.shape}")
    return values


def _check_per_channel_shape(name: str, values: np.ndarray, n_channels: int) -> None:
    """values 要是 (channel 數,)，不是就 raise ValueError。"""
    if values.shape != (n_channels,):
        raise ValueError(f"{name} 要是每個 channel 一個數 ({n_channels},)，拿到形狀 {values.shape}")


def _check_range(name: str, values: np.ndarray, low: int, high: int, axis_names: tuple[str, ...],
                 reason: str) -> None:
    """values 每格要在 low ~ high，用原本的整數型別比。超出時 raise ValueError，訊息帶第一個超出的位置跟值。

    axis_names: 每一維怎麼稱呼，例如 ("個 channel", "格") 寫成「第 1 個 channel 第 3 格」。
    reason: 範圍從哪來，例如 "weight_bits 7"。
    """
    bad = _first_true((values < low) | (values > high))
    if bad is not None:
        where = " ".join(f"第 {index} {axis}" for index, axis in zip(bad, axis_names))
        raise ValueError(f"{name} 的值 {values[bad]} 在{where}，超出 {low} ~ {high}（{reason}）")


def _check_same_across_channels(name: str, values: np.ndarray) -> None:
    """per_tensor 時每個 channel 的值要相同，不同就 raise ValueError，訊息帶第一個不同的 channel。"""
    different = _first_true(values != values[0])
    if different is not None:
        channel = different[0]
        raise ValueError(f"per_tensor 時每個 channel 的 {name} 要相同：第 0 個 channel 是 {values[0]!s}，"
                         f"第 {channel} 個是 {values[channel]!s}")


def _first_true(mask: np.ndarray) -> tuple[int, ...] | None:
    """布林陣列裡第一個 True 的位置（照列優先的順序）；沒有就是 None。"""
    hits = np.argwhere(mask)
    if hits.size == 0:
        return None
    return tuple(int(i) for i in hits[0])
