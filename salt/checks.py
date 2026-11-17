"""建立設定、規格時的欄位檢查：量化規格、層設定都用。

型別不對 raise TypeError，範圍不對 raise ValueError；訊息帶欄位名跟拿到的值。
"""
import math


def check_int(name: str, value, low: int, high: int | None = None) -> None:
    """value 要是 int（不收 bool）、在 low ~ high；high 是 None 時只看下限。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} 要是 int，拿到 {value!r}")
    if high is None and value < low:
        raise ValueError(f"{name} 要 ≥ {low}，拿到 {value}")
    if high is not None and not low <= value <= high:
        raise ValueError(f"{name} 要在 {low} ~ {high}，拿到 {value}")


def check_number(name: str, value, low: float, *, low_inclusive: bool, high: float | None = None) -> None:
    """value 要是 int 或 float（不收 bool）、是有限值、大於（low_inclusive 時大於等於）low；
    high 不是 None 時還要 ≤ high。NaN 比不過任何範圍，報範圍不對。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} 要是數字，拿到 {value!r}")
    above_low = value >= low if low_inclusive else value > low
    low_text = f"{low} " if low_inclusive else f"{low}（不含）"
    if high is None and not above_low:
        raise ValueError(f"{name} 要 {'≥' if low_inclusive else '>'} {low}，拿到 {value}")
    if high is not None and not (above_low and value <= high):
        raise ValueError(f"{name} 要在 {low_text}~ {high}，拿到 {value}")
    if not math.isfinite(value):
        raise ValueError(f"{name} 要是有限值，拿到 {value}")
