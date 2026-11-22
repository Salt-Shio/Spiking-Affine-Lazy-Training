"""給人看的對齊表格：網路的形狀表、量化轉換的每層寬度表都用。

終端機上中文這類全形字佔 2 格，用字數對齊會歪，所以照佔幾格補空白。
"""
import unicodedata
from collections.abc import Sequence


def format_table(rows: Sequence[Sequence[str]]) -> list[str]:
    """每列排成一行：欄跟欄之間空 2 格，每欄靠左對齊，行尾不留空白。

    rows: 至少一列，每列的欄數一樣；第一列通常是欄名。
    """
    widths = [max(_display_width(row[i]) for row in rows) for i in range(len(rows[0]))]
    return ["  ".join(_pad(cell, width) for cell, width in zip(row, widths)).rstrip() for row in rows]


def _display_width(text: str) -> int:
    """在終端機上佔幾格：中文這類全形字佔 2 格。"""
    return sum(2 if unicodedata.east_asian_width(char) in ("W", "F") else 1 for char in text)


def _pad(text: str, width: int) -> str:
    """右邊補空白到佔 width 格。"""
    return text + " " * (width - _display_width(text))
