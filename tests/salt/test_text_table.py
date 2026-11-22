"""salt/text_table.py：給人看的對齊表格，全形字佔 2 格。"""
from salt.text_table import format_table


def test_aligns_full_width_text():
    """「寫法」兩個全形字佔 4 格，跟 measured 開頭對齊；每欄之間空 2 格。"""
    assert format_table([("層", "寫法", "最後寬度"), ("conv1", "measured", "12"), ("out", "fixed 9", "9")]) == [
        "層     寫法      最後寬度",
        "conv1  measured  12",
        "out    fixed 9   9",
    ]


def test_no_trailing_spaces():
    assert format_table([("長的欄名", "x"), ("a", "")]) == ["長的欄名  x", "a"]
