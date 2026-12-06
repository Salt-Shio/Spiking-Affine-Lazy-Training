"""eval 指標：從逐筆結果（每筆的預測、標籤）算統計。eval 印進 log、訓練時的 val 都用這一份。

只放兩處以上共用的：只有一本 notebook 用的統計寫在那本，第二處要用時再搬進來。
"""
import numpy as np


def accuracy(preds, labels) -> float:
    """逐筆預測、標籤 → 準確率：預測對的筆數 ÷ 筆數。例：預測 [3, 1, 2]、標籤 [3, 7, 2] → 2 ÷ 3。

    兩者要是同樣長度的一維整數陣列：不是整數時 raise TypeError；形狀不同、沒有樣本時 raise ValueError。
    """
    preds = np.asarray(preds)
    labels = np.asarray(labels)
    for name, values in (("preds", preds), ("labels", labels)):
        if not np.issubdtype(values.dtype, np.integer):
            raise TypeError(f"{name} 要是整數陣列，拿到 {values.dtype}")
    if preds.ndim != 1 or preds.shape != labels.shape:
        raise ValueError(f"preds、labels 要是同樣長度的一維陣列，拿到形狀 {preds.shape}、{labels.shape}")
    if preds.size == 0:
        raise ValueError("沒有樣本，算不出準確率")
    return float(np.mean(preds == labels))
