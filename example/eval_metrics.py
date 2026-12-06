"""eval 指標：從逐筆結果（每筆的分數、預測、標籤）算統計。訓練、val、eval 都用這一份，算法只有一種。

只放兩處以上共用的：只有一本 notebook 用的統計寫在那本，第二處要用時再搬進來。
"""
import jax
import jax.numpy as jnp
import numpy as np
import optax


def sample_losses(scores, labels) -> jax.Array:
    """每筆的 cross entropy：(筆數, 類別數) 的分數、(筆數,) 的整數標籤 → (筆數,)。

    train step 取平均當 loss，要對它求梯度，所以是 jax 的函式。val loss、eval 的逐筆 loss 也用它。
    訓練要加別的項（例如正則化）時加在 train step，不改這裡，評的 loss 才一直是單純的 cross entropy。
    """
    return optax.softmax_cross_entropy_with_integer_labels(jnp.asarray(scores), jnp.asarray(labels))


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
