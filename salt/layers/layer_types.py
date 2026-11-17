"""種類名 → 層設定的型別。config 讀取照層的 `type:` 查這張表，存讀存網路時記種類名、讀回時也查它。

加一種層，表裡加一行。
"""
from salt.layers.conv import ConvConfig
from salt.layers.fc import FCConfig

LAYER_TYPES = {"conv": ConvConfig, "fc": FCConfig}
