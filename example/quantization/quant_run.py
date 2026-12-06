"""quant 的結果資料夾：共用的 config、執行紀錄、log，加上量化模型檔。

    <結果資料夾>/
      quant_config.yaml、quant_record.yaml、quant.log
      quantized_model.npz

量化模型檔的格式歸 salt 的存讀，這裡只決定路徑。沒有 csv（沒有每個 epoch、每筆一個的數），沒有 checkpoint
（量寬度只跑一次，當掉就重跑）。
"""
from collections.abc import Mapping
from pathlib import Path

from example.quantization.quant_config import QuantConfig
from example.results.run_dir import RunDir
from salt.network import Network
from salt.quant_params import QuantParams
from salt.saving import SavedQuantModel, load_quant_model, save_quant_model


class QuantRun(RunDir):
    """quant 的結果資料夾。quant 入口寫結果、eval 入口和 notebook 讀量化模型檔都可以經過它。"""
    entry = "quant"
    config_type = QuantConfig

    @property
    def quantized_model_path(self) -> Path:
        return self.path / "quantized_model.npz"

    def quantized_model(self) -> SavedQuantModel:
        """讀量化模型檔（網路、每層量化參數）。還沒寫時 raise FileNotFoundError；格式見 salt.saving.load_quant_model。"""
        return load_quant_model(self._existing(self.quantized_model_path))

    def save_quantized_model(self, network: Network, params: Mapping[str, QuantParams]) -> None:
        """存量化模型檔。格式、檢查見 salt.saving.save_quant_model。"""
        save_quant_model(self.quantized_model_path, network, params)
