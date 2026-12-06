"""eval 的結果資料夾：共用的 config、執行紀錄、log，加上逐筆 csv。

    <結果資料夾>/
      eval_config.yaml、eval_record.yaml、eval.log
      eval_predictions.csv        每筆樣本一列

逐筆 csv 的欄：sample（這次抽樣的第幾筆，從 0 算）、label、pred、loss、score_0、score_1…（解碼交出的每類分數），例：

    sample,label,pred,loss,score_0,score_1,...
    0,3,3,0.887,-0.41,0.12,...

loss、分數寫成讀回來完全相同的值：float32 用能跟其他 float32 分開的最短寫法（最多 9 位有效數字），不然讀回來
可能變同分，自己 argmax 跟 pred 對不上。類別數照表頭的 score_ 欄數讀，不寫死 10 欄。
"""
import csv
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from example.evaluation.eval_config import EvalConfig
from example.results.run_dir import RunDir, _write_text

_FIXED_COLUMNS = ("sample", "label", "pred", "loss")


@dataclass(frozen=True, eq=False)
class Predictions:
    """逐筆結果，第 i 個元素是這次抽樣的第 i 筆（csv 的 sample 欄是 i）。建立時轉成下面的 dtype：

    labels: (筆數,) int32，標籤。
    preds: (筆數,) int32，照解碼規則算好的預測（分數最大、同分取編號小）。
    losses: (筆數,) float32，每筆的 cross entropy。
    scores: (筆數, 類別數) float32，解碼交出的每類分數；量化模型已換回物理尺度，可以直接跟浮點比。
    labels、preds 不是整數、losses、scores 不是浮點數時 raise TypeError；形狀對不上時 raise ValueError。
    """
    labels: np.ndarray
    preds: np.ndarray
    losses: np.ndarray
    scores: np.ndarray

    def __post_init__(self):
        for name, kind, dtype in (("labels", np.integer, np.int32), ("preds", np.integer, np.int32),
                                  ("losses", np.floating, np.float32), ("scores", np.floating, np.float32)):
            values = np.asarray(getattr(self, name))
            if not np.issubdtype(values.dtype, kind):
                raise TypeError(f"{name} 要是{'整數' if kind is np.integer else '浮點數'}陣列，拿到 {values.dtype}")
            object.__setattr__(self, name, values.astype(dtype))
        n_samples = self.labels.shape[0] if self.labels.ndim == 1 else None
        if (n_samples is None or self.preds.shape != (n_samples,) or self.losses.shape != (n_samples,)
                or self.scores.ndim != 2 or self.scores.shape[0] != n_samples or self.scores.shape[1] < 1):
            raise ValueError(f"labels、preds、losses 要是 (筆數,)，scores 要是 (筆數, 類別數)，拿到形狀 "
                             f"{self.labels.shape}、{self.preds.shape}、{self.losses.shape}、{self.scores.shape}")


class EvalRun(RunDir):
    """eval 的結果資料夾。eval 入口寫結果、notebook 讀結果都經過它。"""
    entry = "eval"
    config_type = EvalConfig

    @property
    def predictions_path(self) -> Path:
        return self.path / "eval_predictions.csv"

    def predictions(self) -> Predictions:
        """讀逐筆 csv。檔案不存在時 raise FileNotFoundError；表頭不是 sample、label、pred、loss、score_0…，
        或 sample 欄不是 0、1、2… 時 raise ValueError。"""
        text = self._existing(self.predictions_path).read_text(encoding="utf-8")
        header, *rows = csv.reader(io.StringIO(text))
        n_classes = len(header) - len(_FIXED_COLUMNS)
        if n_classes < 1 or header != _header(n_classes):
            raise ValueError(f"{self.predictions_path.name} 的表頭要是 {list(_FIXED_COLUMNS)} 接 score_0、score_1…，"
                             f"拿到 {header}")
        columns = list(zip(*rows)) if rows else [()] * len(header)
        samples = np.array([int(cell) for cell in columns[0]], dtype=np.int64)
        if not np.array_equal(samples, np.arange(len(rows))):
            raise ValueError(f"{self.predictions_path.name} 的 sample 欄要是 0、1、2…，照抽樣的順序")
        return Predictions(labels=_int_column(columns[1]), preds=_int_column(columns[2]),
                           losses=_float32_column(columns[3]),
                           scores=np.stack([_float32_column(column) for column in columns[4:]], axis=1)
                           if rows else np.zeros((0, n_classes), dtype=np.float32))

    def write_predictions(self, predictions: Predictions) -> None:
        """寫逐筆 csv，蓋過已有的。先寫暫存檔再改名，寫到一半當掉時不會留下壞掉的檔。"""
        if not isinstance(predictions, Predictions):
            raise TypeError(f"predictions 要是 Predictions，拿到 {type(predictions).__name__}")
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(_header(predictions.scores.shape[1]))
        for i in range(predictions.labels.shape[0]):
            writer.writerow([str(i), str(predictions.labels[i]), str(predictions.preds[i]),
                             _float32_text(predictions.losses[i]),
                             *(_float32_text(score) for score in predictions.scores[i])])
        _write_text(self.predictions_path, buffer.getvalue())


def _header(n_classes: int) -> list[str]:
    return [*_FIXED_COLUMNS, *(f"score_{k}" for k in range(n_classes))]


def _float32_text(value: np.float32) -> str:
    """csv 的一格 float32：能跟其他 float32 分開的最短寫法（例 0.1）。讀回時先照 Python float（float64）讀、
    再轉成 float32；這兩步捨入在極少數接近兩個 float32 正中間的寫法會差一格，這時改寫 float64 的完整寫法
    （float32 的值 float64 都存得精確），保證讀回來完全相同。"""
    text = str(value)
    if np.float32(float(text)).tobytes() == value.tobytes():
        return text
    return repr(float(value))


def _float32_column(cells) -> np.ndarray:
    """照 _float32_text 的讀法：先讀成 float64，再轉成 float32。"""
    return np.array([float(cell) for cell in cells], dtype=np.float64).astype(np.float32)


def _int_column(cells) -> np.ndarray:
    return np.array([int(cell) for cell in cells], dtype=np.int32)
