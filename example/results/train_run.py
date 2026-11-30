"""train 的結果資料夾：共用的 config、執行紀錄、log，加上指標 csv、模型檔、checkpoint。

    <結果資料夾>/
      train_config.yaml、train_record.yaml、train.log
      train_metrics.csv           每個 epoch 一列
      train_checkpoint.npz        續練用，不是模型檔，放最上層免得被誤交給 quant
      train_weights/
        epoch_001.npz …           權重快照，每 record.weight_snapshot_every 個 epoch 一份
        best.npz、final.npz

只有 weight_snapshot_every 會改變檔案數量。模型檔的格式歸 salt 的存讀，checkpoint 的格式歸訓練，這裡只決定路徑。
"""
import csv
import io
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from example.results.run_dir import RunDir, _write_atomically, _write_text
from example.training.checkpoint import Checkpoint, load_checkpoint, read_completed_epochs, save_checkpoint
from example.training.train_config import TrainConfig
from salt.network import Network
from salt.saving import SavedModel, load_model, save_model

_SNAPSHOT = re.compile(r"epoch_(\d+)\.npz")
_NAMED_WEIGHTS = ("best", "final")


class TrainRun(RunDir):
    """train 的結果資料夾。入口寫結果、續練、notebook 讀結果都經過它。"""
    entry = "train"
    config_type = TrainConfig

    @property
    def metrics_path(self) -> Path:
        return self.path / "train_metrics.csv"

    @property
    def checkpoint_path(self) -> Path:
        return self.path / "train_checkpoint.npz"

    @property
    def weights_dir(self) -> Path:
        return self.path / "train_weights"

    # ---------- 指標 csv ----------

    def metrics(self) -> dict[str, np.ndarray]:
        """指標 csv → 欄名 → 每個 epoch 一個值的陣列，照 csv 的欄位順序。epoch 欄是 int，其餘是 float。
        檔案不存在時 raise FileNotFoundError。"""
        header, rows = self._read_metrics()
        return {name: np.array([int(row[i]) if name == "epoch" else float(row[i]) for row in rows],
                               dtype=np.int64 if name == "epoch" else np.float64)
                for i, name in enumerate(header)}

    def append_metrics(self, row: Mapping[str, Any]) -> None:
        """加一列（一個 epoch）。第一列決定欄名跟順序，之後每列的 key 要一模一樣，不同時 raise ValueError：
        指標名拼錯、少算一個數時在這裡報錯，不會默默錯位。第一欄要是 epoch。
        數字寫成讀回來完全相同的位數。整份先寫暫存檔再改名，寫到一半當掉時舊的那份還在。"""
        names = list(row)
        if not names or names[0] != "epoch":
            raise ValueError(f"指標的第一欄要是 epoch，拿到 {names[:1]}")
        if self.metrics_path.is_file():
            header, rows = self._read_metrics()
            if names != header:
                raise ValueError(f"這一列的欄位跟 {self.metrics_path.name} 的表頭不同：多了 "
                                 f"{[n for n in names if n not in header]}、少了 {[n for n in header if n not in names]}"
                                 f"{'（順序不同）' if sorted(names) == sorted(header) else ''}")
        else:
            header, rows = names, []
        rows.append([_metric_text(row[name]) for name in names])
        self._write_metrics(header, rows)

    def drop_metrics_after(self, epoch: int) -> None:
        """續練時刪掉 epoch 之後的列：寫完 csv、還沒存 checkpoint 就當掉，會多出一列。檔案不存在時不做事。"""
        if not self.metrics_path.is_file():
            return
        header, rows = self._read_metrics()
        self._write_metrics(header, [row for row in rows if int(row[0]) <= epoch])

    def _read_metrics(self) -> tuple[list[str], list[list[str]]]:
        text = self._existing(self.metrics_path).read_text(encoding="utf-8")
        lines = list(csv.reader(io.StringIO(text)))
        return lines[0], lines[1:]

    def _write_metrics(self, header: list[str], rows: list[list[str]]) -> None:
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
        _write_text(self.metrics_path, buffer.getvalue())

    # ---------- 模型檔 ----------

    def snapshot_epochs(self) -> list[int]:
        """有存權重快照的 epoch，由小到大。"""
        if not self.weights_dir.is_dir():
            return []
        return sorted(int(match.group(1)) for path in self.weights_dir.iterdir()
                      if (match := _SNAPSHOT.fullmatch(path.name)))

    def weights_path(self, which: int | str) -> Path:
        """模型檔的路徑：第幾個 epoch 的快照（int，epoch 從 1 算）、"best"、"final"。不檢查檔案在不在。"""
        if which in _NAMED_WEIGHTS:
            return self.weights_dir / f"{which}.npz"
        if isinstance(which, bool) or not isinstance(which, int) or which < 1:
            raise ValueError(f"which 要是 ≥ 1 的 epoch 或 {list(_NAMED_WEIGHTS)}，拿到 {which!r}")
        return self.weights_dir / f"epoch_{which:03d}.npz"

    def weights(self, which: int | str) -> SavedModel:
        """讀模型檔（網路、權重、train 用的 chunk_size）：第幾個 epoch 的快照、"best"、"final"。

        要沒存的快照時 raise FileNotFoundError，訊息列出有哪些；要 final 但 train 沒跑完時訊息說完成到第幾個 epoch。
        """
        path = self.weights_path(which)
        if path.is_file():
            return load_model(path)
        if which == "final":
            done = (f"checkpoint 完成到第 {self.completed_epochs()} 個 epoch" if self.checkpoint_path.is_file()
                    else "連第一個 epoch 都沒跑完")
            raise FileNotFoundError(f"{self.path} 沒有 final：train 沒跑完，{done}")
        if which == "best":
            raise FileNotFoundError(f"{self.path} 沒有 best：第一個 epoch 還沒跑完")
        raise FileNotFoundError(f"{self.path} 沒有 epoch {which} 的權重快照，有的是 {self.snapshot_epochs()}")

    def save_weights(self, which: int | str, network: Network, weights: Mapping[str, Any], *,
                     chunk_sizes: Mapping[str, int]) -> None:
        """存模型檔（蓋過已有的）：第幾個 epoch 的快照、"best"、"final"。格式、檢查見 salt.saving.save_model。"""
        path = self.weights_path(which)
        self.weights_dir.mkdir(exist_ok=True)
        save_model(path, network, weights, chunk_sizes=chunk_sizes)

    # ---------- checkpoint ----------

    def save_checkpoint(self, checkpoint: Checkpoint) -> None:
        """存 checkpoint，蓋掉舊的：先寫暫存檔再改名，寫到一半當掉時舊的那份還在。格式見 example.training.checkpoint。"""
        _write_atomically(self.checkpoint_path, lambda file: save_checkpoint(file, checkpoint), binary=True)

    def load_checkpoint(self, network: Network, opt_state_template: Any) -> Checkpoint:
        """讀 checkpoint。沒有時 raise FileNotFoundError；對不上時見 example.training.checkpoint.load_checkpoint。"""
        return load_checkpoint(self._existing(self.checkpoint_path), network, opt_state_template)

    def completed_epochs(self) -> int:
        """checkpoint 完成到第幾個 epoch。沒有 checkpoint（第一個 epoch 沒跑完）時 raise FileNotFoundError。"""
        return read_completed_epochs(self._existing(self.checkpoint_path))

    # ---------- 執行紀錄 ----------

    def add_resume_record(self, entry: Mapping[str, Any], diff: str) -> None:
        """執行紀錄加一筆續練：entry 接在 resumes 後面，diff 放進 diffs 的 resume_<第幾次>，整份寫回。
        diffs 一直放最後，上面的欄位一眼看完。"""
        record = self.record()
        resumes = [*record.get("resumes", []), dict(entry)]
        diffs = {**record.get("diffs", {}), f"resume_{len(resumes)}": diff}
        updated = {key: value for key, value in record.items() if key not in ("resumes", "diffs")}
        updated["resumes"] = resumes
        updated["diffs"] = diffs
        self.write_record(updated)


def _metric_text(value) -> str:
    """csv 的一格：int 原樣；其餘轉成 Python float 用 repr，讀回來完全相同。"""
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return str(int(value))
    return repr(float(value))
