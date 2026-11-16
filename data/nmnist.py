"""N-MNIST 的讀檔。只用 numpy，不知道 salt。

資料集放在本檔旁邊的 datasets/N-MNIST/，底下 Train/（54000 筆）、Val/（6000 筆）、Test/（10000 筆），
各分 0～9 子資料夾，標籤就是子資料夾的名字。Val/ 由 data/make_val_split.py 產生，程式只讀、不切。
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATASET_ROOT = Path(__file__).resolve().parent / "datasets" / "N-MNIST"

_SPLIT_DIRS = {"train": "Train", "val": "Val", "test": "Test"}
_N_CLASSES = 10
_IMG_SIZE = 34
_EVENT_BYTES = 5


@dataclass(frozen=True)
class DatasetInfo:
    channels: int    # channel 0 是 OFF、1 是 ON
    height: int
    width: int
    n_classes: int


INFO = DatasetInfo(channels=2, height=_IMG_SIZE, width=_IMG_SIZE, n_classes=_N_CLASSES)


@dataclass(frozen=True, eq=False)
class Split:
    """一個 split 抽出來的樣本。陣列都是 int32。

    每筆樣本長度固定 max_events：前 n_real_events[i] 筆是真事件，後面是空位。
    空位的 x、y、c 是 0，時間是最後一筆真事件的時間，整列時間維持不遞減；排除空位要靠 n_real_events。
    """
    times: np.ndarray          # (N, max_events) 整數毫秒，不遞減
    x: np.ndarray              # (N, max_events)
    y: np.ndarray              # (N, max_events)
    c: np.ndarray              # (N, max_events) 0 是 OFF、1 是 ON
    n_real_events: np.ndarray  # (N,)
    labels: np.ndarray         # (N,) 0～9
    info: DatasetInfo


def load_split(split: str, n_samples: int, seed: int, max_events: int) -> Split:
    """從 split（train、val、test）用 seed 抽 n_samples 筆，每筆取前 max_events 筆事件。

    抽法：用 seed 把整個 split 打亂，取前 n_samples 筆。同一個 seed 抽 n 筆，就是抽更多筆時的前 n 筆；
    n_samples 等於 split 的筆數時，seed 只決定順序。
    """
    if split not in _SPLIT_DIRS:
        raise ValueError(f"split 只收 {list(_SPLIT_DIRS)}，拿到 {split!r}")
    if max_events < 1:
        raise ValueError(f"max_events 要是 1 以上的整數，拿到 {max_events}")
    files, pool_labels = _list_files(DATASET_ROOT / _SPLIT_DIRS[split])
    if not 1 <= n_samples <= len(files):
        raise ValueError(f"{split} 有 {len(files)} 筆，n_samples 要在 1 ~ {len(files)}，拿到 {n_samples}")

    picked = np.random.default_rng(seed).permutation(len(files))[:n_samples]

    times = np.empty((n_samples, max_events), dtype=np.int32)
    xs = np.empty((n_samples, max_events), dtype=np.int32)
    ys = np.empty((n_samples, max_events), dtype=np.int32)
    cs = np.empty((n_samples, max_events), dtype=np.int32)
    n_real = np.empty(n_samples, dtype=np.int32)
    for row, file_idx in enumerate(picked):
        x, y, c, t = _decode_bin_file(files[file_idx])
        xs[row], ys[row], cs[row], times[row], n_real[row] = _fit_length(x, y, c, t, max_events)

    return Split(times=times, x=xs, y=ys, c=cs, n_real_events=n_real,
                 labels=pool_labels[picked], info=INFO)


def _list_files(split_dir: Path) -> tuple[list[Path], np.ndarray]:
    """split 資料夾底下 0～9 子資料夾的 .bin 檔跟標籤，照（數字, 檔名）排。

    資料夾或子資料夾不存在就報錯：glob 不存在的資料夾只會回傳空清單，不報錯。
    """
    if not split_dir.is_dir():
        raise FileNotFoundError(f"找不到 {split_dir}；新的資料集由 `python -m data.make_val_split` 產生")
    files: list[Path] = []
    labels: list[int] = []
    for digit in range(_N_CLASSES):
        digit_dir = split_dir / str(digit)
        if not digit_dir.is_dir():
            raise FileNotFoundError(f"找不到 {digit_dir}")
        digit_files = sorted(digit_dir.glob("*.bin"))
        files.extend(digit_files)
        labels.extend([digit] * len(digit_files))
    return files, np.asarray(labels, dtype=np.int32)


def _decode_bin_file(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """讀一個 .bin 檔，回傳 (x, y, c, t)，照檔案裡的順序。

    每筆事件 5 bytes：byte0 是 x，byte1 是 y，byte2 最高位是極性（1 是 ON），
    byte2 低 7 位接 byte3、byte4 是 23 位元的微秒時間。時間除以 1000 取 floor 換成毫秒，
    同一毫秒的事件保留檔案順序（同一毫秒的處理順序會改變最後的 V）。
    """
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size % _EVENT_BYTES != 0:
        raise ValueError(f"{path} 有 {raw.size} bytes，不是 {_EVENT_BYTES} 的倍數，不是 N-MNIST 的格式")
    raw = raw.reshape(-1, _EVENT_BYTES).astype(np.int32)
    x = raw[:, 0]
    y = raw[:, 1]
    if raw.shape[0] > 0 and (x.max() >= _IMG_SIZE or y.max() >= _IMG_SIZE):
        raise ValueError(f"{path} 座標超出 0 ~ {_IMG_SIZE - 1}：x 最大 {x.max()}、y 最大 {y.max()}")
    c = raw[:, 2] >> 7
    t_us = ((raw[:, 2] & 0x7F) << 16) | (raw[:, 3] << 8) | raw[:, 4]
    t = t_us // 1000
    if np.any(np.diff(t) < 0):
        raise ValueError(f"{path} 的時間有遞減，第 {int(np.argmax(np.diff(t) < 0)) + 1} 筆之後")
    return x, y, c, t


def _fit_length(x: np.ndarray, y: np.ndarray, c: np.ndarray, t: np.ndarray, max_events: int
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """把一筆樣本變成長度 max_events，回傳 (x, y, c, t, 真事件數)。

    超過只留最早的；不足補空位：x、y、c 補 0，時間補最後一筆真事件的時間（沒有真事件時補 0）。
    """
    n = min(len(t), max_events)
    pad = max_events - n
    pad_time = t[n - 1] if n > 0 else 0
    return (np.pad(x[:n], (0, pad)),
            np.pad(y[:n], (0, pad)),
            np.pad(c[:n], (0, pad)),
            np.pad(t[:n], (0, pad), constant_values=pad_time),
            n)
