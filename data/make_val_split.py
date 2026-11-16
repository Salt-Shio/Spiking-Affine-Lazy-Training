"""一次性程式：從原始 N-MNIST 資料夾產生 Train/、Val/、Test/（放在 data.nmnist.DATASET_ROOT）。

原始資料夾的 Train/ 60000 筆照（數字, 檔名）排，np.random.RandomState(0) 打亂，前 6000 筆放 Val/、其餘放 Train/；
Test/ 原樣複製。為什麼這樣切見系統架構.md 第 8 項。來源資料夾只讀不動。
先複製到暫存資料夾、檢查完才改名成正式的，中途當掉不會留下半套的資料集。

    python -m data.make_val_split <原始 N-MNIST 資料夾>
"""
import argparse
import shutil
from pathlib import Path

import numpy as np

from data.nmnist import DATASET_ROOT, _list_files

_VAL_SPLIT_SEED = 0
_N_SOURCE_TRAIN = 60000
_N_VAL = 6000
_N_TEST = 10000


def split_train_val(source_root: Path) -> tuple[list[Path], list[Path]]:
    """把原始資料夾的 Train/ 切成 (放進 Train/ 的檔, 放進 Val/ 的檔)。"""
    files, _ = _list_files(source_root / "Train")
    if len(files) != _N_SOURCE_TRAIN:
        raise ValueError(f"{source_root / 'Train'} 應該有 {_N_SOURCE_TRAIN} 筆，拿到 {len(files)}")
    perm = np.random.RandomState(_VAL_SPLIT_SEED).permutation(len(files))
    return [files[i] for i in perm[_N_VAL:]], [files[i] for i in perm[:_N_VAL]]


def copy_into(files: list[Path], split_dir: Path) -> None:
    """把檔案複製到 split_dir/<數字>/<檔名>，數字取自來源的子資料夾。"""
    for src in files:
        dst = split_dir / src.parent.name / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)


def check(new_root: Path, train_src: list[Path], val_src: list[Path], test_src: list[Path]) -> None:
    """新的 Train/、Val/、Test/ 跟要複製的檔逐檔相同（同一組（數字, 檔名）、大小相同），Train/ 跟 Val/ 不重疊。"""
    expected = {"Train": train_src, "Val": val_src, "Test": test_src}
    keys_by_split = {}
    for split_name, src_files in expected.items():
        new_files, _ = _list_files(new_root / split_name)
        src_by_key = {(f.parent.name, f.name): f for f in src_files}
        new_by_key = {(f.parent.name, f.name): f for f in new_files}
        if new_by_key.keys() != src_by_key.keys():
            raise RuntimeError(f"{split_name}/ 的檔跟要複製的不同：多 {len(new_by_key.keys() - src_by_key.keys())} 個、"
                               f"少 {len(src_by_key.keys() - new_by_key.keys())} 個")
        for key, src in src_by_key.items():
            if new_by_key[key].stat().st_size != src.stat().st_size:
                raise RuntimeError(f"{split_name}/{key[0]}/{key[1]} 大小跟來源不同")
        keys_by_split[split_name] = new_by_key.keys()
    overlap = keys_by_split["Train"] & keys_by_split["Val"]
    if overlap:
        raise RuntimeError(f"Train/ 跟 Val/ 有 {len(overlap)} 個重疊的檔")
    n_train_val = len(keys_by_split["Train"]) + len(keys_by_split["Val"])
    if n_train_val != _N_SOURCE_TRAIN:
        raise RuntimeError(f"Train/ + Val/ 應該是 {_N_SOURCE_TRAIN} 筆，拿到 {n_train_val}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source_root", type=Path, help="原始 N-MNIST 資料夾（底下有 Train/、Test/，各分 0～9）")
    source_root = parser.parse_args().source_root.resolve()

    if DATASET_ROOT.exists():
        raise FileExistsError(f"{DATASET_ROOT} 已經存在，不蓋掉")
    staging = DATASET_ROOT.with_name(DATASET_ROOT.name + ".partial")
    if staging.exists():
        raise FileExistsError(f"{staging} 是上次沒跑完留下的，確認後刪掉再跑")

    train_src, val_src = split_train_val(source_root)
    test_src, _ = _list_files(source_root / "Test")
    if len(test_src) != _N_TEST:
        raise ValueError(f"{source_root / 'Test'} 應該有 {_N_TEST} 筆，拿到 {len(test_src)}")

    for split_name, src_files in (("Train", train_src), ("Val", val_src), ("Test", test_src)):
        print(f"複製 {split_name}/：{len(src_files)} 筆", flush=True)
        copy_into(src_files, staging / split_name)
    check(staging, train_src, val_src, test_src)
    staging.rename(DATASET_ROOT)
    print(f"完成：{DATASET_ROOT}")


if __name__ == "__main__":
    main()
