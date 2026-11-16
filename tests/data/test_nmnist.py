"""data/nmnist.py：解 .bin 檔、截斷補空位、從資料夾抽樣。

1. 解 .bin 檔：自己寫幾筆事件的 bytes，答案照格式手算；格式錯的檔要報錯。
2. 截斷、補空位：小陣列，答案手算。
3. 真的資料集：已知檔案的前 10 筆、Train/ Val/ Test/ 筆數跟不重疊、load_split 的形狀、空位、決定性、錯誤。
"""
import numpy as np
import pytest

from data.nmnist import DATASET_ROOT, INFO, _decode_bin_file, _fit_length, _list_files, load_split


def _write_bin(tmp_path, rows):
    path = tmp_path / "sample.bin"
    path.write_bytes(bytes(b for row in rows for b in row))
    return path


# ---------- 1. 解 .bin 檔 ----------

def test_decode_hand_written_events(tmp_path):
    """每筆 5 bytes：x、y、極性 + 時間高 7 位、時間中 8 位、時間低 8 位；時間是微秒，除以 1000 取 floor。"""
    path = _write_bin(tmp_path, [
        [1, 2, 0x00, 0x03, 0xE7],    # x 1、y 2、OFF、0x0003E7 = 999 µs → 0 ms
        [3, 4, 0x80, 0x03, 0xE8],    # x 3、y 4、ON、0x0003E8 = 1000 µs → 1 ms
        [33, 33, 0x00, 0x07, 0xCF],  # x 33、y 33、OFF、0x0007CF = 1999 µs → 1 ms，跟上一筆同一毫秒
        [5, 7, 0x81, 0x00, 0x10],    # x 5、y 7、ON、0x010010 = 65552 µs → 65 ms（byte2 低 7 位是時間最高位）
    ])
    x, y, c, t = _decode_bin_file(path)
    assert x.tolist() == [1, 3, 33, 5]
    assert y.tolist() == [2, 4, 33, 7]
    assert c.tolist() == [0, 1, 0, 1]
    assert t.tolist() == [0, 1, 1, 65]   # 同一毫秒的兩筆（x 3、x 33）照檔案順序


def test_decode_empty_file(tmp_path):
    x, y, c, t = _decode_bin_file(_write_bin(tmp_path, []))
    assert len(x) == len(y) == len(c) == len(t) == 0


def test_decode_rejects_size_not_multiple_of_5(tmp_path):
    with pytest.raises(ValueError, match="不是 5 的倍數"):
        _decode_bin_file(_write_bin(tmp_path, [[1, 2, 0x00, 0x03, 0xE7], [1, 2]]))


def test_decode_rejects_coordinate_out_of_range(tmp_path):
    with pytest.raises(ValueError, match="座標超出"):
        _decode_bin_file(_write_bin(tmp_path, [[34, 0, 0x00, 0x00, 0x01]]))


def test_decode_rejects_decreasing_time(tmp_path):
    path = _write_bin(tmp_path, [
        [0, 0, 0x00, 0x07, 0xD0],    # 2000 µs → 2 ms
        [0, 0, 0x00, 0x03, 0xE8],    # 1000 µs → 1 ms，比上一筆早
    ])
    with pytest.raises(ValueError, match="遞減"):
        _decode_bin_file(path)


# ---------- 2. 截斷、補空位 ----------

def _arrays(x, y, c, t):
    return tuple(np.asarray(a, dtype=np.int32) for a in (x, y, c, t))


def test_fit_length_pads_with_zero_and_last_time():
    x, y, c, t, n = _fit_length(*_arrays([1, 2, 3], [4, 5, 6], [1, 0, 1], [0, 1, 1]), max_events=5)
    assert n == 3
    assert x.tolist() == [1, 2, 3, 0, 0]
    assert y.tolist() == [4, 5, 6, 0, 0]
    assert c.tolist() == [1, 0, 1, 0, 0]
    assert t.tolist() == [0, 1, 1, 1, 1]


def test_fit_length_keeps_earliest_when_too_long():
    x, y, c, t, n = _fit_length(*_arrays([1, 2, 3], [4, 5, 6], [1, 0, 1], [0, 1, 1]), max_events=2)
    assert n == 2
    assert x.tolist() == [1, 2]
    assert y.tolist() == [4, 5]
    assert c.tolist() == [1, 0]
    assert t.tolist() == [0, 1]


def test_fit_length_exact_length_unchanged():
    x, y, c, t, n = _fit_length(*_arrays([1, 2], [4, 5], [1, 0], [3, 7]), max_events=2)
    assert n == 2
    assert x.tolist() == [1, 2]
    assert t.tolist() == [3, 7]


def test_fit_length_no_real_events_pads_time_zero():
    x, y, c, t, n = _fit_length(*_arrays([], [], [], []), max_events=3)
    assert n == 0
    assert x.tolist() == y.tolist() == c.tolist() == t.tolist() == [0, 0, 0]


# ---------- 3. 真的資料集 ----------

# Train/0/00002.bin 前 10 筆事件，逐 byte 手動解出的答案。
_KNOWN_FILE = DATASET_ROOT / "Train" / "0" / "00002.bin"
_KNOWN_X = [10, 33, 12, 33, 14, 16, 7, 1, 16, 18]
_KNOWN_Y = [30, 20, 27, 3, 23, 10, 30, 28, 11, 19]
_KNOWN_C = [1, 1, 1, 1, 0, 0, 1, 1, 0, 1]
_KNOWN_T_US = [937, 1030, 1052, 2078, 2383, 3189, 4003, 4975, 6609, 6678]


def test_known_file_first_events():
    x, y, c, t = _decode_bin_file(_KNOWN_FILE)
    assert x[:10].tolist() == _KNOWN_X
    assert y[:10].tolist() == _KNOWN_Y
    assert c[:10].tolist() == _KNOWN_C
    assert t[:10].tolist() == [us // 1000 for us in _KNOWN_T_US]


def test_split_folders_counts_and_disjoint():
    keys = {}
    for split_dir, expected in (("Train", 54000), ("Val", 6000), ("Test", 10000)):
        files, labels = _list_files(DATASET_ROOT / split_dir)
        assert len(files) == expected, split_dir
        assert set(labels.tolist()) == set(range(10)), split_dir
        keys[split_dir] = {(f.parent.name, f.name) for f in files}
    assert keys["Train"].isdisjoint(keys["Val"])


def test_load_split_shapes_and_padding():
    max_events = 2000
    s = load_split("val", n_samples=30, seed=0, max_events=max_events)
    assert s.info == INFO
    for a in (s.times, s.x, s.y, s.c):
        assert a.shape == (30, max_events) and a.dtype == np.int32
    assert s.n_real_events.shape == (30,) and s.n_real_events.dtype == np.int32
    assert s.labels.shape == (30,) and s.labels.dtype == np.int32
    assert set(s.labels.tolist()) <= set(range(10))
    # max_events 2000 比大部分樣本的事件數少，30 筆裡應該有被截斷的
    assert np.any(s.n_real_events == max_events)
    for i in range(30):
        n = int(s.n_real_events[i])
        assert 1 <= n <= max_events
        assert np.all(np.diff(s.times[i]) >= 0)   # 含空位整列不遞減
        assert s.x[i, :n].max() < 34 and s.y[i, :n].max() < 34
        assert set(s.c[i, :n].tolist()) <= {0, 1}
        assert np.all(s.x[i, n:] == 0) and np.all(s.y[i, n:] == 0) and np.all(s.c[i, n:] == 0)
        assert np.all(s.times[i, n:] == s.times[i, n - 1])


def _same_split(a, b):
    return all(np.array_equal(getattr(a, f), getattr(b, f))
               for f in ("times", "x", "y", "c", "n_real_events", "labels"))


def test_load_split_same_seed_same_result_and_prefix():
    small = load_split("val", n_samples=5, seed=3, max_events=100)
    again = load_split("val", n_samples=5, seed=3, max_events=100)
    large = load_split("val", n_samples=20, seed=3, max_events=100)
    assert _same_split(small, again)
    # 同一個 seed 抽 5 筆，就是抽 20 筆時的前 5 筆
    assert np.array_equal(large.labels[:5], small.labels)
    assert np.array_equal(large.times[:5], small.times)
    assert np.array_equal(large.x[:5], small.x)


def test_load_split_different_seed_different_samples():
    a = load_split("val", n_samples=20, seed=0, max_events=2000)
    b = load_split("val", n_samples=20, seed=1, max_events=2000)
    assert not np.array_equal(a.n_real_events, b.n_real_events)


@pytest.mark.parametrize("kwargs, message", [
    (dict(split="Val", n_samples=1, seed=0, max_events=10), "split 只收"),
    (dict(split="val", n_samples=0, seed=0, max_events=10), "n_samples"),
    (dict(split="test", n_samples=10001, seed=0, max_events=10), "n_samples"),
    (dict(split="val", n_samples=1, seed=0, max_events=0), "max_events"),
])
def test_load_split_rejects_bad_arguments(kwargs, message):
    with pytest.raises(ValueError, match=message):
        load_split(**kwargs)


def test_list_files_missing_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        _list_files(tmp_path / "Train")
