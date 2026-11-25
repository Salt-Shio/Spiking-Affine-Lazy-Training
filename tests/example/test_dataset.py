"""example/dataset.py：資料集轉接。

1. data 節：YAML 轉成 DataConfig、有寫哪些 split、欄位範圍。
2. 網路跟資料集比對：輸入形狀、類別數（膜電位回歸、群體）。
3. 攤平：換掉 data 的抽樣，自己給幾筆座標，來源編號照 c × 34 × 34 + y × 34 + x 手算；標籤原樣交出；報錯。
4. 真的資料集：抽幾筆 val，跟 data 直接抽的結果對照。
"""
import numpy as np
import pytest

import example.dataset as dataset
from data.nmnist import INFO, Split, load_split
from example.config import from_dict, load_yaml
from example.dataset import DataConfig, SplitSampling, check_dataset_match, load_samples
from salt.decoders import MembraneRegression, Population
from salt.layers.conv import ConvConfig
from salt.layers.fc import FCConfig
from salt.network import Network


def _network(input_shape=(2, 34, 34), neurons=10, decoder=None):
    fires = decoder is not None
    neuron = dict(v_th=1.0, alpha=2.0) if fires else {}
    conv = ConvConfig(channels=4, kernel=3, stride=2, padding=1, tau=16.0, v_th=1.0, fires=True, alpha=2.0, init_k=5.0)
    out = FCConfig(name="out", neurons=neurons, tau=16.0, fires=fires, init_k=5.0, **neuron)
    return Network(input_shape, [conv, out], decoder or MembraneRegression())


NETWORK = _network()


# ---------- 1. data 節 ----------

def test_data_section_from_yaml():
    data = from_dict(load_yaml("""
max_events: 2000
train: {n_samples: 10000, seed: 0}
val:   {n_samples: 2000,  seed: 3}
"""), DataConfig)
    assert data == DataConfig(max_events=2000, train=SplitSampling(10000, 0), val=SplitSampling(2000, 3))
    assert data.splits == ("train", "val")
    assert from_dict({"max_events": 100, "test": {"n_samples": 5, "seed": 0}}, DataConfig).splits == ("test",)


def test_data_section_ranges():
    with pytest.raises(ValueError, match="max_events 要 ≥ 1"):
        DataConfig(max_events=0)
    with pytest.raises(ValueError, match="n_samples 要 ≥ 1"):
        SplitSampling(n_samples=0, seed=0)
    with pytest.raises(ValueError, match="seed 要 ≥ 0"):
        SplitSampling(n_samples=1, seed=-1)
    with pytest.raises(TypeError, match="val 要是 SplitSampling"):
        DataConfig(max_events=10, val={"n_samples": 1, "seed": 0})


# ---------- 2. 網路跟資料集比對 ----------

def test_matching_network_passes():
    check_dataset_match(NETWORK)
    check_dataset_match(_network(neurons=50, decoder=Population(group_size=5)))   # 50 ÷ 5 = 10 類


def test_input_shape_mismatch():
    with pytest.raises(ValueError, match=r"輸入形狀 \(2, 40, 40\) 跟 N-MNIST 的 \(2, 34, 34\) 對不上"):
        check_dataset_match(_network(input_shape=(2, 40, 40)))


def test_class_count_mismatch():
    with pytest.raises(ValueError, match="解碼出 12 類，N-MNIST 是 10 類"):
        check_dataset_match(_network(neurons=12))
    with pytest.raises(ValueError, match="解碼出 5 類"):
        check_dataset_match(_network(neurons=25, decoder=Population(group_size=5)))


# ---------- 3. 攤平 ----------

def _fake_split(monkeypatch):
    """換掉 data 的抽樣：2 筆樣本、每筆 4 格；第 1 筆 3 筆真事件，第 2 筆 1 筆真事件。記下收到的參數。"""
    calls = []

    def fake_load_split(split, n_samples, seed, max_events):
        calls.append((split, n_samples, seed, max_events))
        return Split(times=np.array([[0, 1, 5, 5], [2, 2, 2, 2]], dtype=np.int32),
                     x=np.array([[1, 0, 33, 0], [7, 0, 0, 0]], dtype=np.int32),
                     y=np.array([[1, 0, 33, 0], [2, 0, 0, 0]], dtype=np.int32),
                     c=np.array([[0, 1, 1, 0], [1, 0, 0, 0]], dtype=np.int32),
                     n_real_events=np.array([3, 1], dtype=np.int32),
                     labels=np.array([4, 9], dtype=np.int32), info=INFO)

    monkeypatch.setattr(dataset, "load_split", fake_load_split)
    return calls


def test_flatten_coordinates(monkeypatch):
    calls = _fake_split(monkeypatch)
    data = DataConfig(max_events=4, train=SplitSampling(50, 1), val=SplitSampling(2, 7))
    samples = load_samples(NETWORK, data, "val")
    assert calls == [("val", 2, 7, 4)]   # 抽 val 用 val 的筆數、種子，max_events 共用
    # (x 1, y 1, c 0) → 35；(x 0, y 0, c 1) → 1156；(x 33, y 33, c 1) → 1156 + 33 × 34 + 33 = 2311；
    # (x 7, y 2, c 1) → 1156 + 68 + 7 = 1231；空位的座標都是 0 → 0
    assert samples.events.sources.tolist() == [[35, 1156, 2311, 0], [1231, 0, 0, 0]]
    assert samples.events.times.tolist() == [[0, 1, 5, 5], [2, 2, 2, 2]]
    assert samples.events.n_real_events.tolist() == [3, 1]
    assert samples.labels.tolist() == [4, 9]


def test_split_not_written_or_unknown(monkeypatch):
    _fake_split(monkeypatch)
    data = DataConfig(max_events=4, test=SplitSampling(2, 0))
    with pytest.raises(ValueError, match=r"data 節沒寫 val，有寫的是 \['test'\]"):
        load_samples(NETWORK, data, "val")
    with pytest.raises(ValueError, match="split 只收"):
        load_samples(NETWORK, data, "Test")


def test_network_checked_before_reading(monkeypatch):
    calls = _fake_split(monkeypatch)
    with pytest.raises(ValueError, match="輸入形狀"):
        load_samples(_network(input_shape=(2, 17, 17)), DataConfig(max_events=4, val=SplitSampling(2, 0)), "val")
    assert calls == []


# ---------- 4. 真的資料集 ----------

def test_real_dataset_matches_data():
    data = DataConfig(max_events=300, val=SplitSampling(n_samples=4, seed=5))
    samples = load_samples(NETWORK, data, "val")
    expected = load_split("val", 4, 5, 300)
    assert samples.events.times.shape == (4, 300)
    assert np.array_equal(samples.events.times, expected.times)
    assert np.array_equal(samples.events.sources, expected.c * 34 * 34 + expected.y * 34 + expected.x)
    assert np.array_equal(samples.events.n_real_events, expected.n_real_events)
    assert np.array_equal(samples.labels, expected.labels)
