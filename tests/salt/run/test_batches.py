"""salt/run/batches.py：整批跑。

答案：同一份權重，全部樣本當一批，給夠大的容量直接呼叫網路 forward（容量夠大就沒有截掉）。
網路：輸入 2×6×6，conv 3 → conv 4（kernel 3、stride 1、padding 1，都會 fire）→ fc out 3 顆不 fire，膜電位回歸；
8 筆隨機事件。
每批交回的數由測試自己合併：每筆的分數往下接，每顆 fire 幾次、真事件數相加，最後一層 V 的最大最小取最大最小。
1. 交回每一批：一批一個，照批的順序；合併後跟答案逐位元相同。
2. 分批：每批 1 筆、3 筆（最後一批湊不滿）、比筆數多，合併後都跟答案一樣。
3. 容量：從預設容量開始會放大，結果跟答案逐位元相同；放大後的容量留在容量處理，再跑一次不放大、不重新編譯；
   epoch 結束縮小後，縮過的容量放得下剛才的每一批，再跑一次不放大、結果一樣。
4. 整數版：test_network.py 的基準例子，跟直接呼叫整數版一樣。
5. 記軌跡：chunk_sizes 不給；每一步的 V 縮減成跟容量無關的數再交出。
6. 檢查：參數型別、沒有樣本。
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from salt.decoders import MembraneRegression
from salt.events import InputEvents, make_input_events
from salt.layers.conv import ConvConfig
from salt.layers.fc import FCConfig
from salt.network import LayerCapacity, Network
from salt.quant_params import FixedRegister, QuantSpec, make_quant_params
from salt.run.batches import float_run_batches, int_run_batches
from salt.run.capacity import CapacityHandler, max_demands

INPUT_SHAPE = (2, 6, 6)
CHUNK_SIZES = {"conv1": 2, "conv2": 3, "out": 4}
N_SAMPLES = 8
BIG = {"conv1": LayerCapacity(200, 3000, 300), "conv2": LayerCapacity(800, 3000, 300),
       "out": LayerCapacity(1, 1, 0)}   # out 不 fire、沒有佇列容量，三項都不讀


def _network():
    conv = dict(kernel=3, stride=1, padding=1, tau=4.0, fires=True, v_th=0.4, alpha=2.0, init_k=3.0)
    return Network(INPUT_SHAPE, [ConvConfig(channels=3, **conv), ConvConfig(channels=4, **conv),
                                 FCConfig(name="out", neurons=3, tau=4.0, fires=False, init_k=3.0)],
                   MembraneRegression())


NETWORK = _network()
WEIGHTS = NETWORK.init_weights(jax.random.key(1))


def _events(n_samples=N_SAMPLES, length=40, seed=0):
    rng = np.random.default_rng(seed)
    times = np.sort(rng.integers(0, 60, size=(n_samples, length)), axis=1)
    sources = rng.integers(0, int(np.prod(INPUT_SHAPE)), size=(n_samples, length))
    n_real = rng.integers(length // 2, length + 1, size=n_samples)
    return make_input_events(times, sources, n_real, INPUT_SHAPE)


EVENTS = _events()


def _all(events, output):
    """每筆的分數、這批 conv1 每顆 fire 幾次、這批真事件數、這批最後一層每顆最後的 V 的最大最小。"""
    v_final = output.layers["out"].result.v_final
    return {"scores": output.scores,
            "fires": jnp.sum(output.layers["conv1"].result.fired, axis=(0, 2)),
            "n_events": jnp.sum(events.n_real_events),
            "v_max": jnp.max(v_final, axis=0), "v_min": jnp.min(v_final, axis=0)}


def _reference():
    """全部樣本一批、容量夠大，直接呼叫 forward；先確認 BIG 真的放得下。"""
    output = NETWORK.float_forward(WEIGHTS, EVENTS, capacities=BIG, chunk_sizes=CHUNK_SIZES)
    assert CapacityHandler(NETWORK, BIG).update(jax.device_get(max_demands(output)))
    v_final = np.asarray(output.layers["out"].result.v_final)
    return {"scores": np.asarray(output.scores),
            "fires": np.asarray(output.layers["conv1"].result.fired).sum(axis=(0, 2)),
            "n_events": np.asarray(EVENTS.n_real_events).sum(),
            "v_max": v_final.max(axis=0), "v_min": v_final.min(axis=0)}


REFERENCE = _reference()


def _merged(parts):
    """_all 每批交回的數合併成全部樣本的：分數往下接，fire 次數、真事件數相加，V 的最大最小取最大最小。"""
    return {"scores": np.concatenate([part["scores"] for part in parts]),
            "fires": sum(part["fires"] for part in parts),
            "n_events": sum(part["n_events"] for part in parts),
            "v_max": np.max([part["v_max"] for part in parts], axis=0),
            "v_min": np.min([part["v_min"] for part in parts], axis=0)}


def _assert_same(result, expected):
    assert set(result) == set(expected)
    for key in expected:
        assert np.array_equal(result[key], expected[key]), key


def _run(handler=None, *, batch_size=3, compute=_all, events=None, **options):
    return float_run_batches(CapacityHandler(NETWORK) if handler is None else handler, WEIGHTS,
                             EVENTS if events is None else events, batch_size=batch_size, compute=compute,
                             chunk_sizes=options.pop("chunk_sizes", CHUNK_SIZES), **options)


# ---------- 1. 交回每一批 ----------

def test_one_part_per_batch():
    """8 筆每批 3 筆：交回 3 批，分數是 (3, 3)、(3, 3)、(2, 3)；合併後跟答案一樣。"""
    parts = _run(CapacityHandler(NETWORK, BIG))
    assert [part["scores"].shape for part in parts] == [(3, 3), (3, 3), (2, 3)]
    assert all(part["fires"].shape == (3 * 36,) for part in parts)
    _assert_same(_merged(parts), REFERENCE)


def test_single_array():
    """compute 只交一個陣列時，每批就是那個陣列。"""
    parts = _run(compute=lambda events, output: output.scores)
    assert np.array_equal(np.concatenate(parts), REFERENCE["scores"])


# ---------- 2. 分批 ----------

@pytest.mark.parametrize("batch_size", [1, 3, 100])   # 3：8 筆分成 3、3、2；100：只有一批 8 筆
def test_batch_size_does_not_change_results(batch_size):
    _assert_same(_merged(_run(CapacityHandler(NETWORK, BIG), batch_size=batch_size)), REFERENCE)


# ---------- 3. 容量 ----------

def test_grows_from_default_capacity():
    """從每項最小的容量開始：放不下就放大、重跑那一批，交出的值跟容量夠大時逐位元相同。"""
    handler = CapacityHandler(NETWORK)
    _assert_same(_merged(_run(handler)), REFERENCE)
    status = handler.status()
    for name in ("conv1", "conv2"):
        assert status[name].n_grown >= 1
        assert status[name].max_demand.out_spikes > 0
    assert handler.update({name: layer.max_demand for name, layer in status.items()})   # 最大需求都放得下


def test_grown_capacity_is_kept():
    """放大後的容量留在容量處理：同一個 compute、同樣筆數的批再跑一次，不放大、不重新編譯。"""
    traces = []

    def compute(events, output):
        traces.append(None)   # 只在編譯時執行
        return output.scores

    handler = CapacityHandler(NETWORK)
    first = _run(handler, batch_size=4, compute=compute)
    n_traces = len(traces)
    capacities = handler.capacities
    second = _run(handler, batch_size=4, compute=compute)
    assert len(traces) == n_traces
    assert handler.capacities == capacities
    assert np.array_equal(np.concatenate(first), np.concatenate(second))


def test_shrink_then_rerun():
    """從很大的容量開始跑完一輪，epoch 結束時縮小；縮到 ⌈最大需求 × 1.5⌉ 一定放得下剛才的每一批，
    同樣的資料再跑一次不放大，結果跟答案逐位元相同。"""
    handler = CapacityHandler(NETWORK, BIG)
    _assert_same(_merged(_run(handler)), REFERENCE)
    handler.end_epoch()
    shrunk = handler.capacities
    assert shrunk != BIG
    _assert_same(_merged(_run(handler)), REFERENCE)
    assert handler.capacities == shrunk
    assert all(status.n_grown == 0 for status in handler.status().values())


# ---------- 4. 整數版 ----------

INT_INPUT = (1, 3, 3)


def _int_network():
    """test_network.py 的基準例子：conv（kernel 2、stride 1，會 fire）→ fc 2 顆不 fire。"""
    return Network(INT_INPUT, [ConvConfig(channels=1, kernel=2, stride=1, padding=0, tau=2.0, fires=True, v_th=0.5,
                                          alpha=2.0, init_k=1.0),
                               FCConfig(neurons=2, tau=2.0, fires=False, init_k=1.0)], MembraneRegression())


def _quant_params(weight_codes, *, v_th=None, scales, f_V, bits):
    spec = QuantSpec(weight_bits=5, granularity="per_channel", clip_percentile=100.0, f_a=4, f_V=f_V,
                     round_mode="round", overflow_mode="wrap", register=FixedRegister(bits=bits))
    return make_quant_params(spec, register_bits=bits, weight_codes=np.asarray(weight_codes, dtype=np.int32),
                             scales=np.asarray(scales, dtype=np.float32),
                             decay_table=np.asarray([8, 4, 2], dtype=np.int32),
                             v_th=None if v_th is None else np.asarray(v_th, dtype=np.int32))


def test_int():
    """第 0 筆是 test_network.py 整數版的手算例子，分數 [1.0, 0.2]；每批 1 筆從預設容量開始，跟直接呼叫一樣。"""
    network = _int_network()
    params = {"conv1": _quant_params([[6, 2, 3, 8]], v_th=[5], scales=[0.1], f_V=0, bits=8),
              "fc1": _quant_params([[1, 0, 0, 2], [3, 0, 0, 0]], scales=[0.25, 0.1], f_V=1, bits=10)}
    events = make_input_events([[1, 3, 4, 0], [2, 2, 6, 7], [5, 5, 5, 9]], [[0, 4, 8, 0], [4, 3, 1, 5], [8, 7, 4, 0]],
                               [3, 4, 4], INT_INPUT)
    expected = network.int_forward(params, events, capacities={"conv1": LayerCapacity(10, 20, 0),
                                                               "fc1": LayerCapacity(1, 1, 0)}).scores
    handler = CapacityHandler(network)
    parts = int_run_batches(handler, params, events, batch_size=1, compute=lambda events, output: output.scores)
    scores = np.concatenate(parts)
    assert np.array_equal(scores, expected)
    np.testing.assert_allclose(scores[0], [1.0, 0.2], atol=1e-6)
    assert handler.capacities["conv1"].extra_steps == 0   # 整數版不交多掃次數的需求量，一直是起始值


# ---------- 5. 記軌跡 ----------

def test_trace():
    """記軌跡時 chunk_sizes 不給（一律 1）。每一步的 V 的形狀跟著容量變，每批取每顆神經元最大的 V 再交出：
    沒 fire 的步不改 V，多掃的步重複最後的 V，最大值跟容量無關，各批才接得起來。"""
    def max_v(events, output):
        return jnp.max(output.layers["conv1"].result.v_steps, axis=-1)

    expected = NETWORK.float_forward(WEIGHTS, EVENTS, capacities=BIG, chunk_sizes=None, trace=True)
    result = np.concatenate(_run(compute=max_v, chunk_sizes=None, trace=True))
    assert np.array_equal(result, np.max(expected.layers["conv1"].result.v_steps, axis=-1))


def test_trace_rejects_other_chunk_size():
    with pytest.raises(ValueError, match="記軌跡時 chunk_size 要是 1"):
        _run(trace=True)


# ---------- 6. 檢查 ----------

def test_handler_type():
    with pytest.raises(TypeError, match="handler 要是 CapacityHandler，拿到 Network"):
        float_run_batches(NETWORK, WEIGHTS, EVENTS, batch_size=2, compute=_all, chunk_sizes=CHUNK_SIZES)


@pytest.mark.parametrize("events, error, message", [
    (EVENTS.times, TypeError, "events 要是 InputEvents"),
    (InputEvents(times=EVENTS.times[0], sources=EVENTS.sources[0], n_real_events=EVENTS.n_real_events[0]),
     ValueError, r"events 要是全部樣本：時間、來源編號是 \(筆數, 長度\)，拿到形狀 \(40,\)"),
    (make_input_events(np.zeros((0, 4), np.int32), np.zeros((0, 4), np.int32), np.zeros(0, np.int32), INPUT_SHAPE),
     ValueError, "events 沒有樣本"),
])
def test_events(events, error, message):
    with pytest.raises(error, match=message):
        _run(events=events)


@pytest.mark.parametrize("options, error, message", [
    (dict(batch_size=0), ValueError, "batch_size 要 ≥ 1"),
    (dict(batch_size=2.0), TypeError, "batch_size 要是 int"),
    (dict(compute="scores"), TypeError, "compute 要是函式"),
    (dict(trace=1), TypeError, "trace 要是 bool"),
    (dict(chunk_sizes=[2, 3, 4]), TypeError, "chunk_sizes 要是「層名 → 值」的 dict"),
])
def test_options(options, error, message):
    with pytest.raises(error, match=message):
        _run(**options)
