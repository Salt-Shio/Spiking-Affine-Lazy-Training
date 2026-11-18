"""salt/decoders.py：三種解碼、預測。

1. 最後一層配不配：膜電位回歸要不 fire，頻率、群體要會 fire，群體的神經元數要是每組顆數的倍數。
2. 分數：膜電位回歸是最後的 V，頻率是強度總和，群體是每組強度總和的和；前面多幾個維度（一批）照樣算。
3. 類別數。
4. 預測：分數最大的類別，同分取編號小的。
5. 種類名對照表。
"""
import jax.numpy as jnp
import numpy as np
import pytest

from salt.decoders import DECODER_TYPES, MembraneRegression, Population, Rate, predict
from salt.layers.fc import FCConfig


def _fc(neurons=10, fires=True):
    neuron = dict(v_th=1.0, alpha=2.0) if fires else {}
    return FCConfig(neurons=neurons, tau=16.0, fires=fires, init_k=5.0, **neuron).build((4,))


# ---------- 1. 最後一層配不配 ----------

@pytest.mark.parametrize("decoder, last_layer", [
    (MembraneRegression(), _fc(fires=False)),
    (Rate(), _fc(fires=True)),
    (Population(group_size=5), _fc(neurons=50, fires=True)),
    (Population(group_size=1), _fc(neurons=10, fires=True)),
])
def test_check_accepted(decoder, last_layer):
    decoder.check(last_layer, "out")


@pytest.mark.parametrize("decoder, last_layer, message", [
    (MembraneRegression(), _fc(fires=True), "最後一層要不 fire，out 卻會 fire"),
    (Rate(), _fc(fires=False), "頻率解碼加總最後一層的 fire 強度，最後一層要會 fire，out 卻不 fire"),
    (Population(group_size=5), _fc(neurons=50, fires=False), "群體解碼加總最後一層的 fire 強度"),
    (Population(group_size=3), _fc(neurons=10, fires=True), "每 3 顆一組，最後一層 out 的 10 顆分不成整組"),
])
def test_check_rejected(decoder, last_layer, message):
    with pytest.raises(ValueError, match=message):
        decoder.check(last_layer, "out")


@pytest.mark.parametrize("group_size, error", [(0, ValueError), (2.0, TypeError), (True, TypeError)])
def test_group_size(group_size, error):
    with pytest.raises(error, match="group_size"):
        Population(group_size=group_size)


# ---------- 2. 分數 ----------

V_FINAL = jnp.asarray([0.5, -1.0, 2.0, 0.0, 1.5, 3.0])
TOTAL_STRENGTH = jnp.asarray([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])


def test_membrane_regression_scores():
    np.testing.assert_array_equal(MembraneRegression().scores(V_FINAL, TOTAL_STRENGTH), V_FINAL)


def test_rate_scores():
    np.testing.assert_array_equal(Rate().scores(V_FINAL, TOTAL_STRENGTH), TOTAL_STRENGTH)


def test_population_scores():
    """每 3 顆一組：1 + 2 + 3 = 6、4 + 5 + 6 = 15。"""
    np.testing.assert_array_equal(Population(group_size=3).scores(V_FINAL, TOTAL_STRENGTH), [6.0, 15.0])


def test_population_scores_batch():
    """一批 2 筆：第 2 筆的強度總和是第 1 筆的 10 倍。"""
    batch = jnp.stack([TOTAL_STRENGTH, 10 * TOTAL_STRENGTH])
    np.testing.assert_array_equal(Population(group_size=2).scores(jnp.stack([V_FINAL] * 2), batch),
                                  [[3.0, 7.0, 11.0], [30.0, 70.0, 110.0]])


# ---------- 3. 類別數 ----------

@pytest.mark.parametrize("decoder, last_layer, n_classes", [
    (MembraneRegression(), _fc(neurons=10, fires=False), 10),
    (Rate(), _fc(neurons=10), 10),
    (Population(group_size=5), _fc(neurons=50), 10),
])
def test_n_classes(decoder, last_layer, n_classes):
    assert decoder.n_classes(last_layer) == n_classes


# ---------- 4. 預測 ----------

def test_predict_takes_largest():
    assert int(predict(jnp.asarray([0.1, 2.0, -3.0]))) == 1


def test_predict_tie_takes_smaller_index():
    """類別 1、2 同分，取 1。"""
    assert int(predict(jnp.asarray([0.1, 0.5, 0.5]))) == 1


def test_predict_batch():
    predictions = predict(jnp.asarray([[1.0, 1.0], [0.0, 2.0]]))
    assert predictions.dtype == jnp.int32
    assert predictions.tolist() == [0, 1]


# ---------- 5. 種類名對照表 ----------

def test_decoder_types():
    assert DECODER_TYPES == {"membrane_regression": MembraneRegression, "rate": Rate, "population": Population}
