"""example/evaluation/eval_run.py：eval 的結果資料夾。

1. 檔名：eval_ 前綴，逐筆 csv eval_predictions.csv。
2. 逐筆 csv：檔案內容照 sample、label、pred、loss、score_k 排，float32 寫最短的寫法（0.887 不寫成
   0.8870000243186951）；讀回來的 dtype、值完全相同；隨機的 float32（含次正規數、最大值、−0）寫出再讀回逐位元相同；
   類別數不是 10 時照表頭讀；不留暫存檔。
3. 報錯：Predictions 的形狀、dtype；表頭不對、sample 欄不是 0、1、2…；還沒寫時報找不到檔。
"""
import numpy as np
import pytest

from example.evaluation.eval_run import EvalRun, Predictions

PREDICTIONS = Predictions(labels=np.asarray([3, 7], dtype=np.int32), preds=np.asarray([3, 1], dtype=np.int32),
                          losses=np.asarray([0.887, 1.387], dtype=np.float32),
                          scores=np.asarray([[-0.41, 0.12, 0.05], [0.22, 1.48, -0.31]], dtype=np.float32))


def _assert_same(got: Predictions, expected: Predictions):
    for name in ("labels", "preds", "losses", "scores"):
        got_values, expected_values = getattr(got, name), getattr(expected, name)
        assert got_values.dtype == expected_values.dtype, name
        assert got_values.shape == expected_values.shape, name
        np.testing.assert_array_equal(got_values.view(np.uint32) if got_values.dtype == np.float32 else got_values,
                                      expected_values.view(np.uint32) if expected_values.dtype == np.float32
                                      else expected_values, err_msg=name)


# ---------- 1. 檔名 ----------

def test_paths(tmp_path):
    run = EvalRun.create(tmp_path / "eval_test")
    assert run.config_path.name == "eval_config.yaml"
    assert run.record_path.name == "eval_record.yaml"
    assert run.log_path.name == "eval.log"
    assert run.predictions_path == run.path / "eval_predictions.csv"


# ---------- 2. 逐筆 csv ----------

def test_file_contents_and_round_trip(tmp_path):
    run = EvalRun.create(tmp_path / "eval_test")
    run.write_predictions(PREDICTIONS)
    assert run.predictions_path.read_text(encoding="utf-8") == (
        "sample,label,pred,loss,score_0,score_1,score_2\n"
        "0,3,3,0.887,-0.41,0.12,0.05\n"
        "1,7,1,1.387,0.22,1.48,-0.31\n")
    got = EvalRun(run.path).predictions()
    _assert_same(got, PREDICTIONS)
    assert got.scores.shape == (2, 3)   # 3 類：照表頭的 score_ 欄數讀
    assert sorted(p.name for p in run.path.iterdir()) == ["eval_predictions.csv"]   # 不留暫存檔


def test_float32_values_read_back_bit_for_bit(tmp_path):
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2 ** 32, size=20000, dtype=np.uint64).astype(np.uint32)
    values = bits.view(np.float32)
    values = values[np.isfinite(values)]
    special = np.asarray([0.0, -0.0, 0.1, 1 / 3, 1e-45, 1.1754942e-38, 3.4028235e38, -3.4028235e38, 16777217.0,
                          2.0 ** -149, 0.30000001], dtype=np.float32)
    values = np.concatenate([special, values])
    n_classes = 4
    n_samples = len(values) // (n_classes + 1)
    table = values[:n_samples * (n_classes + 1)].reshape(n_samples, n_classes + 1)
    predictions = Predictions(labels=np.arange(n_samples, dtype=np.int32) % 10,
                              preds=(np.arange(n_samples, dtype=np.int32) * 7) % 10,
                              losses=table[:, 0], scores=table[:, 1:])
    run = EvalRun.create(tmp_path / "eval_test")
    run.write_predictions(predictions)
    _assert_same(run.predictions(), predictions)


# ---------- 3. 報錯 ----------

@pytest.mark.parametrize("changes, error, match", [
    (dict(labels=np.asarray([3, 7, 1])), ValueError, "形狀"),
    (dict(scores=np.zeros((2,), dtype=np.float32)), ValueError, "形狀"),
    (dict(scores=np.zeros((2, 0), dtype=np.float32)), ValueError, "形狀"),
    (dict(preds=np.asarray([3.0, 1.0])), TypeError, "preds 要是整數陣列"),
    (dict(losses=np.asarray([1, 2])), TypeError, "losses 要是浮點數陣列"),
])
def test_predictions_checks(changes, error, match):
    fields = dict(labels=PREDICTIONS.labels, preds=PREDICTIONS.preds, losses=PREDICTIONS.losses,
                  scores=PREDICTIONS.scores)
    with pytest.raises(error, match=match):
        Predictions(**{**fields, **changes})


@pytest.mark.parametrize("text, match", [
    ("sample,label,pred,score_0\n0,3,3,0.5\n", "表頭"),
    ("sample,label,pred,loss,score_1,score_0\n0,3,3,0.5,0.1,0.2\n", "表頭"),
    ("sample,label,pred,loss\n0,3,3,0.5\n", "表頭"),
    ("sample,label,pred,loss,score_0\n1,3,3,0.5,0.1\n", "sample 欄要是 0、1、2"),
])
def test_bad_file(tmp_path, text, match):
    run = EvalRun.create(tmp_path / "eval_test")
    run.predictions_path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        run.predictions()


def test_missing_file_and_wrong_type(tmp_path):
    run = EvalRun.create(tmp_path / "eval_test")
    with pytest.raises(FileNotFoundError, match="沒有 eval_predictions.csv"):
        run.predictions()
    with pytest.raises(TypeError, match="predictions 要是 Predictions"):
        run.write_predictions({"labels": [3]})
