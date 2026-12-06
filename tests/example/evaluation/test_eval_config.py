"""example/evaluation/eval_config.py：eval config。

1. 讀寫：configs/eval/ 的 test_all.yaml、val_2000.yaml 讀成 EvalConfig；寫出再讀回相等。
2. data 節剛好一個 split，train、val、test 都收；batch_size 必填、範圍。
"""
from pathlib import Path

import pytest

from example.config import dump_yaml, from_dict, load_yaml, read_config, to_dict
from example.dataset import DataConfig, SplitSampling
from example.evaluation.eval_config import EvalConfig

EVAL_CONFIGS = Path(__file__).resolve().parents[3] / "configs" / "eval"


# ---------- 1. 讀寫 ----------

def test_read_eval_configs():
    test_all = read_config(EVAL_CONFIGS / "test_all.yaml", EvalConfig)
    assert test_all == EvalConfig(data=DataConfig(max_events=2000, test=SplitSampling(10000, 0)), batch_size=16)
    assert test_all.split == "test"
    val = read_config(EVAL_CONFIGS / "val_2000.yaml", EvalConfig)
    assert val == EvalConfig(data=DataConfig(max_events=2000, val=SplitSampling(2000, 0)), batch_size=16)


def test_write_then_read_back_equal():
    cfg = EvalConfig(data=DataConfig(max_events=300, train=SplitSampling(20, 4)), batch_size=8)
    assert to_dict(cfg) == {"data": {"max_events": 300, "train": {"n_samples": 20, "seed": 4}}, "batch_size": 8}
    assert from_dict(load_yaml(dump_yaml(to_dict(cfg))), EvalConfig) == cfg


# ---------- 2. 欄位 ----------

@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_any_one_split(split):
    cfg = EvalConfig(data=DataConfig(max_events=2000, **{split: SplitSampling(10, 0)}), batch_size=16)
    assert cfg.split == split


def test_errors():
    with pytest.raises(ValueError, match=r"剛好寫一個 split.*\[\]"):
        EvalConfig(data=DataConfig(max_events=2000), batch_size=16)
    with pytest.raises(ValueError, match=r"剛好寫一個 split.*\['val', 'test'\]"):
        EvalConfig(data=DataConfig(max_events=2000, val=SplitSampling(10, 0), test=SplitSampling(10, 0)),
                   batch_size=16)
    with pytest.raises(ValueError, match="batch_size 要 ≥ 1"):
        EvalConfig(data=DataConfig(max_events=2000, test=SplitSampling(10, 0)), batch_size=0)
    with pytest.raises(ValueError, match="缺必填欄位：batch_size"):
        from_dict({"data": {"max_events": 2000, "test": {"n_samples": 10, "seed": 0}}}, EvalConfig)
