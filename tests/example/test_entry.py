"""example/entry.py：三個入口共用的步驟。

用 eval config 跟 EvalRun 測（共用的步驟不看是哪種結果）：
1. config 寫成 YAML 再讀回：交回相等的物件；型別不對報錯；繞過建立時檢查塞進去的錯誤值讀回時擋下來。
2. 開始一次執行：建資料夾、寫出 config 跟執行紀錄；log 開頭有執行紀錄（不含 diff）跟網路形狀表；
   區塊裡出錯時 traceback 進 log、原樣丟出；資料夾已經存在時報錯、不動原本的檔。
3. 給 log 的抽樣設定文字；quant、eval 的命令列。
"""
import dataclasses

import pytest

from example.dataset import DataConfig, SplitSampling
from example.entry import describe_sampling, parse_model_entry_args, reload_config, start_run
from example.evaluation.eval_config import EvalConfig
from example.evaluation.eval_run import EvalRun
from example.training.train_config import TrainConfig
from salt.decoders import MembraneRegression
from salt.layers.fc import FCConfig
from salt.network import Network

CFG = EvalConfig(data=DataConfig(max_events=300, val=SplitSampling(10, 0)), batch_size=4)
NETWORK = Network((2, 34, 34), [FCConfig(name="out", neurons=10, tau=16.0, fires=False, init_k=5.0)],
                  MembraneRegression())
RECORD = {"note": "共用步驟的測試", "commit": "abc1234", "changed_files": [], "diffs": {"start": "--- a/x\n+++ b/x\n"}}


# ---------- 1. config 寫成 YAML 再讀回 ----------

def test_reload_config():
    assert reload_config(CFG, EvalConfig) == CFG
    with pytest.raises(TypeError, match="cfg 要是 TrainConfig，拿到 EvalConfig"):
        reload_config(CFG, TrainConfig)
    loose = dataclasses.replace(CFG)
    object.__setattr__(loose, "batch_size", 4.0)   # 繞過建立時的檢查塞一個小數
    with pytest.raises(ValueError, match="batch_size 要是整數"):
        reload_config(loose, EvalConfig)


# ---------- 2. 開始一次執行 ----------

def test_start_run_writes_and_logs(tmp_path):
    with start_run(EvalRun, tmp_path / "eval_val", CFG, RECORD, NETWORK) as run:
        assert isinstance(run, EvalRun)
    assert run.config() == CFG
    assert run.record() == RECORD
    log = run.log_path.read_text(encoding="utf-8")
    for text in ("執行紀錄：", "note: 共用步驟的測試", "網路：", "解碼：membrane_regression，10 類"):
        assert text in log
    assert "diffs" not in log


def test_start_run_error_goes_into_log(tmp_path):
    with pytest.raises(RuntimeError, match="做事時出錯"):
        with start_run(EvalRun, tmp_path / "eval_val", CFG, RECORD, NETWORK):
            raise RuntimeError("做事時出錯")
    log = EvalRun(tmp_path / "eval_val").log_path.read_text(encoding="utf-8")
    assert "執行出錯" in log and "RuntimeError: 做事時出錯" in log


def test_start_run_existing_folder(tmp_path):
    with start_run(EvalRun, tmp_path / "eval_val", CFG, RECORD, NETWORK):
        pass
    with pytest.raises(FileExistsError, match="已經存在"):
        with start_run(EvalRun, tmp_path / "eval_val", CFG, {"note": "打錯位置"}, NETWORK):
            pass
    assert EvalRun(tmp_path / "eval_val").record() == RECORD


# ---------- 3. 抽樣設定文字、命令列 ----------

def test_describe_sampling():
    data = DataConfig(max_events=2000, train=SplitSampling(10000, 0), val=SplitSampling(2000, 3))
    assert describe_sampling(data, "val") == "val 2000 筆（seed 3，每筆取前 2000 筆事件）"


def test_parse_model_entry_args(capsys):
    def parse(argv):
        return parse_model_entry_args(argv, prog="python -m example.eval", description="評模型",
                                      model_help="要評的模型檔", config_name="eval config")

    args = parse(["best.npz", "configs/eval/test_all.yaml", "experiments/a/eval_test", "--note", "評 test"])
    assert (args.model, args.config, args.out_dir, args.note) == (
        "best.npz", "configs/eval/test_all.yaml", "experiments/a/eval_test", "評 test")
    with pytest.raises(SystemExit):
        parse(["best.npz", "configs/eval/test_all.yaml", "--note", "少了輸出位置"])
    assert "輸出位置" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        parse(["best.npz", "configs/eval/test_all.yaml", "experiments/a/eval_test"])   # 沒有 --note
    assert "--note" in capsys.readouterr().err
