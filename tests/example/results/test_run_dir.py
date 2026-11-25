"""example/results/run_dir.py：結果資料夾共用的部分。

用一個假的入口（entry toy、config 是小的 dataclass）測：
1. 建立、打開：建新的、已經存在報錯、不存在報錯、直接用 RunDir 報錯；檔名帶入口名。
2. config：寫出再讀回相等；型別不對報錯；還沒寫時報找不到檔。
3. 執行紀錄：寫出再讀回相等（含多行的 diff）；整份蓋過去；不留暫存檔。
"""
from dataclasses import dataclass

import pytest

from example.results.run_dir import RunDir


@dataclass(frozen=True)
class _ToyConfig:
    lr: float
    chunk_size: dict[str, int]


class _ToyRun(RunDir):
    entry = "toy"
    config_type = _ToyConfig


# ---------- 1. 建立、打開 ----------

def test_create_and_open(tmp_path):
    run = _ToyRun.create(tmp_path / "experiments" / "run1")   # 上層資料夾不存在時一起建
    assert run.path.is_dir()
    assert run.config_path.name == "toy_config.yaml"
    assert run.record_path.name == "toy_record.yaml"
    assert run.log_path.name == "toy.log"
    assert _ToyRun(tmp_path / "experiments" / "run1").path == run.path


def test_create_existing_folder_fails(tmp_path):
    _ToyRun.create(tmp_path / "run1")
    with pytest.raises(FileExistsError, match="已經存在"):
        _ToyRun.create(tmp_path / "run1")


def test_open_missing_folder_fails(tmp_path):
    with pytest.raises(FileNotFoundError, match="找不到結果資料夾"):
        _ToyRun(tmp_path / "nothing")


def test_base_class_needs_subclass(tmp_path):
    with pytest.raises(TypeError, match="子類別"):
        RunDir(tmp_path)


# ---------- 2. config ----------

def test_config_round_trip(tmp_path):
    run = _ToyRun.create(tmp_path / "run1")
    config = _ToyConfig(lr=5e-3, chunk_size={"conv1": 4, "out": 1024})
    run.write_config(config)
    assert run.config() == config
    assert run.config_path.read_text(encoding="utf-8") == "lr: 0.005\nchunk_size:\n  conv1: 4\n  out: 1024\n"


def test_write_config_of_other_type_fails(tmp_path):
    run = _ToyRun.create(tmp_path / "run1")
    with pytest.raises(TypeError, match="要是 _ToyConfig"):
        run.write_config({"lr": 1.0})


def test_config_not_written_yet(tmp_path):
    run = _ToyRun.create(tmp_path / "run1")
    with pytest.raises(FileNotFoundError, match="沒有 toy_config.yaml"):
        run.config()
    with pytest.raises(FileNotFoundError, match="沒有 toy_record.yaml"):
        run.record()


# ---------- 3. 執行紀錄 ----------

def test_record_round_trip_and_overwrite(tmp_path):
    run = _ToyRun.create(tmp_path / "run1")
    record = {"note": "基準", "commit": "db45172", "changed_files": ["salt/a.py"], "started": "2026-11-10T14:03:21",
              "diffs": {"start": "--- a/salt/a.py\n+++ b/salt/a.py\n-x = 1\n+x = 2\n"}}
    run.write_record(record)
    assert run.record() == record
    assert "started: '2026-11-10T14:03:21'" in run.record_path.read_text(encoding="utf-8")   # 像日期的字串加引號
    resumed = {**record, "resumes": [{"from_epoch": 41, "note": "接著練"}]}
    run.write_record(resumed)
    assert run.record() == resumed
    assert sorted(p.name for p in run.path.iterdir()) == ["toy_record.yaml"]   # 不留暫存檔
