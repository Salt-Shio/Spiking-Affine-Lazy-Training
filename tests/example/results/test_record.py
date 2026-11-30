"""example/results/record.py：執行紀錄。

在暫存資料夾建一個 git repo（有 salt/、example/、data/、configs/），改檔、加新檔，看紀錄記了什麼：
1. 沒有改動：commit 對、changed_files 空、diff 空；欄位順序；jax、device、command、started。
2. 有改動：改過的檔、還沒 git add 的新檔、改名的檔記進 changed_files；diff 有改的那幾行；configs/ 不記；
   CRLF 檔的 diff 保留 \\r、寫成紀錄再讀回一樣；diff 不是 UTF-8 時報錯。
3. source、note 必填（續練那一筆也是）、續練一筆的欄位、log 用的摘要；預設看的是專案根目錄。
4. 抓不到 commit：不是 git repo、還沒有 commit。
"""
import re
import shlex
import subprocess
import sys

import jax
import pytest

from example.results.run_dir import RunDir
from example.results.record import (PROJECT_ROOT, WATCHED_DIRS, current_run_info, new_record, new_resume_entry,
                                    record_summary)


class _RecordRun(RunDir):
    entry = "toy"
    config_type = dict


def _git(root, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=root, check=True,
                          capture_output=True, text=True).stdout


@pytest.fixture
def repo(tmp_path):
    for folder in ("salt", "example", "data", "configs"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "a.py").write_text("x = 1\n", encoding="utf-8")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "first")
    return tmp_path


# ---------- 1. 沒有改動 ----------

def test_clean_repo(repo):
    record = new_record("基準", root=repo)
    assert list(record) == ["note", "commit", "changed_files", "jax", "device", "started", "command", "diffs"]
    assert record["note"] == "基準"
    assert record["commit"] == _git(repo, "rev-parse", "--short", "HEAD").strip()
    assert record["changed_files"] == []
    assert record["diffs"] == {"start": ""}
    assert record["jax"] == jax.__version__
    assert record["device"] == jax.devices()[0].device_kind
    assert record["command"] == shlex.join(sys.orig_argv)
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", record["started"])


# ---------- 2. 有改動 ----------

def test_changes_in_watched_folders(repo):
    (repo / "salt" / "a.py").write_text("x = 2\n", encoding="utf-8")         # 改過
    (repo / "example" / "新檔.py").write_text("y = 1\n", encoding="utf-8")    # 還沒 git add 的新檔
    _git(repo, "mv", "data/a.py", "data/b.py")                                # 改名
    (repo / "configs" / "a.py").write_text("x = 3\n", encoding="utf-8")       # configs/ 不記
    info, diff = current_run_info(repo)
    assert sorted(info["changed_files"]) == ["data/b.py", "example/新檔.py", "salt/a.py"]
    assert "-x = 1\n+x = 2\n" in diff
    assert "configs/" not in diff
    assert "新檔" not in diff   # 新檔不在 diff 裡，只在 changed_files


def test_crlf_file_diff_keeps_carriage_return(repo, tmp_path_factory):
    """CRLF 檔的 diff 保留 \\r：寫成紀錄、讀回來還是一樣，才套得回去。"""
    (repo / "salt" / "crlf.py").write_bytes(b"x = 1\r\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "crlf")
    (repo / "salt" / "crlf.py").write_bytes(b"x = 2\r\n")
    record = new_record("CRLF", root=repo)
    assert "-x = 1\r\n+x = 2\r\n" in record["diffs"]["start"]
    run = _RecordRun.create(tmp_path_factory.mktemp("runs") / "run1")
    run.write_record(record)
    assert run.record() == record


def test_non_utf8_diff_raises(repo):
    (repo / "salt" / "latin1.py").write_bytes(b"s = '\xe9'\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "latin1")
    (repo / "salt" / "latin1.py").write_bytes(b"s = '\xe8'\n")
    with pytest.raises(RuntimeError, match="不是 UTF-8"):
        new_record("基準", root=repo)


# ---------- 3. source、note、摘要 ----------

def test_source_comes_before_diffs(repo):
    record = new_record("量化", source="experiments/run/train_weights/best.npz", root=repo)
    assert list(record)[-2:] == ["source", "diffs"]
    assert record["source"] == "experiments/run/train_weights/best.npz"


@pytest.mark.parametrize("note", ["", "   ", None])
def test_note_is_required(repo, note):
    with pytest.raises(ValueError, match="note"):
        new_record(note, root=repo)
    with pytest.raises(ValueError, match="note"):
        new_resume_entry(note, 41, root=repo)


def test_resume_entry(repo):
    (repo / "salt" / "a.py").write_text("x = 2\n", encoding="utf-8")
    entry, diff = new_resume_entry("修了 bug 後接著練", 41, root=repo)
    assert list(entry) == ["from_epoch", "note", "commit", "changed_files", "jax", "device", "started", "command"]
    assert (entry["from_epoch"], entry["note"]) == (41, "修了 bug 後接著練")
    assert entry["changed_files"] == ["salt/a.py"]
    assert "-x = 1\n+x = 2\n" in diff


def test_summary_leaves_out_diffs(repo):
    (repo / "salt" / "a.py").write_text("x = 2\n", encoding="utf-8")
    summary = record_summary(new_record("基準", root=repo))
    assert "changed_files: [salt/a.py]" in summary
    assert "diffs" not in summary and "x = 2" not in summary


def test_project_root_is_repo_root():
    """預設看的是這個專案的根目錄：salt/、example/、data/ 都在它底下。"""
    assert all((PROJECT_ROOT / folder).is_dir() for folder in WATCHED_DIRS)
    assert (PROJECT_ROOT / ".git").exists()


# ---------- 4. 抓不到 commit ----------

def test_not_a_git_repo(tmp_path):
    with pytest.raises(RuntimeError, match="抓不到 commit"):
        new_record("基準", root=tmp_path)


def test_repo_without_commit(tmp_path):
    _git(tmp_path, "init", "-q")
    with pytest.raises(RuntimeError, match="抓不到 commit"):
        new_record("基準", root=tmp_path)
