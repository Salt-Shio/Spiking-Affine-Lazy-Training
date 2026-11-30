"""執行紀錄：這次用哪個 commit 的程式、有沒有未 commit 的改動、在哪台機器、什麼時候、什麼指令跑的。

入口在建結果資料夾之前產生（抓不到 commit 就報錯，不留空資料夾），建好後由 RunDir.write_record 寫成
<入口名>_record.yaml。未 commit 的改動只看入口會執行到的程式：salt/、example/、data/；configs/ 不看，
實際跑的 config 已經整份在結果資料夾裡。以後多一個入口會執行到的程式資料夾，要加進 WATCHED_DIRS。
"""
import os
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import jax

from example.config import dump_yaml

WATCHED_DIRS = ("salt", "example", "data")
PROJECT_ROOT = Path(__file__).resolve().parents[2]   # example/results/record.py → 專案根目錄


def new_record(note: str, *, source: str | os.PathLike | None = None, root: Path = PROJECT_ROOT) -> dict:
    """一次執行最上層的紀錄，欄位照這個順序：note、commit、changed_files、jax、device、started、command，
    quant、eval 另記 source（來源的模型檔）；diff 放最後的 diffs.start，上面的欄位一眼看完。

    note 不是字串、是空的時 raise ValueError；抓不到 commit 時 raise RuntimeError（見 current_run_info）。
    """
    check_note(note)
    info, diff = current_run_info(root)
    record = {"note": note, **info}
    if source is not None:
        record["source"] = str(source)
    record["diffs"] = {"start": diff}
    return record


def new_resume_entry(note: str, from_epoch: int, *, root: Path = PROJECT_ROOT) -> tuple[dict, str]:
    """train 續練一次記的一筆：from_epoch（從第幾個 epoch 接）、note，加上跟最上層同一組欄位；交回 (那一筆, diff)。
    diff 由 TrainRun.add_resume_record 放進 diffs 的 resume_1、resume_2…。

    note 不是字串、是空的時 raise ValueError；抓不到 commit 時 raise RuntimeError（見 current_run_info）。
    """
    check_note(note)
    info, diff = current_run_info(root)
    return {"from_epoch": from_epoch, "note": note, **info}, diff


def check_note(note: str) -> None:
    """實驗理由必填：不是字串、空字串或只有空白時 raise ValueError。"""
    if not isinstance(note, str) or not note.strip():
        raise ValueError(f"note（這次要驗證什麼）必填，拿到 {note!r}")


def current_run_info(root: Path = PROJECT_ROOT) -> tuple[dict, str]:
    """一筆紀錄共用的欄位跟未 commit 改動的 diff。開始跑、每次續練都用它記一筆。

    欄位：commit、changed_files（git status 列出的檔，含還沒 git add 的新檔）、jax（版本）、device（裝置型號，
    沒有 GPU 時是 cpu）、started（本機時間，到秒）、command（實際的命令列）。
    diff 是 git diff HEAD 的全文：checkout 那個 commit 再套上就能重跑；新檔不在 diff 裡，只在 changed_files。
    diff 原樣保留每一個字元（包括 CRLF 檔的 \\r），只收 UTF-8。
    不在 git repo 裡、沒裝 git、還沒有任何 commit、git 的輸出不是 UTF-8 時 raise RuntimeError。
    """
    info = {
        "commit": _git(root, "rev-parse", "--short", "HEAD").strip(),
        "changed_files": _changed_files(root),
        "jax": jax.__version__,
        "device": jax.devices()[0].device_kind,
        "started": datetime.now().isoformat(timespec="seconds"),
        "command": shlex.join(sys.orig_argv),
    }
    diff = _git(root, "diff", "HEAD", "--no-color", "--no-ext-diff", "--", *WATCHED_DIRS)
    return info, diff


def record_summary(record: dict) -> str:
    """給 log 開頭印的紀錄：整份紀錄去掉 diffs（未 commit 的改動看 changed_files 就知道有哪些檔）。"""
    return dump_yaml({key: value for key, value in record.items() if key != "diffs"})


def _changed_files(root: Path) -> list[str]:
    """git status 列出的檔（含還沒 git add 的新檔），限 WATCHED_DIRS。改名的檔記新的名字。"""
    output = _git(root, "status", "--porcelain", "-z", "--untracked-files=all", "--", *WATCHED_DIRS)
    entries = output.split("\0")
    files = []
    i = 0
    while i < len(entries):
        entry = entries[i]
        i += 1
        if not entry:
            continue
        status, path = entry[:2], entry[3:]
        files.append(path)
        if "R" in status or "C" in status:   # -z 格式下改名、複製的下一格是改名前的名字
            i += 1
    return files


def _git(root: Path, *args: str) -> str:
    """在 root 跑一個 git 指令，交回標準輸出。

    輸出用 bytes 收再照 UTF-8 解碼，不用 text 模式：text 模式會把 \\r\\n 換成 \\n，CRLF 檔的 diff 就套不回去。
    git 找不到、指令失敗、輸出不是 UTF-8 時 raise RuntimeError。
    """
    command = ["git", "-c", "core.quotePath=false", *args]
    try:
        result = subprocess.run(command, cwd=root, capture_output=True, check=True)
    except FileNotFoundError as err:
        raise RuntimeError("找不到 git 指令；執行紀錄要記 commit，抓不到就不跑") from err
    except subprocess.CalledProcessError as err:
        stderr = err.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"抓不到 commit 或改動：{shlex.join(command)} 失敗（{stderr}）；"
                           f"執行紀錄要記 commit，要在有 commit 的 git repo 裡跑") from err
    try:
        return result.stdout.decode("utf-8")
    except UnicodeDecodeError as err:
        raise RuntimeError(f"{shlex.join(command)} 的輸出有不是 UTF-8 的內容（第 {err.start} 個 byte）；"
                           f"執行紀錄是 YAML 文字檔，只記得下 UTF-8 的改動") from err
