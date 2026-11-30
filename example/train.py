"""train 入口：吃 train config，訓練到最後一個 epoch，寫出 train 結果資料夾；中途當掉可以續練。

    python -m example.train <train config> <輸出位置> --note "這次要驗證什麼"
    python -m example.train --resume <train 結果資料夾> --note "為什麼接著練"

分兩層：命令列層讀 YAML、轉成 config 物件；函式層（run_train、resume_train）吃 config 物件跟輸出位置，
做事、寫結果。腳本掃參數時自己建 config 物件，直接呼叫 run_train。
一次執行照時間：config 物件寫成 YAML 再讀回（程式碼建的物件也經過同一套檢查）→ 不用跑資料的檢查 →
建結果資料夾、寫出實際跑的 config、執行紀錄 → log 開始也寫進結果資料夾 → 抽樣、訓練 → 停止寫進 log 檔。
"""
import argparse
import logging
import os

from example.config import dump_yaml, from_dict, load_yaml, read_config, to_dict
from example.dataset import check_dataset_match, load_samples
from example.results.log import log_to
from example.results.record import check_note, new_record, new_resume_entry, record_summary
from example.results.train_run import TrainRun
from example.startup import configure_process
from example.training.loop import train_epochs
from example.training.train_config import TrainConfig

# 名字寫死，不用 __name__：python -m example.train 執行時 __name__ 是 "__main__"，不在 log_to 開到 info 的
# salt、example 底下，執行紀錄、網路形狀表這些 info 訊息會被丟掉
logger = logging.getLogger("example.train")


def run_train(cfg: TrainConfig, out_dir: str | os.PathLike, note: str) -> None:
    """從頭訓練，結果寫進新的結果資料夾 out_dir。note 是這次要驗證什麼，寫進執行紀錄。

    建結果資料夾之前的錯誤（config 不合、網路跟資料集對不上、note 空的、抓不到 commit、out_dir 已經存在）
    直接丟出，不留空資料夾；之後的錯誤先把 traceback 寫進 log 再丟出。
    """
    if not isinstance(cfg, TrainConfig):
        raise TypeError(f"cfg 要是 TrainConfig，拿到 {type(cfg).__name__}")
    cfg = from_dict(load_yaml(dump_yaml(to_dict(cfg))), TrainConfig)
    check_dataset_match(cfg.model)
    record = new_record(note)
    run = TrainRun.create(out_dir)
    run.write_config(cfg)
    run.write_record(record)
    with log_to(run.log_path):
        logger.info("執行紀錄：\n%s", record_summary(record))
        logger.info("網路：\n%s", cfg.model.summary())
        _train(run, cfg, resume=False)


def resume_train(out_dir: str | os.PathLike, note: str) -> None:
    """從結果資料夾 out_dir 的 checkpoint 接著練，config 用資料夾裡那份，不能改。note 是為什麼接著練，
    寫進執行紀錄這一筆續練。

    沒有 checkpoint（第一個 epoch 沒跑完）時 raise FileNotFoundError，要開新的 run；已經跑完時 raise ValueError。
    """
    check_note(note)
    run = TrainRun(out_dir)
    cfg = run.config()
    try:
        completed = run.completed_epochs()
    except FileNotFoundError as err:
        raise FileNotFoundError(f"{run.path} 沒有 checkpoint：第一個 epoch 沒跑完，沒有可以接的，要開新的 run") from err
    if completed >= cfg.train.epochs:
        raise ValueError(f"{run.path} 已經跑完（checkpoint 完成 {completed} 個 epoch，epochs 是 {cfg.train.epochs}），"
                         f"沒有可以接的")
    entry, diff = new_resume_entry(note, completed + 1)
    run.add_resume_record(entry, diff)
    with log_to(run.log_path):
        logger.info("續練：從 epoch %d 接\n%s", completed + 1, dump_yaml(entry))
        logger.info("網路：\n%s", cfg.model.summary())
        _train(run, cfg, resume=True)


def _train(run: TrainRun, cfg: TrainConfig, *, resume: bool) -> None:
    """抽 train、val 的樣本，跑 epoch 迴圈。"""
    train = load_samples(cfg.model, cfg.data, "train")
    val = load_samples(cfg.model, cfg.data, "val")
    train_epochs(run, cfg, train, val, resume=resume)


def main(argv: list[str] | None = None) -> None:
    """命令列層：讀 train config、決定輸出位置，交給 run_train；--resume 時交給 resume_train。"""
    configure_process()
    parser = argparse.ArgumentParser(prog="python -m example.train", description="訓練，寫出 train 結果資料夾")
    parser.add_argument("paths", nargs="*", metavar="路徑", help="<train config> <輸出位置>；續練時不給")
    parser.add_argument("--resume", metavar="結果資料夾", help="從這個 train 結果資料夾的 checkpoint 接著練")
    parser.add_argument("--note", required=True, help="這次要驗證什麼（續練：為什麼接著練），寫進執行紀錄")
    args = parser.parse_args(argv)
    if args.resume is not None:
        if args.paths:
            parser.error(f"--resume 只給結果資料夾，不另外給 config、輸出位置，拿到 {args.paths}")
        resume_train(args.resume, args.note)
    else:
        if len(args.paths) != 2:
            parser.error(f"要給 <train config> <輸出位置> 兩個路徑，拿到 {args.paths}")
        config_path, out_dir = args.paths
        run_train(read_config(config_path, TrainConfig), out_dir, args.note)


if __name__ == "__main__":
    main()
