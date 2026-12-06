"""eval 入口：吃要評的模型檔（浮點或量化）跟 eval config，跑一次整批跑，寫出逐筆 csv 跟 log。

    python -m example.eval <模型檔或量化模型檔> <eval config> <輸出位置> --note "這次要驗證什麼"

分兩層：命令列層讀 YAML、轉成 config 物件；函式層 run_eval 吃模型檔路徑、config 物件、輸出位置，做事、寫結果。
評浮點、評量化是同一份 config，模型種類看給的檔：浮點模型用模型檔裡存的 train 用的 chunk_size。
一次執行照時間：config 物件寫成 YAML 再讀回 → 讀模型檔、網路跟資料集對不對得上 → 建結果資料夾、寫出實際跑的
config、執行紀錄，log 也寫進結果資料夾 → 抽樣 → 整批跑 → 寫逐筆 csv、log 印準確率 → 停止寫進 log 檔。
只評估、寫結果：準確率只印在 log（從 csv 算得出來），統計分析由 notebook 讀 csv 做。
"""
import logging
import os
import time

import numpy as np

from example.config import read_config
from example.dataset import check_dataset_match, load_samples
from example.entry import describe_sampling, parse_model_entry_args, reload_config, start_run
from example.eval_config import EvalConfig
from example.eval_metrics import accuracy
from example.results.eval_run import EvalRun, Predictions
from example.results.record import new_record
from example.startup import configure_process
from example.training.monitor import sample_losses
from salt.decoders import predict
from salt.events import InputEvents
from salt.network import NetworkOutput
from salt.run.batches import float_run_batches, int_run_batches
from salt.run.capacity import CapacityHandler
from salt.saving import SavedModel, SavedQuantModel, load_any_model

# 名字寫死，不用 __name__：python -m example.eval 執行時 __name__ 是 "__main__"，不在 log_to 開到 info 的
# salt、example 底下，info 訊息會被丟掉
logger = logging.getLogger("example.eval")


def run_eval(model_path: str | os.PathLike, cfg: EvalConfig, out_dir: str | os.PathLike, note: str) -> None:
    """評 model_path 的模型檔或量化模型檔，結果寫進新的結果資料夾 out_dir。note 是這次要驗證什麼，
    跟 model_path（記成 source）一起寫進執行紀錄。

    建結果資料夾之前的錯誤（config 不合、模型檔不存在或不是存讀寫的檔、網路跟資料集對不上、note 空的、
    抓不到 commit、out_dir 已經存在）直接丟出，不留空資料夾；之後的錯誤先把 traceback 寫進 log 再丟出。
    """
    cfg = reload_config(cfg, EvalConfig)
    saved = load_any_model(model_path)
    network = saved.network
    check_dataset_match(network)
    record = new_record(note, source=model_path)
    with start_run(EvalRun, out_dir, cfg, record, network) as run:
        if isinstance(saved, SavedModel):
            logger.info("模型：浮點；chunk_size 照模型檔（train 用的）：%s",
                        "、".join(f"{name} {value}" for name, value in saved.chunk_sizes.items()))
        else:
            logger.info("模型：量化")
        logger.info("抽樣：%s，每批 %d 筆", describe_sampling(cfg.data, cfg.split), cfg.batch_size)
        samples = load_samples(network, cfg.data, cfg.split)
        started = time.perf_counter()
        scores = _run_scores(saved, samples.events, cfg.batch_size)
        seconds = time.perf_counter() - started
        predictions = Predictions(labels=samples.labels, preds=np.asarray(predict(scores)),
                                  losses=np.asarray(sample_losses(scores, samples.labels)), scores=scores)
        run.write_predictions(predictions)
        logger.info("結束：accuracy %.4f  loss %.4f  跑網路 %.0fs", accuracy(predictions.preds, predictions.labels),
                    float(np.mean(predictions.losses)), seconds)


def _run_scores(saved: SavedModel | SavedQuantModel, events: InputEvents, batch_size: int) -> np.ndarray:
    """整批跑全部樣本，交回 (筆數, 類別數) 的分數。浮點模型用模型檔裡的 chunk_size；量化模型的分數已由 salt
    換回物理尺度。"""
    handler = CapacityHandler(saved.network)
    if isinstance(saved, SavedModel):
        parts = float_run_batches(handler, saved.weights, events, batch_size=batch_size, compute=_scores,
                                  chunk_sizes=saved.chunk_sizes)
    else:
        parts = int_run_batches(handler, saved.params, events, batch_size=batch_size, compute=_scores)
    return np.concatenate(parts)


def _scores(events: InputEvents, output: NetworkOutput):
    """整批跑每批的計算：這批每筆的分數。寫在模組層級：整批跑照函式物件留編譯結果。"""
    return output.scores


def main(argv: list[str] | None = None) -> None:
    """命令列層：讀 eval config、決定輸出位置，交給 run_eval。"""
    configure_process()
    args = parse_model_entry_args(argv, prog="python -m example.eval",
                                  description="評模型檔或量化模型檔，寫出 eval 結果資料夾",
                                  model_help="要評的模型檔或量化模型檔", config_name="eval config")
    run_eval(args.model, read_config(args.config, EvalConfig), args.out_dir, args.note)


if __name__ == "__main__":
    main()
