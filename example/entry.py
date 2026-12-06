"""三個入口（train、quant、eval）共用的步驟。

一次執行照時間：config 物件寫成 YAML 再讀回（reload_config）→ 不用跑資料的檢查（各入口自己做）→ 建結果資料夾、
寫出實際跑的 config、執行紀錄，log 開始也寫進結果資料夾、開頭印執行紀錄跟網路形狀表（start_run）→ 做事、寫結果
（各入口自己做）→ 停止寫進 log 檔。quant、eval 的命令列都是 <模型檔> <config> <輸出位置> --note，讀法只寫在
parse_model_entry_args。
"""
import argparse
import contextlib
import logging
import os
from collections.abc import Iterator

from example.config import dump_yaml, from_dict, load_yaml, to_dict
from example.dataset import DataConfig
from example.results.log import log_to
from example.results.record import record_summary
from example.results.run_dir import RunDir
from salt.network import Network

logger = logging.getLogger(__name__)


def reload_config(cfg, config_type: type):
    """config 物件寫成 YAML，再用 config 讀取的同一個轉換讀回來，交回讀回來的物件；入口之後跑讀回來的這份。

    程式碼建的物件也經過同一套檢查（dataclass 建立時不檢查欄位型別），也保證寫出的 config 讀得回同一個物件。
    cfg 不是 config_type 的物件時 raise TypeError；讀回時不合同 example.config.from_dict。
    """
    if not isinstance(cfg, config_type):
        raise TypeError(f"cfg 要是 {config_type.__name__}，拿到 {type(cfg).__name__}")
    return from_dict(load_yaml(dump_yaml(to_dict(cfg))), config_type)


@contextlib.contextmanager
def start_run(run_type: type[RunDir], out_dir: str | os.PathLike, cfg, record: dict,
              network: Network) -> Iterator[RunDir]:
    """建新的結果資料夾 out_dir，寫出實際跑的 config、執行紀錄，交出結果資料夾的物件。with 區塊裡的 log 也寫進
    結果資料夾的 log 檔（見 log_to：出錯時 traceback 寫進 log 再丟出，離開時停止寫進 log 檔），開頭先印執行紀錄
    （不印 diff）跟網路形狀表。

    run_type: TrainRun、QuantRun、EvalRun。呼叫之前要做完不用跑資料的檢查，寫錯不留空資料夾。
    out_dir 已經存在時 raise FileExistsError。
    """
    run = run_type.create(out_dir)
    run.write_config(cfg)
    run.write_record(record)
    with log_to(run.log_path):
        logger.info("執行紀錄：\n%s", record_summary(record))
        logger.info("網路：\n%s", network.summary())
        yield run


def describe_sampling(data: DataConfig, split: str) -> str:
    """給 log 的抽樣設定，例：val 2000 筆（seed 0，每筆取前 2000 筆事件）。"""
    sampling = getattr(data, split)
    return f"{split} {sampling.n_samples} 筆（seed {sampling.seed}，每筆取前 {data.max_events} 筆事件）"


def parse_model_entry_args(argv: list[str] | None, *, prog: str, description: str, model_help: str,
                           config_name: str) -> argparse.Namespace:
    """quant、eval 的命令列 <模型檔> <config> <輸出位置> --note "…"，交回 model、config、out_dir、note。

    argv 是 None 時讀 sys.argv。少給、多給路徑、沒有 --note 時 argparse 印用法、raise SystemExit。
    """
    parser = argparse.ArgumentParser(prog=prog, description=description)
    parser.add_argument("model", metavar="模型檔", help=model_help)
    parser.add_argument("config", metavar=config_name, help=f"{config_name} 的 YAML 檔")
    parser.add_argument("out_dir", metavar="輸出位置", help="新的結果資料夾，已經存在就報錯")
    parser.add_argument("--note", required=True, help="這次要驗證什麼，寫進執行紀錄")
    return parser.parse_args(argv)
