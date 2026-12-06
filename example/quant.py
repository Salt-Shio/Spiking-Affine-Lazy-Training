"""quant 入口：吃來源的模型檔跟 quant config，把浮點網路換成整數版吃的量化參數，寫出 quant 結果資料夾。

    python -m example.quant <模型檔> <quant config> <輸出位置> --note "這次要驗證什麼"

分兩層：命令列層讀 YAML、轉成 config 物件；函式層 run_quant 吃模型檔路徑、config 物件、輸出位置，做事、寫結果。
腳本要每組都留紀錄時自己建 config 物件，直接呼叫 run_quant。
一次執行照時間：config 物件寫成 YAML 再讀回 → 讀模型檔、layers 的層名跟網路對不對得上、網路跟資料集對不對得上 →
建結果資料夾、寫出實際跑的 config、執行紀錄，log 也寫進結果資料夾 → 有層寫 measured 時抽量寬度用的樣本 →
salt 的 quantize（轉換 → 量寬度 → 建量化參數）→ 存量化模型檔 → 停止寫進 log 檔。驗證、test 都交給 eval。
"""
import logging
import os
from collections.abc import Mapping

import jax

from example.config import read_config
from example.dataset import check_dataset_match, load_samples
from example.entry import describe_sampling, parse_model_entry_args, reload_config, start_run
from example.quantization.quant_config import QuantConfig
from example.quantization.quant_run import QuantRun
from example.results.record import new_record
from example.startup import configure_process
from salt.network import Network
from salt.quant_params import QuantParams
from salt.quantize.quantize import quantize
from salt.run.capacity import CapacityHandler
from salt.saving import load_model

# 名字寫死，不用 __name__：python -m example.quant 執行時 __name__ 是 "__main__"，不在 log_to 開到 info 的
# salt、example 底下，info 訊息會被丟掉
logger = logging.getLogger("example.quant")


def run_quant(model_path: str | os.PathLike, cfg: QuantConfig, out_dir: str | os.PathLike, note: str) -> None:
    """把 model_path 的模型檔照 cfg 量化，結果寫進新的結果資料夾 out_dir。note 是這次要驗證什麼，
    跟 model_path（記成 source）一起寫進執行紀錄。

    建結果資料夾之前的錯誤（config 不合、模型檔不存在或不是模型檔、layers 的層名跟網路對不上、網路跟資料集
    對不上、note 空的、抓不到 commit、out_dir 已經存在）直接丟出，不留空資料夾；之後的錯誤先把 traceback 寫進
    log 再丟出。
    """
    cfg = reload_config(cfg, QuantConfig)
    saved = load_model(model_path)
    network = saved.network
    network.check_layer_keys("layers", cfg.layers)
    if cfg.data is not None:
        check_dataset_match(network)
    record = new_record(note, source=model_path)
    with start_run(QuantRun, out_dir, cfg, record, network) as run:
        params = _quantize(network, saved.weights, cfg)
        run.save_quantized_model(network, params)
        logger.info("量化模型檔：%s", run.quantized_model_path)


def _quantize(network: Network, weights: Mapping[str, jax.Array], cfg: QuantConfig) -> dict[str, QuantParams]:
    """有層寫 measured 時照 data 節抽量寬度用的樣本，交給 salt 的 quantize；全部 fixed 時不讀資料。
    每層寬度表由 salt 印進 log，用哪個 split、幾筆、每批幾筆在這裡印。"""
    if cfg.data is None:
        logger.info("每層的暫存器寬度都直接指定（fixed），不用樣本量")
        return quantize(network, weights, cfg.layers)
    logger.info("量暫存器寬度：%s，每批 %d 筆", describe_sampling(cfg.data, cfg.split), cfg.batch_size)
    samples = load_samples(network, cfg.data, cfg.split)
    return quantize(network, weights, cfg.layers, samples.events, handler=CapacityHandler(network),
                    batch_size=cfg.batch_size)


def main(argv: list[str] | None = None) -> None:
    """命令列層：讀 quant config、決定輸出位置，交給 run_quant。"""
    configure_process()
    args = parse_model_entry_args(argv, prog="python -m example.quant",
                                  description="把浮點模型量化成整數版，寫出 quant 結果資料夾",
                                  model_help="來源的模型檔，例如 train 結果資料夾的 train_weights/best.npz",
                                  config_name="quant config")
    run_quant(args.model, read_config(args.config, QuantConfig), args.out_dir, args.note)


if __name__ == "__main__":
    main()
