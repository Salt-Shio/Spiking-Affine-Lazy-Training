# eval

## eval 指標塊

![eval 指標塊](../實作架構-image/eval_metrics.drawio.svg)

- 對應系統架構.md 第 11 項的「eval 指標」：從逐筆結果算統計。兩處以上共用的才放這裡（系統架構.md 第 13 項「viz、共用的統計」）。
- 靠誰：numpy、jax、optax。
- 對外交出、誰用：
  - `accuracy(preds, labels) → float`：eval 入口結束時印進 log；訓練塊的 epoch 迴圈算 val 準確率。
  - `sample_losses(scores, labels)`：每筆 cross entropy。訓練塊的 train step 取平均當 loss、epoch 迴圈算 val loss，eval 入口算逐筆 loss。訓練要加別的項時加在 train step，不改這裡。
- 檔案：`example/eval_metrics.py`。
- 測試：`tests/example/test_eval_metrics.py`。

## eval 入口塊

![eval 入口塊](../實作架構-image/eval_entry.drawio.svg)

- 對應系統架構.md 第 11 項的「eval 入口」「eval 的輸出」：eval config，評模型檔或量化模型檔，寫逐筆 csv。
- 靠誰：checks 塊的 `check_int`；dataset 塊的 `DataConfig`、`check_dataset_match`、`load_samples`；config 塊的 `read_config`；入口共用塊（全部）；結果資料夾塊的 `RunDir`、`_write_text`、`new_record`；saving 塊的 `load_any_model`、`SavedModel`；run 塊的 `float_run_batches`、`int_run_batches`、`CapacityHandler`；network 塊的 `predict`、`NetworkOutput`；eval 指標塊的 `accuracy`、`sample_losses`。
- 塊裡共用：
  - `_run_scores`：浮點模型用模型檔裡的 chunk_size 跑浮點版整批跑，量化模型跑整數版，交回全部樣本的分數。
  - `_scores`：交給整批跑的每批計算，寫在模組層級，整批跑照函式物件留編譯結果。
- 對外交出、誰用：
  - `EvalConfig`（`data`、`batch_size`；`split`）：config 讀取照 eval config 建；`EvalRun` 讀寫。建立時檢查 data 剛好寫一個 split。
  - `main(argv)`：命令列 `python -m example.eval <模型檔或量化模型檔> <eval config> <輸出位置> --note "…"`。
  - `run_eval(model_path, cfg, out_dir, note)`：命令列層、腳本呼叫。參數順序跟命令列一樣。
  - `EvalRun`：eval 入口建立、寫逐筆 csv。notebook 讀結果。
    - `predictions()`、`write_predictions(predictions)`：`eval_predictions.csv`，欄是 `sample`、`label`、`pred`、`loss`、`score_0`…，類別數照表頭讀。float32 寫成讀回來逐位元相同的最短寫法。
  - `Predictions`（`labels`、`preds`、`losses`、`scores`）：eval 入口組好交給 `write_predictions`，`predictions()` 讀回同一種型別給 notebook。
- 檔案：`example/eval.py`、`example/evaluation/eval_config.py`、`example/evaluation/eval_run.py`。
- 測試：`tests/example/evaluation/test_eval_config.py`、`tests/example/evaluation/test_eval_run.py`。整條接起來在 `tests/example/test_eval.py`。
