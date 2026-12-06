# Spiking-Affine-Lazy-Training-refactor

寫給在這個專案工作的 agent，只放這個專案特有、每次都要知道的事。怎麼跟使用者溝通在全域規則跟記憶檔；定案的設計在 `docs/系統架構.md`；什麼時候定了什麼看 `git log`。

## 背景

- SALT-FPGA（`D:\Project\SALT-FPGA`，在 FPGA 上跑 SNN 推論的硬體）的訓練端，**從頭重寫**。library 叫 salt，開發者那一側叫 example（系統架構.md「名字」）。
- 舊專案 `D:\Project\Spiking-Affine-Lazy-Training`（分支 refactor-review，commit db45172）能跑，但分工差、沒人看得懂。演算法照搬思路，分工跟結構不照搬。
- 舊專案的文件只當參考：推導在 `docs/math/`，整數推論規格在 `docs/量化模型推論.md`，決策紀錄在 `docs/問題紀錄.md`。`docs/重構問題分類.md`、`docs/專案重構問題.md` 寫的「已定案」要附根據重新審。
- 舊程式位置：
  - `salt_core/`：`float/`（浮點掃描、替代梯度）、`quant/`（整數掃描、量化轉換、校準）、`connectivity/`（conv、fc 建佇列）、`layers/`、`network.py`、`stream.py`、`capacity.py`、`decoder.py`、`io.py`、`trace.py`、`dormant.py`、`fpga_export.py`
  - `example/`：`train.py`、`training/`、`models/conv_net.py`、`quantize.py`、`quant_run.py`、`eval_test.py`、`utils.py`、`checkpoint.py`、`metrics_log.py`、`dormant.py`、`replay_epoch.py`、`notebooks/`
  - `data/src/nmnist.py`、`viz/`、`configs/`

## 執行環境

- WSL Ubuntu-22.04 的 conda 環境 `jax`（`/home/salt/miniconda3/envs/jax`），跟舊專案共用。
- 用 WSL 只是因為 JAX 要。WSL 讀寫 D 槽很慢（大量小檔尤其明顯），不需要 JAX 的事（例如大量複製檔案）交給 Windows 原生做。真的不行，使用者會換到 Linux 機器。
- 兩個專案都不 pip install，各自從根目錄執行，`data`、`example`、`viz` 才不會撞名。
- 從 Bash 工具呼叫要加 `MSYS_NO_PATHCONV=1`：`MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash -lc "cd /mnt/d/Project/Spiking-Affine-Lazy-Training-refactor && ~/miniconda3/envs/jax/bin/python -m pytest"`

## 規則

- 系統架構一項一個檔，放在 `docs/系統架構/`；`docs/系統架構.md` 是索引（每項一行加連結）。照圖的結構，一個框一個框寫負責什麼、吃什麼、回傳什麼。使用者說可以才改。
- 圖在 `docs/系統架構-image/`，用 draw.io 畫（匯出方式見記憶檔），改了 `.drawio` 一定重新匯出 `.drawio.svg`。細節深淺以 `salt.drawio` 為準：一張總圖展開到看得出怎麼接，不拆小圖。
- 講設計用圖上的框名，不用舊專案的檔案路徑；談到 config 一定附 YAML 例子。
- 照圖的結構走，不照自己挑的問題清單跳著談；岔出的問題放到它所屬的那一項。
- 分工照三個問題判斷：做錯會不會不報錯但結果錯？會 → salt。是實驗的選擇？是 → example 或 config。兩者都不是、只是重複苦工 → salt 給可選的 helper。

## 實作

- **新專案的程式不准帶舊專案的觀念，一點都不行。** 名字、參數、常數、註解、docstring、測試，只照系統架構.md 寫它在新專案裡是什麼、做什麼；不用 `old`、「舊」、「照舊專案」來命名或說明，不寫「舊專案哪個檔」當出處。舊專案只是讀演算法思路的地方，跟它的差別只寫在系統架構.md 的「跟舊專案不同」。
  - 犯過：切 Val/ 的函式取名 `old_train_val`、參數 `old_root`、常數 `_OLD_VAL_SPLIT_SEED`、註解寫「照舊專案的切法」。這種東西每步留一點，新專案就變成要靠舊專案才看得懂的爛程式，重構白做。
- 順序在 `docs/TODO.md`。
- 程式碼分塊做：每做好一塊，在 `docs/實作架構/` 它所屬功能的檔裡加這一塊的圖（`docs/實作架構-image/`，draw.io）跟幾行說明：對應系統架構.md 哪個框、靠誰、誰用、對外交出什麼、測試在哪；`docs/實作架構.md` 索引那一行補上塊名。小塊各自做好、測好，再組成大塊，一路組到 salt，再接到 example、SALT-FPGA。
  - 新塊加進它所屬功能鏈的檔；三個入口都靠它的放入口共用；對不上任何一個檔，先問使用者，不自己開新檔。
  - 圖只畫有哪些塊、怎麼接、對外交出什麼、靠誰；每個框只寫名字加一句很短的「做什麼」。「怎麼算」在程式，「為什麼」在系統架構.md。判斷方法：只改實作、不改結構時要跟著改的字，就不該在圖上。範本是 data 塊。
- 測試跟著程式寫：每一步寫完一塊程式，同一步補它的測試；要測什麼，在那一步談介面時一起談。
  - 不事先從舊專案產生答案檔：答案長什麼樣要看新函式吃什麼、交什麼，程式還沒寫就定不出來；新舊故意不同的地方（抽樣順序、loss 算的順序、firing rate 算法、寬度改用整數版量）舊專案也沒有對應的答案。
  - 答案用小到能手算的輸入，照系統架構.md 的規則算，例如第 6 項衰減表、門檻的例子。系統架構.md 點名要寫測試保證的（第 5、9、14 項），做到那一步就寫。
  - 舊專案的測試只當出題參考（測了哪些情況），不照搬。要不要拿舊程式的輸出來比，到那一步看新的東西再決定，比的東西照新的介面當場產生，例如第 8 項切出 Val/ 後跟舊專案的切法逐檔比。
  - 手算的例子碰不到只有真實資料才有的情況，最後靠整條路接起來，看訓練準確率有沒有回到舊專案 val 92.75% 附近。

## 談過被否決、不要再提

- 用資料夾表達 config 之間的關係（照實驗分、一份 train config 一個資料夾）。
- 從分類切入談運作過程產生的資訊（照誰用分、照大小留多久分）。
- eval 的 csv 記檔名；eval 做溢位分析、統計分析、另存指標檔。
- notebook 的圖存檔；notebook commit 前用 nbstripout 拿掉輸出。
- 掃量化規格時 notebook 呼叫入口函式；把 notebook 算的量化參數存成正式檔。
- 暫時不談：chunk_size > 1 時的膜電位有沒有參考價值。

## 之後要處理、還沒排進任何地方的事

- 備份打包工具要不要沿用舊專案的 `tools/pack_snapshot.py`（experiments/ 不進 git）。
- plif-fc-check 分支（worktree `D:\Project\Spiking-Affine-Lazy-Training-plif`）當成一種新的層加進來。
- 舊專案 `experiments/` 裡的結果怎麼處理。
- GPU determinism flag 預設沒開，同一個種子重跑有浮點等級的分岔。
- 硬體還沒正式訂同一毫秒事件的先後約定。
- 輸出層的預測怎麼跟硬體一致：salt 整數版的預測是「暫存器值 × 2^(−f_V) × 每顆的縮放倍率 s_i」（float32）取最大。SALT-FPGA 乘 s_i、argmax 的模組還沒設計：放 FPGA 還是 PS、輸出層要不要改 per_tensor 都還沒定（SALT-FPGA `docs/SNN/Todo/csnn_pl_implementation_todo.md`）。per_tensor（直接比暫存器）、或放在 PS 用 float32 算時對得上；per_channel 放在 FPGA、s_i 換成定點整數乘時，salt 要照硬體的定點格式算（例如規格多一個 s_i 的位元數），分數很接近時預測才會一致。
- 舊 notebook 直接 `from example.utils import ...`，但舊專案沒安裝，查不到怎麼找到套件；新專案不安裝時 notebook 怎麼 import 要解決。
