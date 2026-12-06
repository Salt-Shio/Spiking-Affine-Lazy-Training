# 13. notebooks、viz

**notebook 管什麼**

- 給自己看懂：讀結果畫圖、挑樣本重跑看細節、掃參數幫忙做決定。吃結果資料夾跟資料集（透過 example），跑網路直接呼叫 salt；交出的只有畫面上的圖跟數字，不寫任何檔。
- 別人要依賴的結果（模型檔、量化模型檔、指標 csv、逐筆 csv）只由入口產生：重跑靠結果資料夾的 config 跟執行紀錄（第 11、12 項），notebook 沒有這些，cell 又可以不照順序執行，畫面上的結果對不回當時的程式。同 Cookiecutter Data Science：notebook 用來探索、溝通，要重複執行的放原始碼檔。
- 掃參數選出的規格寫成 config，交給入口跑出正式結果。怎麼掃見下面「掃參數」。
- 第一格放參數（結果資料夾路徑、epoch、取幾筆），路徑直接寫在這格。
- 不被別的程式 import：兩本以上要用同一段程式，就搬進 viz、eval 指標或 example（搬哪裡見下面「viz、共用的統計」）。同 Cookiecutter Data Science：在 notebook 之間複製貼上函式，就是該搬進原始碼檔的訊號。
- 圖只顯示、不存檔，結果資料夾、docs/ 都不存。要放進實驗結果文件、論文的圖，從 notebook 畫面截圖。
  - 代價：改了 notebook 再跑，文件裡的圖不會跟著變，要重截。
- 不 import 入口，理由見下面「掃參數」。
- notebook 照常 commit，輸出（含圖）一起進 git，不用 nbstripout。git 歷史留著每次 commit 時的圖。
  - 代價：程式沒改、只重跑也會產生 diff；某幾個 run 的圖會跟著 notebook 進 git（experiments/ 照樣不進，第 12 項）。
- 跟舊專案不同：
  - 舊的已定「圖只顯示、不存檔」卻沒照做：2 本把 7 張圖存進 train 結果資料夾，檔名只帶 epoch（例 `channel_spike_stats_epoch59.png`），換成 val 的樣本再跑會蓋掉同名的檔。
  - 3 本 import 一支命令列腳本，拿它讀某個 epoch 的權重、重建資料、重跑。

**載入資料、讀結果**（往 example 的箭頭）

- 讀結果：用第 12 項的結果資料夾 class。直接給模型檔路徑時用 salt 的存讀（同 quant、eval）。
- 重建當時的樣本：從結果資料夾的 config 取出抽樣設定（split、筆數、種子、每筆取幾筆事件），交給資料集轉接，抽到的是同一批、同一個順序。

  | 要找的 | 讀哪個 config 的哪一節 |
  |---|---|
  | 訓練時 train 的第 N 筆 | train config 的 `data.train`、`data.max_events` |
  | 訓練時 val 的第 N 筆 | train config 的 `data.val`、`data.max_events` |
  | 量寬度用的第 N 筆 | quant config 的 `data` |
  | eval 逐筆 csv 裡 `sample` 是 N 的那筆 | eval config 的 `data` |

  - notebook 不是入口，讀別的入口的 config 不違反第 9 項「每個入口只讀自己的 config」。
  - 結果資料夾以外的樣本（例如 test 的某幾筆），notebook 自己寫抽樣設定交給資料集轉接。
- 「epoch k 的第 N 批是哪幾筆」：example 的訓練提供一個函式，吃 train config 跟 epoch 編號，交出那個 epoch 每一批是第幾筆；epoch 迴圈跟 notebook 都呼叫它。
  - 理由：notebook 照 `fold_in`（第 10 項）自己再寫一份，seed 怎麼分、epoch 從 0 還是 1 算、尾巴怎麼丟，有一處不同就算出另一個看起來正常的順序，不報錯。
  - epoch 編號跟指標 csv 的 `epoch` 欄、權重快照的檔名一樣，第 1 個 epoch 是 1。
- 代價：之後改了 data 的抽樣或打亂的程式，舊結果資料夾重建出來的會是別的樣本，不報錯（同第 11 項逐筆 csv 不記檔名的代價）。要對回當時，用執行紀錄的 commit。
- 跟舊專案不同：
  - 「重建訓練時第 N 筆」寫在一支命令列腳本裡、只支援 train，notebook import 它。
  - 其他 notebook 各自從 config 快照的平鋪欄位（`train_size`、`seed_train`…）重建資料。
  - 讀權重有 3 個函式。

**跑網路、看軌跡**（往 salt 的箭頭）

- 跟 V 軌跡同一條路（運作過程產生的資訊、第 5 項）：用整批跑（或直接 forward）開記軌跡跑，記軌跡是唯一的開關，chunk_size 固定 1。
- 每一步的時間由 salt 在記軌跡時跟每一步的 V 一起交出（第 2、4 項）。
  - 理由：每一步的 V、整數版每一步的溢位都照佇列的欄排。欄 → 觸發事件 → 時間要知道每個位置收到哪些事件，notebook 自己做等於重寫建佇列；抽輸出本來就在做這個對照。
  - 不用 helper（跑完再傳層跟這層的輸入事件流換算）：傳錯不報錯。例：網路輸入 2×34×34、conv1 輸出 8×17×17 都是 2312 個來源，查 conv2 時誤傳網路輸入，編號都合法、時間全錯。
  - 時間也要 chunk_size 1：一步吃好幾筆事件時，「這一步的時間」沒有單一的值。
  - 代價：時間只在記軌跡時有。整數版不開記軌跡只知道在第幾欄溢位；查時間要開記軌跡，連帶多算每一步的 V。
- 真事件後面補的空欄標成不是真事件，notebook 畫圖、找溢位時排除。怎麼標實作時定。
- 查溢位不另做 helper：notebook 交給整批跑的那段計算挑出溢位那一步的時間，神經元編號用第 2 項的互換換成 (channel, y, x)。只有一本用，寫在那本（見「notebook 管什麼」）。
- 跟舊專案相同：舊的 salt 記軌跡時算每一步的時間（`event_ms`），溢位位置也是開記軌跡重跑後讀它。

**掃參數**

- 訓練超參數（lr、tau、網路大小…）：每組要訓練，走 train 入口，腳本呼叫 `run_train`（第 9 項）。
- 量化規格（權重位元數、f_a、f_V、捨入、粒度、截斷、溢位處理、寬度）：notebook 直接呼叫 salt 的量化轉換跟整批跑，不經過 quant、eval 入口，不留檔（`scores`、`accuracy` 是 notebook 自己寫的）：

  ```python
  handler = CapacityHandler(network)                    # 各組共用：放大過的容量留著
  for bits, f_V in itertools.product([8, 7, 6], [0, 2]):
      specs = ...                                       # 每層規格改 bits、f_V
      params = quantize(network, weights, specs, measure_events, handler=handler, batch_size=16)  # salt：轉換 → 量寬度 → 建量化參數
      parts = int_run_batches(handler, params, val_events, batch_size=16, compute=scores)
      print(bits, f_V, accuracy(np.concatenate(parts), val_labels))
  ```

  - 理由：掃參數是在做決定。舊的一次掃 2×2×3×2×2×2 = 96 組，最後只用一兩組，其他的不需要正式紀錄。每組都要留紀錄時（例如幾組候選要比 test、給 SALT-FPGA），寫腳本呼叫入口函式（第 9 項），執行紀錄的 command 是那支腳本。
  - notebook 不呼叫入口函式（不 import 入口）：呼叫的話每組多一個 quant、一個 eval 結果資料夾（96 組多 192 個）；執行紀錄的 command 是 Jupyter kernel 的啟動指令，看不出是哪本 notebook；「notebook 管什麼」的「不寫任何檔」要開例外。
  - 代價：掃描結果沒有逐組的 config、執行紀錄，只在 notebook 的輸出裡；要每組留紀錄時，迴圈在腳本、圖在 notebook，分兩個檔。
- 選定之後：notebook 把那組的 quant config 物件印成 YAML（第 9 項的物件 → dict），人複製到 configs/quant/，再跑 quant、eval 入口產生正式結果。
  - eval 評 test 不是重跑：掃描用 val 選，test 掃描時不能用（第 11 項）。
  - quant 是真的重算一次（同規格、同樣本，結果逐位元相同），仍交給入口：正式的量化模型檔要帶 config 跟執行紀錄才能重現，notebook 裡那份不知道是在哪個程式狀態算的。例：掃完改了 f_V 那格沒重跑迴圈，標著 f_V 2 的那份其實是舊設定，存成正式檔不報錯。入口算的跟 notebook 算的應該逐位元相同，不同就是兩邊有地方不一致。
  - 同 scikit-learn `GridSearchCV` 預設 `refit=True`（搜完用最好的參數再跑一次）。它們重跑是為了用更多資料；這裡的價值只在可重現跟順便檢查。
  - notebook 裡把每組的量化參數留在 dict、拿前幾名深入看（逐筆比較、查溢位）可以，只是不存成正式檔。
- salt 的量化轉換給一個函式（第 6 項）：quant 入口跟 notebook 都呼叫它。量寬度的步驟（measured 先開 30 位元、fixed 當條件、加 extra_bits）只寫一份；notebook 自己串轉換、量寬度、建量化參數三步，漏一步不報錯，掃出來的跟 quant 入口跑同一組規格時對不上。
- 跟舊專案不同：舊的兩本 notebook 自己組規格、自己分批跑、自己判斷容量出界；其中一本用浮點版記軌跡估寬度，準確率只用 30 筆 val。

**viz、共用的統計**

- 只有一本 notebook 用的程式寫在那本；兩本以上要用同一段時，照種類搬：

  | 哪種程式 | 放哪 |
  |---|---|
  | 畫圖 | viz |
  | 從逐筆結果算統計（準確率、混淆矩陣…） | example 的 eval 指標 |
  | 從 forward 結果縮減（每顆 fire 次數、firing rate） | example 裡 train step 跟 val 共用的那份（第 10 項） |

- viz 只吃陣列跟數字：不讀檔、不呼叫 salt、不 import example。讀結果用結果資料夾的 class（第 12 項），神經元編號換成 (channel, y, x) 用 salt 的互換（第 2 項），notebook 先做好再交給 viz。
  - 理由：換錯會畫出錯的圖卻不報錯的換算都在 salt、example，只有一份；viz 只管怎麼畫，測試用假陣列就好，salt、example 改介面不牽動 viz。
  - 跟舊的規則不同：舊的寫「viz 可以依賴 salt」；舊的軌跡動畫吃 salt 的軌跡物件、自己換算，訓練曲線自己讀 csv。
- matplotlib 只出現在 viz 跟 notebook：salt 只用 jax、numpy；example 的入口不畫圖（第 11 項），也不用。
- 新的 viz 一開始只放中文字型設定（matplotlib 預設字型沒有中文字）：舊的 viz 照「兩本以上」數，只有它符合（4 本 notebook 用）。訓練曲線、channel 網格、軌跡動畫、時間重取樣各只有一本用，寫進那本；第二本要用時再搬進 viz。
  - 代價：舊的軌跡動畫、時間重取樣有測試，寫進 notebook 就沒有測試。畫錯只影響畫面，不影響結果。

