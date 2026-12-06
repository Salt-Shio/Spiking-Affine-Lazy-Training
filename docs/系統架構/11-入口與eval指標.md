# 11. 三個入口、eval 指標

**三個入口共通**

- 分兩層：命令列層讀 YAML、轉成 config 物件、決定輸出位置；函式層吃 config 物件跟輸出位置，做事、寫結果。腳本掃參數時自己建 config 物件（讀範本再改，或直接建），直接呼叫函式。

  ```python
  def run_train(cfg: TrainConfig, out_dir: Path, note: str) -> None: ...   # 名字是暫名；note 是實驗理由（第 12 項）
  ```

  - 輸入只有一種：config 物件，不管它從 YAML 還是程式碼來。輸出位置一定要給，函式不管名字、放哪。
  - 輸入輸出解耦：結果資料夾裡的 config 由物件寫出，不複製輸入的檔。同 YOLO（`args.yaml` 從參數物件寫出，輸出位置是 `project`、`name` 參數）、Lightning（`SaveConfigCallback` 寫出解析後的設定，輸出位置是 `default_root_dir`）。
  - 代價：「物件 → YAML」跟來回轉換的測試要自己寫；結果資料夾的 config 跟 configs/ 的檔不會逐字相同（註解、寫法、數字格式），比較時比內容。
  - 跟舊專案不同：舊的入口函式吃讀好的 dict，train 還要呼叫的人先建好資料夾、讀好資料。
- 命令列直接給輸出位置，跟函式的參數一對一，不另外定取名規則：

  ```
  train <train config> <輸出位置> --note "…"
  quant <模型檔> <quant config> <輸出位置> --note "…"
  eval  <模型檔> <eval config> <輸出位置> --note "…"
  ```

  - 輸出位置已經存在就報錯，打錯不會蓋掉別的結果。續練是 `train --resume <train 結果資料夾> --note "…"`，不用另外給。
  - quant、eval 的結果放在 train 結果底下是慣例，程式不管；從哪個模型來記在執行紀錄的 `source`。
- 一次執行照時間：
  1. process 開頭：啟動設定（目前是 `XLA_PYTHON_CLIENT_PREALLOCATE=false`、輸出逐行刷新）寫在一處，命令列層跟腳本開頭都呼叫它。JAX 第一個運算時就照設定佔 GPU 記憶體，放進函式的話，腳本先跑過 JAX 運算就沒效；漏了不會算錯，只影響記憶體。舊的三支各寫一份，只有 train 有逐行刷新。
  2. 函式開頭：把 config 物件寫成 YAML，再用 config 讀取的同一個轉換讀回來，之後跑讀回來的物件。程式碼建的物件也經過同一套檢查（dataclass 建立時不檢查型別），也保證寫出的 config 讀得回同一個物件。
  3. 先檢查再建結果資料夾：跨欄位檢查、讀模型檔、層名對不對得上，這些不用跑資料的檢查都在建資料夾之前做完，寫錯不留空資料夾。舊的 train 先建資料夾才檢查 key。
  4. 建結果資料夾（呼叫的人給的位置），寫出實際跑的 config（第 2 步那份 YAML）、執行紀錄，然後開始把 log 也寫進結果資料夾的 log 檔（終端機照常印）。
  5. 做事、寫結果：只寫資料、不產生圖，圖由 notebook 讀結果資料夾畫（第 13 項）。舊的另有一支腳本把混淆矩陣存成 png 放進結果資料夾。
  6. 結束：停止寫進這個 log 檔。Python 的 log 設定整個程式只有一份，不停的話，腳本連跑兩次 eval 時，第二次的 log 會同時寫進兩次的 log 檔。
     - 出錯時：函式接住，把 traceback 寫進 log 檔、停止寫進 log 檔，再原樣丟出。腳本連跑時要不要接住、繼續下一個，由腳本決定。
     - 建結果資料夾之前的錯誤（例如 config 寫錯）還沒有 log 檔，直接丟出。
- 輸出的共通規則：
  - 每個入口都寫實際跑的 config（重跑的輸入，第 9 項）、執行紀錄、log；各入口另外寫的見下面各自的「輸出」。
  - 終端機輸出就是 log：印到終端機的都進 log，不另外 print。舊的 example 有 26 處 print，終端機輸出沒存檔。
  - 給程式讀的數字放檔案，程式不從 log 讀數字：log 是文字、中間夾著事件，從裡面挖數字很脆弱。
    - train：每個 epoch 一個數 → 指標 csv，每個 epoch 一列。
    - eval：每筆樣本一個值 → 逐筆 csv，每筆一列。
    - quant 沒有這種數，沒有 csv。
    - 其他（只出現一次的資訊、不定時的事件、文字）→ log。log 可以重複印給人看的摘要（train 每個 epoch 一行、eval 結束的準確率），數字的來源仍是 csv。
  - 執行紀錄單獨存一個 YAML 檔，log 開頭也印一份給人看：
    - 有程式要讀的東西（commit），照「程式不從 log 讀」單獨存。同 W&B 把 `output.log`（終端機輸出）跟 `wandb-metadata.json`（git commit、指令、開始時間）分開存。
    - 用 YAML 跟 config 同一套讀寫。PyYAML 照 YAML 1.1 會把像日期、數字的字串轉型，只由程式用 `safe_dump` 寫入（會自動加引號）避開。同 MLflow 每個 run 的 `meta.yaml`、YOLO `args.yaml`。
    - 建好結果資料夾後寫一次；train 續練時讀回來、加一筆、整份寫回。先寫到暫存檔再改名蓋過去，寫到一半當掉不會留下壞掉的檔。
    - 各入口的例子見下面；三個入口共用的欄位在第 12 項定。
- 到第 12 項處理：各檔的檔名、實驗理由放哪（第 9 項）、log 的等級。

**train 入口**

- 吃 train config 物件、輸出位置，跑第 10 項的訓練，寫出 train 結果。
- 續練用另一個函式 `resume_train(out_dir, note)`（暫名），config 從結果資料夾讀，不吃新的 config；命令列是 `train --resume <結果資料夾> --note "…"`（note 必填，寫進那一筆續練紀錄，第 12 項）。
  - 理由：續練只需要結果資料夾，config、checkpoint 都在裡面，另外傳 config 只是多一個要比對的東西。開新的 run 時輸出位置已存在照樣報錯，位置打錯不會默默接到別的 run 上。
  - 同 Lightning `trainer.fit(model, ckpt_path=...)`、YOLO `YOLO("last.pt").train(resume=True)`：都要明說續練。
  - 不違反「輸入一律是 config 物件」：續練不是新的一次設定，是把同一次接下去。
  - 代價：續練不能改設定。想多練幾個 epoch 要開新的 run 從頭練：改 epochs 會改餘弦的總步數，接出來的結果跟任何一次沒中斷的訓練都不同。Lightning 允許續練時改 `max_epochs`、YOLO 允許換 `data=`，這裡不開放。
- 續練照時間：
  1. 開始前檢查，只看 checkpoint（第 10 項）：
     - 沒有 checkpoint（第一個 epoch 沒跑完就當掉）就報錯，要開新的 run。舊的默默在同一個資料夾從頭練，兩次開頭的紀錄混在一起。
     - 完成的 epoch 數等於 epochs 就報錯，已經跑完。舊的看 final 在不在，「跑完沒」有兩個來源，中途當掉時會對不上。
  2. 在執行紀錄記一筆：從第幾個 epoch 接、commit、時間。commit 可能跟開始時不同，要記才查得到。同舊的；格式在第 12 項。
  3. 從 checkpoint 接著練：帶回哪些東西、csv 怎麼接，第 10 項已定。

**train 的輸出**

- 出口：共通的三樣，加上指標 csv、模型檔（權重快照、best、final）、checkpoint。
- 照時間：

  | 什麼時候 | 輸出 | 內容 | 誰讀 |
  |---|---|---|---|
  | 開始 | 實際跑的 config | 由 config 物件寫出的 YAML | 人、續練、notebook |
  | 開始 | 執行紀錄 | commit、開始時間、怎麼被叫起來的；每次續練加一筆 | 人、程式（比較 run、quant 跟 eval 記來源） |
  | 開始 | log | 執行紀錄的內容、網路形狀表、train 跟 val 的筆數、每個 epoch 幾批、丟掉幾筆 | 人 |
  | 續練開始 | log | 從第幾個 epoch 接 | 人 |
  | 每個 epoch 結束 ① | 指標 csv 加一列 | 見下面 | 人、notebook |
  | 每個 epoch 結束 ② | 權重快照（每 N 個 epoch） | 模型檔 | quant、eval、notebook |
  | 每個 epoch 結束 ③ | best（換了才寫） | 模型檔 | quant、eval |
  | 每個 epoch 結束 ④ | final（只有最後一個 epoch） | 模型檔 | quant、eval |
  | 每個 epoch 結束 ⑤ | checkpoint（蓋掉舊的） | 權重、optimizer 狀態、完成到第幾個 epoch、best、容量 | 續練 |
  | 每個 epoch 結束 | log 一行 | loss、val_loss、val_accuracy、是不是 best、秒數 | 人 |
  | 容量變動時 | log | 容量放大、縮小（salt 印的） | 人 |
  | 結束 | log | best 是哪個 epoch、準確率 | 人 |
  | 出錯時 | log | 警告、traceback | 人 |

- 指標 csv 每列（現行網路）：`epoch`、`time`、`lr`；`loss`、`val_loss`、`val_accuracy`；會 fire 的層各 4 欄 `firing_rate`、`dormant_frac`、`val_firing_rate`、`val_dormant_frac`；每層 `grad_norm`（第 10 項）。csv 是唯一完整、給程式讀的地方，notebook 畫曲線只讀 csv。
  - 欄位從左到右：先 `epoch`、`time`、`lr`，再放不分層的指標，然後照層的順序一層一組；每一組裡 train 的指標照字母排，接著 val 的照字母排。例：`epoch, time, lr, loss, val_accuracy, val_loss, conv1/dormant_frac, conv1/firing_rate, conv1/grad_norm, conv1/val_dormant_frac, conv1/val_firing_rate, conv2/…, out/grad_norm`。
  - 用規則排、不寫死一張欄位順序表：train step 交出的 metrics 經過 JAX 編譯後指標名會照字母重新排序，train step 裡寫的順序留不住；寫死順序表的話，train step 多記一個數還要改表，違反「多記一個數只要 train step 加一行」。順序只影響人打開檔案時看到的排列，notebook 照欄名讀。
- log 每個 epoch 那一行是 csv 的摘要，只給人看進度：
  - 允許重複：終端機就是 log，拿掉每個 epoch 那一行，訓練中就看不到進度。同 Keras（`fit` 每個 epoch 印一行指標，`CSVLogger` 把同樣的指標寫進 csv）、YOLO（每個 epoch 印進度，同時寫 `results.csv`）。
  - 「是不是 best」只在 log：csv 不另記，從 val_accuracy 算得出來。結束摘要的數字也從 csv 算得出來。
- 不存每顆神經元的 fire 次數：性質跟膜電位軌跡一樣，是完整的 forward 細節；有 firing rate、dormant 就差不多知道 fire 狀況。
- 執行紀錄（欄位名是暫名，格式見第 12 項「執行紀錄」）：

  ```yaml
  note: 基準：現行網路、train 10000 筆
  commit: db45172
  changed_files: []
  started: '2026-11-10T14:03:21'
  command: python -m example.train configs/train/scale_10k.yaml experiments/scale_10k
  resumes:
    - from_epoch: 41
      note: 修了 csv 寫入的 bug 後接著練
      commit: 5ff9199
      changed_files: []
      started: '2026-11-11T09:12:05'
      command: python -m example.train --resume experiments/scale_10k --note "修了 csv 寫入的 bug 後接著練"
  diffs:
    start: ''
    resume_1: ''
  ```

**quant 入口**

- 吃 quant config 物件、來源的模型檔、輸出位置，產生量化模型檔。驗證、test 都交給 eval。
  - 模型檔由命令列給（`quant <模型檔> <quant config> <輸出位置>`），config 不寫用哪個模型，同一份 quant config 可以量化任何模型（第 9 項）。
- quant config（`layers` 每層規格的欄位照第 6 項，`data` 的寫法同第 9 項 train config 的 data 節）：

  ```yaml
  data:                     # 量寬度用的樣本；data、batch_size 有層的暫存器寬度寫 measured 才要
    max_events: 2000
    val: {n_samples: 2000, seed: 0}
  batch_size: 16
  layers:
    conv1: {weight_bits: 7, granularity: per_channel, clip_percentile: 100.0, f_a: 6, f_V: 0, round_mode: round, overflow_mode: wrap, register: {type: measured, extra_bits: 0}}
    conv2: {weight_bits: 7, granularity: per_channel, clip_percentile: 100.0, f_a: 6, f_V: 0, round_mode: round, overflow_mode: wrap, register: {type: measured, extra_bits: 0}}
    out:   {weight_bits: 7, granularity: per_channel, clip_percentile: 100.0, f_a: 6, f_V: 0, round_mode: round, overflow_mode: saturate, register: {type: fixed, bits: 9}}
  ```

- 一次執行照時間（第 4 ~ 6 步是 salt 量化轉換的同一個函式在做：quant 入口照 `data` 抽好樣本，連同模型、每層規格交給它，收回量化參數；notebook 掃參數也呼叫它，第 6、13 項）：
  1. 讀命令列給的模型檔，不存在就報錯。舊的 config 寫死來源 run，再寫 `best`、`final` 或直接寫數字選權重。
  2. 檢查（建結果資料夾之前）：
     - `layers` 的層名跟網路的層一模一樣，少寫、多寫都報錯；每層規格寫完整（第 9 項）。
     - 有層寫 `measured` 就一定要有 `data`、`batch_size`；全部 `fixed` 時寫了任何一個就報錯（同第 2 項不 fire 的層寫 v_th 報錯）。
     - `data` 只能寫一個 split，而且只收 train、val，寫 test 報錯：test 留給最後評估，拿它決定暫存器寬度等於讓 test 影響模型。同舊的。
     - fixed 的寬度超過 30 位元就報錯（建規格時就檢查，同 measured 的上限，第 6 項）。
  3. 建結果資料夾、寫出 config、執行紀錄。
  4. 轉換（不用跑資料，第 6 項）：吃每層的浮點權重、層設定、規格，交出每層的權重碼、每個 channel 的縮放倍率 s、衰減表、門檻，這時還沒有暫存器寬度。
     - 權重 → 整數碼加 s：用 weight_bits、granularity、clip_percentile。per_channel 時每個輸出 channel 各一個 s、一個門檻，per_tensor 整層共用。
     - 衰減 → 查表：用 f_a。
     - 門檻 → 整數：用 f_V 跟這個 channel 的 s，只換會 fire 的層，看層設定（第 2 項）；解碼方式不限（第 4 項）。舊的強制最後一層不 fire、只支援膜電位回歸。
  5. 量暫存器寬度（有 measured 層才做，第 6 項）：吃第 4 步的結果、`data` 抽的樣本、每層的 register 寫法，交出每層寬度。
     - 先用第 6 步的建立函式建一份暫時的量化參數：measured 的層開 30 位元，fixed 的層照它的寬度跟溢位處理（它是條件）。
     - quant 入口先照 `data` 寫的那個 split 用它的 `seed` 抽 `n_samples` 筆、每筆取前 `max_events` 筆事件（資料集轉接，第 8 項），交給 salt；salt 用整批跑每批 `batch_size` 筆跑一次整數版；每批記每層 V 寫回之前的最大、最小值，批跟批之間取最大、最小合併。
     - measured 的層換成裝得下的位數再加 extra_bits，例：最大 1100、最小 −300 → 12 位元（−2048 ~ 2047）。超過 30 位元報錯。
     - fixed 的層溢位不報錯（第 6 項），最大、最小值一起印在 log。
     - `data`、`batch_size` 只在有 measured 層時寫：只有量寬度時才讀資料，全部 `fixed` 時 quant config 沒有資料相關的欄位。
     - `batch_size` 只影響速度、記憶體，不影響結果（第 5 項）。quant 不讀 train config（第 9 項），不能像 val 那樣沿用 train 的 batch_size。整數版用不到 chunk_size。同 Keras `evaluate(batch_size=...)`、YOLO val 的 `batch`。
     - 抽樣跟 train config 的 data 節無關：要跟訓練時的 val 同一批，就寫一樣的 n_samples、seed。舊的 seed 照來源 run、筆數不能超過來源 run 的 val_size。
  6. 建量化參數：吃第 4 步的結果、第 5 步的寬度、規格裡的 round_mode 跟 overflow_mode，經唯一的建立函式每層建一份（第 6 項）。
     - 檢查整數碼不超出位元數（例：bits 7 時絕對值 ≤ 63）。
     - 檢查門檻放得進暫存器（例：門檻 40、寬度 6 位元上限 31，報錯）；fixed 寫太窄，或 measured 的層有 channel 在量的樣本裡沒 fire 到門檻，才會發生：寬度一層一個，看的是全層寫回之前的最大值，沒 fire 的 channel 門檻可能比它大。
  7. 存量化模型檔，裡面有整份規格跟最後用的寬度（第 6 項）。

**quant 的輸出**

- 出口：共通的三樣，加上量化模型檔。沒有 csv（沒有「每個 epoch 一個數」或「每筆一個值」）；沒有 checkpoint（量寬度只跑一次，當掉就重跑）。
- 照時間：

  | 什麼時候 | 輸出 | 內容 | 誰讀 |
  |---|---|---|---|
  | 開始 | 實際跑的 config | 由 config 物件寫出的 YAML | 人、重跑 |
  | 開始 | 執行紀錄 | commit、開始時間、指令、來源模型檔 | 人、程式 |
  | 開始 | log | 執行紀錄的內容、網路形狀表 | 人 |
  | 量寬度時 | log | 用哪個 split、幾筆、每批幾筆 | 人 |
  | 量寬度時 | log | 容量放大（salt 印的） | 人 |
  | 量寬度結束 | log | 每層寬度表 | 人 |
  | 結束 | 量化模型檔 | 網路、量化參數（含整份規格、每層最後的寬度）、解碼方式 | eval、notebook、SALT-FPGA |
  | 出錯時 | log | traceback | 人 |

- 每層寬度表（數字示意）：

  ```
  量暫存器寬度：val 2000 筆（seed 0），每批 16 筆
    層     寫法                  最小    最大   裝得下要幾位  最後寬度
    conv1  measured，extra 0     -300   1100   12           12
    conv2  measured，extra 1     -850   2400   13           14
    out    fixed 9，saturate     -412    380   10            9   溢位 37 筆
  ```

  - 只給人看，放 log。程式要讀的每層最後寬度已經在量化模型檔裡；量到的位數 = 最後寬度 − extra_bits，算得出來。
  - fixed 的層也列最大、最小值跟裝得下要幾位，下次選寬度可以參考（第 6 項）。
- 執行紀錄（欄位名是暫名，格式見第 12 項「執行紀錄」）：

  ```yaml
  note: 7 位元權重、f_a 6 的準確率掉多少
  commit: db45172
  changed_files: []
  started: '2026-11-12T10:20:00'
  command: python -m example.quant experiments/scale_10k/train_weights/best.npz configs/quant/b7_fa6_fv0.yaml experiments/scale_10k/quant_b7
  source: experiments/scale_10k/train_weights/best.npz    # 來源模型檔
  diffs:
    start: ''
  ```

  - `source` 單獨記：用腳本呼叫函式時，`command` 只是腳本路徑，看不出來源。
  - 不記「實際是第幾個 epoch」，也不限制 train 要先跑完；想知道 best 是哪個 epoch，看 train 的 csv 或 log。模型檔不記 epoch（第 7 項：只放跑模型需要的東西）。
- 不產生：準確率、逐筆輸出（舊的 report.yaml、reference.npz）歸 eval；硬體用的 .mem 歸 SALT-FPGA（第 14 項）。

**eval 入口**

- 吃 eval config 物件、要評的模型檔（或量化模型檔）、輸出位置，寫出逐筆 csv 跟 log。
- 只評估、寫結果，沒有重跑比對的模式。確認改程式後結果沒變是測試的事，測試要用 eval 的函式就自己呼叫。
  - 跟舊專案不同：舊的 `quantize --check` 重跑量化資料夾、跟上次存的逐筆輸出比。程式沒改時整數版每次結果都一樣，所以實際用途是改程式後的回歸檢查，跟另外兩支比對工具（浮點、量化各一支）重複。
- 模型檔由命令列給（`eval <模型檔> <eval config> <輸出位置>`），config 只寫「怎麼評」：
  - 例：test 全部 10000 筆評 scale_10k 的 best、final、它的量化模型，一份 test.yaml、下 3 次指令；寫在 config 裡就要 3 份只差一行路徑的 config。
  - 評浮點、評量化不用分兩種 config 來處理「用哪個模型檔」。
  - 模型路徑記在執行紀錄的 `source`，結果資料夾裡有 config 加執行紀錄就能重跑。
  - 同 YOLO（`yolo val model=path/to/best.pt`，資料設定檔另外給）。不做「config 寫 + 命令列覆蓋」：同一件事兩個地方寫要多定誰優先，第 9 項也定了命令列不覆蓋 config。
- eval config（`data` 的寫法同第 9 項 train config 的 data 節，`batch_size` 是暫名）：

  ```yaml
  data:
    max_events: 2000
    test: {n_samples: 10000, seed: 0}
  batch_size: 16
  ```

  - 沒有 chunk_size：浮點模型用模型檔裡存的 train 用的 chunk_size（第 7 項），eval config 不用知道網路結構。評浮點、評量化是同一份 config，模型種類看命令列給的檔。
- 一次執行照時間：
  1. 讀命令列給的模型檔，不存在就報錯。
  2. 檢查（建結果資料夾之前）。
  3. 建結果資料夾，寫出實際跑的 config、執行紀錄。
  4. 抽樣：照 `data` 寫的那個 split 用它的 `seed` 抽 `n_samples` 筆，每筆取前 `max_events` 筆事件（資料集轉接，第 8 項）。`data` 只能寫一個 split，train、val、test 都收，寫兩個以上在第 2 步報錯。要整份 Test/ 就寫 10000（第 9 項不收 `all`）。跟 train config 無關，要跟訓練時的 val 同一批就寫一樣的 n_samples、seed。舊的 n 沒寫時 test 用全部、val 用來源 run 的 val_size，seed 預設 0。
  5. 跑：用整批跑，每批 `batch_size` 筆（只影響速度、記憶體，第 5 項）。浮點模型把模型檔裡的 chunk_size 交給整批跑。
  6. 寫逐筆 csv、log 印結束摘要。

**eval 的輸出**

- 出口：共通的三樣，加上逐筆 csv。沒有另外的指標檔。
- 誰用：

  | 誰 | 拿來做什麼 | 要的是 |
  |---|---|---|
  | 人 | 看準不準；比 best、final、量化模型 | 整份的準確率 |
  | 實驗結果文件 | 跨 run 比較 | 整份的準確率 |
  | notebook | 哪幾筆錯、浮點跟量化哪幾筆預測不同、挑樣本重跑、統計 | 每筆的結果 |
  | SALT-FPGA | 不讀：testbench 的答案直接叫 salt 算（第 14 項） | — |

- 照時間：

  | 什麼時候 | 資訊 | 去哪 |
  |---|---|---|
  | 開始 | 執行紀錄的內容（commit、模型檔路徑）、網路形狀表、模型是浮點還是量化 | log |
  | 開始 | 抽樣：split、幾筆、seed、每筆取幾筆事件、每批幾筆 | log |
  | 開始（浮點模型） | 從模型檔讀的 chunk_size：唯一不在 eval config、卻會用到的設定 | log |
  | 跑的時候 | 容量放大（salt 印的） | log |
  | 跑完 | 每筆的結果（見下面 csv 的欄位） | csv |
  | 結束 | 準確率、loss、花幾秒 | log |
  | 出錯時 | traceback | log |

- 準確率只印在 log：從 csv 算得出來，程式要用就從 csv 算（同 train 的結束摘要只印 log）。
- 不做統計分析（混淆矩陣、每類準確率、標準誤、兩個模型逐筆配對比較）：原料都在 csv，不用重跑；要算哪種看當時的問題，是 notebook 的事。例：b7 繞回版 0.9222、飽和版 0.9229 跑同一批樣本，該做的是兩份 csv 對齊後只看一邊對一邊錯的筆數做配對檢定，不是各自的標準誤。
  - 同 MMPretrain：測試只存逐筆預測，混淆矩陣、離線算指標、挑失敗樣本都是另外的工具讀那份檔。timm 加 `--metrics-avg` 才算 precision、recall、F1；YOLO 分類存混淆矩陣 png，入口不產生圖（見共通的第 5 步）。
  - 代價：想看混淆矩陣要開 notebook，結果資料夾打開看不到。
- csv 的欄位（欄名是暫名，數字示意；浮點模型、膜電位回歸）：

  ```
  sample,label,pred,loss,score_0,score_1,score_2,score_3,score_4,score_5,score_6,score_7,score_8,score_9
  0,3,3,0.887,-0.41,0.12,0.05,2.37,-0.88,0.61,-0.20,0.33,1.95,-0.07
  1,7,1,1.387,0.22,1.48,-0.31,0.09,0.40,-0.66,0.18,1.41,0.03,-0.52
  ```

  | 欄 | 內容 |
  |---|---|
  | `sample` | 這次抽樣的第幾筆，從 0 算。同一份 eval config 評浮點、量化時，同一個 sample 是同一筆資料 |
  | `label` | 標籤 |
  | `pred` | eval 照解碼規則算好的預測（分數最大、同分取編號小，第 4 項），讀的人不用自己 argmax |
  | `loss` | 這一筆的 cross entropy，算法同訓練；log 結束那行的 loss 是這欄的平均 |
  | `score_k` | 解碼交出的第 k 類分數（群體是第 k 組的加總）；量化模型已換回物理尺度（第 4 項），可以直接跟浮點比 |

  - 欄位由 eval 決定；salt 的整批跑只回傳每筆結果。
  - 分數、loss 寫到讀回來數值完全相同的位數（float32 要 9 位有效數字），不然讀回來可能變同分，自己 argmax 跟 pred 對不上。
  - 只放評估結果。每層 spike 數、膜電位軌跡、溢位這些 forward 的細節，要 debug 由 notebook 自己跑。
  - 不記檔名：要找回第 k 筆，用結果資料夾裡的 eval config 叫 data 重抽、取第 k 筆（同舊專案）。代價：之後改了 data 的抽樣程式，舊 csv 的 sample 會指到別的檔，不報錯。
  - 同 MMPretrain 的逐筆預測（`gt_label`、`pred_label`、`pred_score`）、Hugging Face `Trainer.predict`（每類分數跟標籤）。
  - 代價：每類分數讓檔案從約 0.1 MB 變約 1 MB（10000 筆）。
- 執行紀錄（欄位名是暫名，格式見第 12 項「執行紀錄」）：

  ```yaml
  note: 量化模型在 test 全部 10000 筆的準確率
  commit: db45172
  changed_files: []
  started: '2026-11-12T11:00:00'
  command: python -m example.eval experiments/scale_10k/quant_b7/quantized_model.npz configs/eval/test_all.yaml experiments/scale_10k/quant_b7/eval_test
  source: experiments/scale_10k/quant_b7/quantized_model.npz    # 要評的模型檔
  diffs:
    start: ''
  ```

  - 同 quant：`source` 單獨記，用腳本呼叫函式時 `command` 看不出評的是哪個模型。
  - 模型是浮點還是量化、用的 chunk_size，看 `source` 那個模型檔就知道，不另記；log 開頭有印。
- 跟舊專案不同：
  - 舊的浮點、量化各一支評估程式，各存一份指標 yaml（準確率、loss、混淆矩陣、溢位分析，混著 commit、時間、容量）跟一份逐筆 npz。
  - 舊的浮點逐筆只存預測、標籤；舊的量化存輸出層暫存器的整數值，跟浮點的分數尺度不同，不能直接比。

**eval 指標**

- 拿逐筆結果跟標籤算準確率，eval 印進 log 時用。
- 統計的函式只有一本 notebook 用就寫在那本；兩本以上共用才放進這裡（同 viz 的規則）。

