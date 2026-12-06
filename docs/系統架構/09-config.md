# 9. configs、config 讀取

**configs 能不能改、命令列給什麼**

- configs/ 的檔可以改，當範本用：想試 lr 就改 lr、跑一次。實際跑了什麼，看結果資料夾裡那份由 config 物件寫出的 config（第 11 項；YOLO 每次訓練存 `args.yaml`、Hydra 存 `.hydra/config.yaml`，都是這個做法）。
- 一份 config 是一次執行的全部設定；拿結果資料夾裡那份 config 就能重跑。
- 命令列只給路徑（加上實驗理由 `--note`，第 12 項），不能覆蓋 config 的值：

  | 入口 | 命令列給什麼 |
  |---|---|
  | train | train config、輸出位置（續練：`train --resume <train 結果資料夾> --note "…"`） |
  | quant | 來源的模型檔、quant config、輸出位置 |
  | eval | 要評的模型檔或量化模型檔、eval config、輸出位置 |

  - 模型檔由命令列給、不寫在 config（第 11 項）：config 只寫「怎麼做」，同一份 quant、eval config 可以套到任何模型。
  - 輸出位置由命令列直接給（第 11 項），跟入口函式的參數一對一，不另外定取名規則；已經存在就報錯。名字自己取，例如 `experiments/scale_10k_lr5e-3`。不做「自動取名、可以另外指定」：兩種給法要多定誰優先。代價是每次要打一個名字。
  - `--note` 是唯一不是路徑的參數：它不碰 config 的任何值，只寫進執行紀錄。
- 每個入口只讀自己的 config 跟要處理的模型檔，不回頭讀別的入口的 config。
- 理由：腳本已經能在程式碼裡建 config 物件改值（第 11 項），命令列覆蓋要另寫一套「字串 → 巢狀欄位、型別」的規則，功能重複。（原本的理由「存原樣就是實際跑的設定」在第 11 項改成由物件寫出後不再成立。）
- 不用 Hydra：它依種類選 class 靠 `_target_` 寫完整 Python 路徑（跟模型檔共用的種類名對照表變兩套）；預設自己決定輸出資料夾、設定 log（跟結果資料夾讀寫重疊）；命令列的位置都拿來放覆蓋字串，quant、eval 要給的結果資料夾路徑要另外處理。OmegaConf 的「幾種 class 選一種」只收基本型別，不收 dataclass。
- 自動化（腳本掃參數）：腳本建 config 物件（讀範本再改，或直接建），直接呼叫入口的函式（第 11 項）。用不了的只有靠命令列參數驅動的工具（Hydra multirun、W&B sweep 的預設做法）。
- 這是 example 的約定，不是 salt 的限制：salt 不讀 config，別的開發者可以照自己的方式組。
- configs/ 底下照入口分：

  ```
  configs/
    train/  scale_10k.yaml  scale_20k.yaml
    quant/  b7_fa6_fv0.yaml  b7_sat_for_scale10k.yaml
    eval/   test_all.yaml
  ```

  - 檔名不硬性規定，看得出意思、找得到就好。
  - 通用的 quant、eval config 只放一份；只屬於某個模型的 quant config（例如故意設窄、搭配飽和的寬度）也放 quant/。
  - 理由：config 之間的關係已經有地方記——套到哪個結果記在命令列、當時跑了什麼記在結果資料夾的 config、跨 run 的比較記在實驗紀錄——不用再靠資料夾表達。
  - 代價：只屬於某個模型的 quant config 跟通用的混在一起，靠檔名分辨。
  - 不照問題分（例如 lr_compare、data_scale）：一個 run 常被好幾個問題拿來比，問題也常在跑完之後才出現。
- 入口吃的 config 可以來自 configs/，也可以來自結果資料夾裡的 config：
  - 入口只看內容、不看位置；交錯入口時因為不認得的 key 報錯。configs/ 照入口分只是方便人找。
  - 結果資料夾裡的 config 由入口把 config 物件寫出（第 11 項），拿來當輸入就能重跑。
  - config 裡不放相對於自己位置的路徑（資料集路徑是機器環境、模型檔由命令列給），搬進結果資料夾也有效。
  - 入口不管結果資料夾的名字，位置由命令列或腳本給（第 11 項）。
- 跟舊專案不同：舊的 eval 沒有 config，設定全在命令列，結果只用 split 命名，先評 best 再評 final 會靜靜蓋掉；量化 config 寫死來源 run。

**config 讀取**

- 自己寫一個通用的「dict → dataclass」轉換，不用 pydantic、dacite。
  - 最需要的兩件事（不認得的 key 報錯、依 `type:` 選 class），pydantic 要靠看不出來的規則接起來：外層的 forbid 自動傳進內層、`Tag` 一定要放最後。dacite 有好幾種 class 可選時只照順序試。
  - config 用到的型別少：整數、浮點、布林、字串、幾選一的字串、列表、依層名的表、巢狀 dataclass。
  - 嚴格程度自己定，例如整數欄位寫 `true` 就報錯（pydantic 預設會收成 1）。
  - 代價：轉換跟它的測試自己寫、自己維護。
- 吃 YAML 讀出的 dict 跟要轉成的 class，回傳那個 class 的物件；層設定、解碼方式直接是 salt 的型別。
- 也要有反方向（物件 → dict），給入口寫出實際跑的 config（第 11 項）：有 `type:` 的欄位用同一張對照表從 class 反查種類名。寫出再讀回要得到同一個物件，要寫測試保證。
- 規則：

  | 情況 | 結果 |
  |---|---|
  | 不認得的 key、缺必填欄位、型別不對 | 報錯，訊息帶位置，例如 `model.layer_configs[0].kernal` |
  | 整數欄位寫了小數、布林、字串 | 報錯 |
  | 浮點欄位寫了整數 | 收下，轉成浮點 |
  | 浮點欄位寫了字串 | 報錯。PyYAML 照 YAML 1.1，`5e-3`、`1.0e9` 讀成字串，要寫 `5.0e-3`、`1.0e+9`；錯誤訊息提示這個寫法 |
  | 欄位是 dataclass | 往下一層照同樣規則 |
  | 有 `type:` | 查「種類名 → class」對照表，拿掉 `type`，往下一層 |

- 不替 YAML 的寫法另做轉換：每種型別只收一種寫法，規則一致。
- 要查 `type:` 的 5 處：層、解碼、暫存器寬度（measured、fixed）的對照表放 salt（層、解碼讀模型檔也要查，表只有一份；暫存器寬度是 salt 量化規格的一部分）；optimizer、學習率排程放 example（只有 config 用）。原本還有「用哪份權重」，第 11 項改成模型檔由命令列給後拿掉。各表的種類名見第 9 項各 config 的內容。
- 轉換怎麼知道一個欄位要查哪張表：config 讀取列一張「（哪個 class, 哪個欄位）→ 對照表」，欄位是列表時套在每個元素上。

  ```python
  TYPE_TABLES = {(Network, "layer_configs"): LAYER_TYPES,
                 (Network, "decoder"): DECODER_TYPES,
                 (QuantSpec, "register"): REGISTER_TYPES}
  ```

  - 不用欄位的型別標註當 key：key 會抄到 salt 的標註（例如 `MeasuredRegister | FixedRegister`），salt 加一種寫法時 example 要跟著改。用（class, 欄位）時 salt 內部加種類只改 salt。
  - 跟 salt 存讀的做法一樣：存讀在程式裡寫死哪個欄位用哪張表。
  - 代價：之後新寫的 class 有可以選種類的欄位，要在表上加一行；沒加時讀到那個欄位就報錯，不會算錯而不報錯。
- 跨欄位的檢查不在轉換裡，跟各 config 的內容一起定。
- 跟舊專案不同：舊的 key 檢查有三套各寫各的、預設值散在各處的 `.get`、只有 model 節會轉型（train 節的 lr 原樣交給 optimizer）。

**config 要有完整資訊**

- 每層把自己的值全部寫出來，不做「共用值 + 逐層覆蓋」。quant config 也是每層照層名寫一份完整的規格。
- salt 的層設定、每層量化規格除了名字以外沒有預設值；漏寫由轉換的「缺必填欄位」報錯，靠型別強制，不靠慣例。
- 理由：salt 之後改預設值，不會靜靜改變 configs/ 裡舊 config 的意思。（原本另一個理由「結果資料夾存原樣，原樣就是完整的」不再需要：結果資料夾的 config 改由物件寫出，本來就完整，第 11 項。）
- 代價：config 比較長，改所有層的 tau 要每行都改。
- 跟舊專案不同：舊的要知道 conv2 的 tau 得找三處（conv2 那段 → 共用值區 `layer_defaults` → salt 的欄位預設 16.0）；量化 config 是共用 `spec:`、逐層覆蓋 `layers:`、另一張暫存器寬度表 `i_V` 疊在一起。

**config 的內容**

照「誰讀這一節」分，跨欄位的檢查跟著各節走：

| 哪一節 | 誰讀 | 在哪裡定 |
|---|---|---|
| train config 的 model、data | 網路、解碼、資料集轉接 | 下面 |
| train config 的 train、record | 訓練 | 第 10 項 |
| quant config、eval config | quant、eval 入口 | 第 11 項 |

train config 的 model、data 節：

```yaml
model:
  input_shape: [2, 34, 34]
  layer_configs:
    - {type: conv, channels: 8,  kernel: 3, stride: 2, padding: 1, tau: 16.0, v_th: 1.0, fires: true, alpha: 2.0, init_k: 5.0}
    - {type: conv, channels: 16, kernel: 3, stride: 2, padding: 1, tau: 16.0, v_th: 1.0, fires: true, alpha: 2.0, init_k: 5.0}
    - {type: fc, name: out, neurons: 10, tau: 16.0, fires: false, init_k: 5.0}
  decoder: {type: membrane_regression}

data:
  max_events: 2000
  train: {n_samples: 10000, seed: 0}
  val:   {n_samples: 2000,  seed: 0}
```

- model：欄位跟檢查都在第 2、4、8 項定了。解碼寫成 `{type: …}`，群體另寫每組幾顆，例如 `{type: population, group_size: 5}`。
  - model 節直接轉成 salt 的網路：key 就是網路的建構參數 `input_shape`、`layer_configs`、`decoder`，讀 config 時網路就建好，形狀接不接得上、解碼配不配當場檢查（第 11 項：不用跑資料的檢查在建結果資料夾之前做完）。
  - 不叫 `layers`：網路的 `layers` 是接上輸入形狀、建好的層，salt 的網路、量化轉換、存讀都在用。模型檔裡的網路也叫 `layer_configs`（第 7 項）。
- data：max_events（第 7 項）；train、val 各寫抽幾筆、亂數種子，從哪個資料夾抽由 key 決定。quant、eval config 的 data 節也是這種寫法（第 8 項）。
- 要用整個資料夾時也寫筆數（例如整份 Train/ 寫 54000），不收 `all`：每個欄位一種型別，只看 config 就知道抽幾筆。筆數等於資料夾筆數時，種子只決定順序。
- 跟舊專案不同：舊的 data 節是平鋪的 train_size、val_size、seed_train、seed_val，val 切法寫死在程式；decoder 是一個字串、沒寫就預設膜電位回歸，群體每組幾顆由「最後一層神經元數 ÷ 資料集類別數」算出。

**實驗理由放哪**

| 哪種文字 | 放哪 |
|---|---|
| 這次要驗證什麼、值為什麼這樣選 | 開跑時用命令列 `--note` 給，寫進執行紀錄（第 12 項） |
| 跑完的結論、跟其他 run 比 | 形式自由，兩處都可以寫：單次 run 的觀察，在那個結果資料夾補一份 README；跨 run 的比較、整理過的資訊，寫在 docs/ 的實驗結果文件（開始跑實驗才建） |
| 程式機制的說明 | 不寫進 config，寫在程式跟系統架構.md |

- 理由不寫在 config 註解：結果資料夾的 config 由物件寫出（第 11 項），註解不會跟著存。configs/ 的檔裡可以寫註解給自己看，但不會進結果資料夾。
- 結論不寫在 config：結論跑完才知道，寫不進開跑時存下的副本。
- 結果資料夾裡的 README 是人寫的：結果資料夾讀寫不能碰它（第 12 項）。整個 experiments/ 不進 git，README 也不進（第 12 項）。
- 跟舊專案不同：舊 baseline config 開頭 20 行把實驗歷史、其他 run 的數字、程式機制、這次的理由混在一起，講的容量旋鈕在新設計已經不在 config。

