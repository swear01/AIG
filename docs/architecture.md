# AIG Improve on GPU 架構

## 範圍與研究問題

首版是獨立的組合 AIG → AIG 最佳化工具。執行檔讀入既有的 AIGER，最佳化後輸出等價的 AIGER，並保留 PI／PO 的順序與對應。第一階段照搬 ABC `rewrite` 的單輸出改寫，用 CULS-fast 的平行選擇方式，先把 CPU 單核、多核與 GPU 三個後端做到結果一致。第二階段的 `rewrite_pair` 在最多 6 個輸入、2 個輸出的子圖內一起搜尋兩個輸出的接法，目標是在相同時間與深度限制下，比逐輸出改寫省更多 AND。ABC 負責全圖等價驗證，也提供 CPU baseline。 [AIGER](https://fmv.jku.at/aiger/) · [Berkeley ABC](https://github.com/berkeley-abc/abc)

CULS-fast `main` 的 `5cb8a9de` 已有 GPU 選擇和套用 rewrite 的路徑，作為效能 baseline。聯合重合成本身已有先例，本專案要驗證的是有界候選搜尋能否在 GPU 上以低成本擴展，且收益能留到完整電路。 [CULS-fast PR #79](https://github.com/swear01/CULS-fast/pull/79) · [Boolean Rewriting Strikes Back](https://people.eecs.berkeley.edu/~alanmi/publications/2022/aspdac22_rwr.pdf) · [eSLIM](https://doi.org/10.4230/LIPICS.SAT.2024.23)

## 首版指令

對外只提供一個 `aig` 執行檔。`aig -f <script>` 執行批次腳本，不帶參數時從 stdin 逐行讀指令，兩種模式共用同一份指令表與 C++ 引擎。AI 探索時保持同一個互動程序開著，逐條下指令，等改寫提交並讀取統計後再決定下一步。腳本每行一條指令，`#` 起頭為註解。不提供 shell 跳脫，也不內建行編輯；需要歷史紀錄時用 `rlwrap aig`。

命令迴圈約百行，自行撰寫：讀一行、切 token、查指令表，再交給該指令的 CLI11 `CLI::App` 解析參數。CLI11 固定在 v2.7.2，只用 header。 [CLI11](https://github.com/CLIUtils/CLI11)

程序在整個互動 session 內持有目前的 AIG 與可重用的工作緩衝區。GPU 路徑也可在輪次之間保留裝置端資料。每次提交後的 AIG 直接供下一條指令使用，只有 `write` 才匯出 AIGER。

| 指令 | 參數 | 用途 |
| --- | --- | --- |
| `read` | `<input.aig>` | 佇列為空時讀入組合 AIGER，保留 PI／PO 的順序與對應。有待執行的改寫或檔案無法解析時回報錯誤，原圖與佇列保留。 |
| `rewrite` | `[--max-depth N]` | 第一階段。用 4 輸入 cut 與 ABC 的 NPN 子圖庫做一輪單輸出改寫，也是逐輸出改寫的對照組。 |
| `rewrite_pair` | `[--max-depth N] [--max-candidates N]` | 第二階段。聯合搜尋同一 window 的兩個輸出，可共用中間 AND，兩個輸出的替換整筆接受或拒絕。 |
| `run` | 無 | 執行排隊的改寫，完成驗證和提交後回報結果。第一階段沒有佇列，`run` 直接回報成功。 |
| `stats` | 無 | 先完成待提交的改寫，再回報目前圖的 AND 數與深度。 |
| `write` | `<output.aig>` | 先完成待提交的改寫，再將目前圖輸出為 AIGER。 |

每條改寫指令恰好執行一輪：在一份快照上評估、選擇、提交一次，不在指令內反覆到收斂。要多輪就多下幾次指令。

每條指令結束時在 stdout 輸出恰好一行結束標記：成功為 `ok`，失敗為 `error: <訊息>`，指令本身的輸出都在標記之前，印出標記後立即 flush stdout。`stats` 先輸出一行 `ands=<N> depth=<N> pis=<N> pos=<N>`。只有 stdin 是終端機時才在 stderr 印提示字元，管線讀取端只要讀到結束標記就知道指令完成。尚未載入圖時，`read` 以外的指令都回報錯誤。

`--max-depth` 是全圖的邏輯層數上限，可指定整數層數。未指定時取 `max(最近一次 read 的深度, 目前深度)`，兩者都以規範化後的圖計算，所以放寬過一次之後，不帶參數的指令仍可執行。指定值只對該條指令有效，不會延續到後續指令；要持續放寬就每條都指定。指定值在執行時與當下快照比較，小於目前深度時回報錯誤。`rewrite` 的候選數由 cut 與子圖庫限定，不另設預算。`--max-candidates` 只用於 `rewrite_pair`，限制該指令評估的候選總數：按 window 順序依次分配，每個 window 依候選編號取前 `min(自身候選數, 剩餘額度)` 個，用完即停，後面的 window 不評估。CPU、拆分 GPU 和融合 GPU 共用同一份分配。實驗用同一份輸入 AIG 和相同深度上限分別跑兩種改寫，`rewrite_pair` 另記錄所用的候選預算，輸出由外部 ABC CEC 驗等價。

## 下一階段的轉換

- **AIG → 其他表示。** 將 AIG 轉成 LUT 網路或 BDD 以使用對應的合成方法。
- **其他表示 → AIG。** 將 LUT 網路或 BDD 轉回 AIG，或從完整的多輸出真值表建立初始 AIG。這些轉換保留 PI／PO 的順序與對應，並驗證轉換前後的功能等價。

首版的局部真值表由既有 AIG 的 window 計算，供候選搜尋與等價檢查使用。每輪提交的完整電路仍是 AIG。

## 一套改寫語意

每輪執行同一個流程。

```text
唯讀 AIG → 選 windows → 產生並評估候選 → 選可共存的替換 → 建立下一版 AIG
```

CPU 單核、多核和 GPU 共用資料定義、評分、驗證及寫入規則。後端只決定如何切批、執行和儲存工作。同一搜尋設定、固定 tie-break 和同一份輸入應產生相同的選擇及規範化輸出。改變搜尋預算可以改變結果，實驗必須記錄設定。

首版用 CPU 單核跑完整流程，建立易追蹤的參考結果。多核與 GPU 接上同一個候選評估介面。套用先用同一個 CPU 實作，之後再依同一組測試將選擇與套用移到 GPU。CPU 參考實作也能在沒有 GPU 的環境重現錯誤。

## 指令排程與自動 kernel fusion

第一階段的改寫指令直接執行，不經佇列與 planner。本節描述從第二階段起的做法。

引擎把改寫請求放入佇列，收到 `run`、`stats`、`write` 或抵達批次腳本結尾時執行排隊的工作。Planner 自動決定哪些搜尋排在同一輪、哪些分析可共用、哪些操作可在同一個 kernel 執行。`stats` 和 `write` 讀取提交後的快照。執行改寫失敗時，觸發執行的 `run`、`stats` 或 `write` 回報錯誤，本身不執行，並清除當批剩餘請求；圖維持在最後一次成功提交的快照。

批次腳本或 stdin 結束時，`aig` 先執行尚待提交的工作再退出。只有 `-f` 是批次模式：指令或提交失敗時停止該批次，並以非零狀態退出。不帶參數一律是互動模式，不論 stdin 是終端機還是管線，所以 AI 可以用管線維持同一個程序。互動模式回報錯誤後繼續等待下一條指令；讀到 EOF 時，若曾有指令失敗就以非零狀態退出。自動化要在第一個錯誤就停下時用 `-f`。

第一階段每個請求自成一輪。第二階段加入 `rewrite_pair` 後，`rewrite` 與 `rewrite_pair` 分別把單輸出與雙輸出候選搜尋排入佇列。兩個請求相鄰且深度上限相同時，planner 自動排到同一輪。配對由左至右進行，配過的請求不再參與，例如 `rewrite; rewrite_pair; rewrite` 是前兩條一輪、第三條自成一輪。未指定的深度上限在該輪開始時以當下快照解析。兩者讀同一份快照，`rewrite_pair` 保留自己的候選預算，候選交給同一套固定排序與衝突檢查。若要讓 `rewrite_pair` 讀取 `rewrite` 提交後的圖，依序下達 `rewrite`、`run`、`rewrite_pair`、`run`。輪次由指令語意與設定決定，效能估計用於選擇該輪的執行方式。

每個內部操作宣告讀取的快照、所需分析及參數、輸出的中間資料，以及是否發布新快照。Planner 依這些依賴產生執行計畫。

| 排程決策 | 條件與首版做法 |
| --- | --- |
| 共用分析 | 快照版本與分析參數都相同時，共用 cut、fanout count、level 或結構雜湊。局部真值表還要求相同的有序邊界輸入、帶極性的輸出 literals 及位元表示。 |
| 融合 kernel | 生產者與消費者能在同一個 warp 或 block 內處理，且暫存需求有界時，優先融合同一 window 的候選生成、真值表比對、深度與 gain 評估，以及依固定排序保留候選。Planner 依工作量及已量測的成本，從預先編譯的融合與拆分版本中選擇。 |
| 保留同步邊界 | GPU 操作需要其他 blocks 的完整結果時，以分開的 kernel 表達依賴。跨 window 衝突選擇、整批引用更新及重建新圖各自完成所需的全域同步後，再執行依賴該結果的階段。 |

原子提交的單位是完整的替換。雙輸出的兩個重接一起接受或拒絕。引擎合併當輪接受的替換，按最終引用關係回收節點，等整輪通過拓撲與深度驗證才發布新快照。拆分與融合版本在同一份執行計畫及搜尋預算下，須保留相同的候選與固定排序、選出相同的替換，並產生相同的規範化 AIG。

## 中間表示

| 表示 | 決定 | 用途與代價 |
| --- | --- | --- |
| AIGER | 作為檔案邊界 | 保留與 ABC、CULS 的互通。讀取 binary `aig` 與 ASCII `aag`，latch 數必須為 0，AIGER 1.9 的 B、C、J、F 欄位不為 0 時回報錯誤。Symbol 表與註解讀取時略過，PI／PO 只按順序對應。一律寫出 binary `aig`，不含 symbol 與註解。匯入轉成運算用陣列，匯出重建合法的 AIGER 編號。 |
| AIG SoA | 首版的圖表示 | 以兩條 fanin literal 陣列和有序 PI／PO 表表示 DAG。32-bit literal 的最低位記反相，節點 0 表示常數 false。輸出允許常數、PI、反相和重複引用。指標式節點會增加跨裝置搬運與間接讀取，先用索引。 |
| 規範順序 | 每次匯入與提交後套用 | 照 ABC `Gia_ManRehash` 加 `Gia_ManCleanup` 的做法，保留節點的相對順序。節點 0 為常數，接著依序是 PI。合併後的圖依鍵值排序：舊節點的鍵是舊 ID；每個替換的新節點依替換描述的順序，插在用到它的根中最早的那個之前；「根用到」指該根的新輸出 literal 直接或間接引用這個新節點。新節點的每個 fanin 鍵值都要小於這個位置，雙根候選不符合時在評估階段就丟棄；單根候選的葉子與重用節點 ID 都小於根，一定符合。這樣每個根的新輸出鍵值都小於根本身，而根的舊 fanout 鍵值都大於根，所以每個引用都指向鍵值較小的節點，這個順序必然是拓撲序，不論 window 是否凸。例如非凸 window 的兩個根 X、R，窗外的 F 讀 X、又被 R 的新節點讀：X 的新節點排在 X 前，F 在 X 後，R 的新節點在 R 前，順序成立。依鍵值順序掃描一次：被替換的根直接對應到替換輸出的新 literal；其餘每個 AND 先把兩個 fanin 換成已決定的新 literal，較小者放前面；再化簡 `x & 0`、`x & 1`、`x & x`、`x & !x`，然後查結構雜湊。化簡或命中時，這個節點對應到既有的 literal；命中時一律對應到鍵值較早的節點。接著從 PO 往回標記用得到的節點，最後依鍵值順序替這些節點配連續 ID。化簡掉的節點，其 fanin 可能已沒人引用，由標記這一步清掉。結果的 ID 連續、fanin 的 ID 一定較小，對規範化後的圖再做一次結果不變，後端之間的輸出可以逐位元比對。對照 ABC 時用 `Gia_ManRehash(p, 0)`，輸入須已是拓撲序；第二個參數為 1 會多做吸收化簡。匯入時依檔案中的節點順序排列；ASCII 檔不是拓撲序時，用 Kahn 演算法排序，每次取可處理節點中檔案 ID 最小者。 |
| Window 與 truth table | 批次運算資料 | 包含快照版本、有序輸入、全部外接輸出和內部節點。最多 6 個輸入可用 `uint64_t` 表示一個輸出的完整真值表。統一 bit order，小於 6 輸入時比較前遮掉未使用的 bits。 |
| 替換描述 | 首版的局部 IR | 用拓撲有序的二輸入 AND 列表及輸出 literal 描述替換。引用只指向邊界輸入、常數、重用的舊節點或前面已定義的區域節點，可帶反相。重用的舊節點以舊 ID 記錄，不展開成區域 AND；它若是本輪另一個勝出候選的根，提交時跟著改指該候選的輸出 literal。兩個輸出可引用同一個中間節點。候選只占一份小描述，通過選擇後才配置全圖節點。 |

AIG 的 fanout count、level、拓撲與 cut 是針對快照計算的資料。結果帶快照版本。首版遇到圖更新就重算所需分析，接下來依量測逐項加入有明確失效條件的重用。

## 第一階段：`rewrite`

候選與 gain 照搬 ABC `rewrite`，平行選擇照搬 CULS-fast `rw`。ABC 逐節點立即套用，後面的節點看得到前面的修改；這裡一輪只看一份快照，所以結果不會和 ABC 逐位元相同，用 AND 數與深度對照。 [DAG-aware AIG rewriting](https://people.eecs.berkeley.edu/~alanmi/publications/2006/dac06_rwr.pdf) · [ABC `src/opt/rwr`](https://github.com/berkeley-abc/abc/tree/master/src/opt/rwr)

| 步驟 | 規則 |
| --- | --- |
| Cut | 逐層由下往上列舉，同一層的節點互不相依，可以平行。演算法意義與 CULS-fast 相同，不要求和 CULS 的 cut 集合逐位元一致：每個節點最多 8 個 cut，每個 cut 最多 4 個葉子，葉子依 ID 遞增排列，永遠保留 trivial cut。合併 fanin0 與 fanin1 的 cut 對，葉子超過 4 個的丟掉，做 support 最小化與支配過濾。存滿時照 CULS-fast `FindCut` 的優先序淘汰：先在 3–4 葉子的 cut 中淘汰 value 最低者，沒有才輪到 2 葉子，再來更小的。Value 是葉子 fanout 數的總和，總和上限 1000（同 CULS `CutFindValue`）；fanout 為 1 的葉子超過 3 個時，改成 `5 −（fanout 為 1 的葉子數）`；少於 2 個葉子的 cut 固定為 1001，同 CULS。2 葉子的 cut 要留著往上合併成較大的 cut，所以淘汰順序排在 3–4 葉子之後。合併順序、預篩與 tie-break 以 CPU 參考版為準，以速度為優先，所有後端照同一份程式碼實作。fanout 數包含 PO 引用，重複的 PO 各算一次。 |
| 子圖庫 | 每個 cut 帶 16-bit 真值表。trivial cut 以外的 cut 都評估。support 最小化後少於 4 個葉子的 cut 在後面補常數葉子到 4 個，真值表對補上的變數複製，與它們無關；0 或 1 個葉子的 cut 不查庫，直接以常數或葉子的帶極性 literal 替換，新節點數為 0。常數葉子不計入 fanout 相關的判斷。ABC 只評估結構上 4 葉子的 cut，CULS 只評估最小化後 3–4 葉子的 cut；這裡連小 cut 一起評估，例如 `((a&b)|(a&!b))&((c&d)|(c&!d))` 最小化成 `{a,c}` 後仍能改寫成 1 個 AND。用 ABC 的 222 個 NPN 類別，用 65536 項的表直接查出類別、葉子排列與相位，執行期不做正規化。表和子圖由 C++ 產生器 `tools/gen_rwr_lib` 產生：連結固定 commit 的 ABC 原始碼，呼叫 `Extra_Truth4VarNPN`、`Rwr_ManLoadFromArray` 與 `Rwr_ManPreprocess`，輸出 `src/rwr_lib.inc` 並保留授權聲明。產生結果 commit 進 repo，一般建置不連結 ABC。子圖編號等於 ABC `vClasses[class]` 內的順序。 |
| Gain | 從根往下做 dereference，停在 cut 葉子，得到 MFFC。MFFC 超過 48 個節點時跳過這個 cut。fanout 為 1 的葉子超過 2 個時也跳過，這是 ABC 的啟發式。子圖的每個節點先做規範順序的四種化簡，再查快照的結構雜湊，同 ABC `Abc_AigAndLookup`。化簡成既有 literal，或命中 MFFC 外、且 ID 小於根的節點時算重用，不計成本；命中 MFFC 內的節點時算新節點，但沿用它繼續往上查，同 ABC `Dec_GraphToNetworkCount`；命中根本身時丟棄這個子圖。fanin 是沒有命中的新節點時不查表，直接算新節點，同 ABC 與 CULS；第二階段含新 t 的 AND 也照此處理。gain = MFFC 大小 − 新節點數，只收 gain > 0。同一個根取 gain 最大的候選；相同時依序取新根層數較低、cut slot 較小、子圖編號較小者。 |
| 深度 | PI 與常數的層數為 0，AND 為 1 加上兩個 fanin 層數的較大者。反向層數照 ABC：PO 為 0，節點為 1 加上所有 fanout（含 PO）中最大的反向層數。以 `--max-depth` D 算 required level = D + 1 − 反向層數，所以直接被 PO 引用的節點上限是 D。新根層數用快照的葉子與重用節點層數計算，超過根的 required level 就拒絕。提交後重算全圖深度。若超過 D，這一輪只保留新根層數不高於原層數的替換，再重新提交；這組替換保證不會加深。 |
| 選擇 | 候選依 gain 由大到小、再依根 ID 由小到大排成全序。own 是候選的 MFFC，prot 是 cut 葉子加上重用的舊節點。兩個候選在下列情況衝突：own 相交，或一方的 own 去掉它所有的根以後與另一方的 prot 相交。`rewrite` 的根是 cut 的根，`rewrite_pair` 的根是 window 的兩個輸出。選擇結果定義為按全序貪婪挑選，依序收下不和已收者衝突的候選。平行版本照 CULS-fast 的多輪 claim/win：每輪中，排在所有尚存衝突者之前的候選勝出，勝出者的衝突者出局。結果必須等於貪婪解，所以不設輪數上限。尚存候選少於固定門檻，或一輪收下的勝出者太少時，改用同一全序的單執行緒貪婪收尾，結果相同；這避免衝突成鏈時要跑 ⌈n/2⌉ 輪全域同步。門檻只影響速度。 |
| 提交 | 每個勝出候選的根改接新子圖的輸出 literal，接著依「規範順序」整批重建。重用的節點 ID 都小於根，所以不會形成環。重用的舊節點若是另一個勝出候選的根，照「替換描述」的規則改指：A 換成既有的 U、B 重用 A 建 `A&d` 時，提交結果是 `U&d`，不重建 A 的舊結構。 |

CULS-fast 為了顯存做的取捨不照搬，例如 MFFC 只追 8 個節點、依層寬切換 top-down cut 列舉、選擇輪數上限。這些都會讓結果隨 GPU 型號或設定改變。之後若要加入，必須讓 CPU 參考版跟著改，輸出才能維持一致。

和原始碼的其他刻意差異。只列會改變候選集合或結果品質的項目；只是處理順序不同、結果品質相同的不列。

| 項目 | ABC | CULS-fast | 本專案 |
| --- | --- | --- | --- |
| 高 fanout 節點 | fanout > 1000 跳過 | 不跳過 | 不跳過 |
| gain 相同 | 取先遇到的 cut 與子圖 | 先取新根層數較低者 | 同 CULS |
| 重用舊節點 | 不在 MFFC 內 | 不在 MFFC 內且不是根 | 另外要求 ID 小於根 |
| MFFC 上限 | 無 | 選擇時超過 48 就放棄整個候選 | 評估時超過 48 只跳過這個 cut |
| 評估的 cut | 結構上 4 葉子 | 最小化後 3–4 葉子 | trivial cut 以外全部 |
| fanout 為 1 的葉子超過 2 個 | 跳過該 cut | 不跳過 | 同 ABC，省評估時間 |
| 命中 MFFC 內節點 | 算新節點，繼續往上查 | 當作未命中，停止往上查 | 同 ABC |
| 送入選擇的 own、prot 與 gain | 逐節點立即套用，不適用 | 建立替換後重查雜湊表重算 | 用評估時的值，不再計價 |

## 第二階段：`rewrite_pair`

Window 照搬 Riener 等人（ASP-DAC'22）的 Algorithm W：從 pivot 的 fanin 往 TFI 方向找 5 層內的 reconvergence，往 TFI 擴張到最多 6 個葉子，再把 fanin 全在 window 內的 fanout 收進來。被 window 外或 PO 引用的節點就是 window 的輸出，只保留恰好 2 個輸出的 window。Window 順序依 pivot ID。 [Boolean Rewriting Strikes Back](https://people.eecs.berkeley.edu/~alanmi/publications/2022/aspdac22_rwr.pdf)

已發表的多輸出聯合重合成（eSLIM、ABC `netexact`）都靠 SAT，不適合 GPU。這裡改用有界的列舉：

- 共用節點 `t = AND(p, q)`，p、q 是邊界輸入的帶極性 literal，且 p < q。候選依 (p, q) 由小到大列舉，這個序號就是候選編號。
- 每個輸出取下列其中之一：常數；邊界輸入或 t 的帶極性 literal；或 `AND(x, y)` 及其反相，其中 x、y 取自邊界輸入與 t 的帶極性 literal，且 x < y；比較時 t 排在所有邊界輸入之後。輸出可反相才涵蓋下方範例：PO 讀 `!R`、`!S` 時，新根是 `!(a & !t)` 與 `!(d & !t)`。
- 一個候選就是一個 t，至多新增 3 個 AND。每個輸出在所有真值表相符的實作中，依序取新節點數較少、層數較低、再依 `(種類, x, y, 輸出相位)` 較小者；種類依常數、literal、AND 排序；常數的 x 是常數值、literal 的 x 是該 literal，用不到的欄位一律為 0；輸出相位正相為 0、反相為 1，常數與 literal 的相位已含在 x 裡，相位欄為 0。平行搜尋取這個全序下的最小者，各後端結果相同。
- 化簡與重用解析後，從兩個輸出反向標記，只有用得到的新 AND 才計價、安置與提交。兩個輸出都不用 t 時，t 不建也不計價，這個候選編號照樣占用預算。
- 真值表用 `uint64_t` 比對，6 個邊界輸入時每個 window 至多 60 個候選（排除 `p = !q`）。
- 新節點和第一階段一樣先化簡，再查快照的結構雜湊，命中 window 外且 ID 小於 pivot 的節點算重用。Gain 是 window 內部節點數減去新節點數；選擇、深度與提交規則同第一階段。新節點依規範順序插在用到它的根中最早的那個之前，fanin 鍵值不小於該位置的候選直接丟棄，所以非凸 window 也不會形成環。own 是 window 內部節點，prot 是邊界輸入加上重用的舊節點。

GPU 在不同 windows 和候選上同時工作。按 window 大小分批，批內使用固定容量的資料，重用暫存，避免在候選迴圈配置記憶體。GPU 完成套用後，讓圖留在裝置上供下一輪使用。

例如兩個輸出分別是 `(a & b) | (a & c)` 和 `(d & b) | (d & c)`。以 `t = b | c` 為共用訊號，可用 `a & t` 和 `d & t` 同時實作兩個輸出。深度和 AND 收益以實際輸入 arrival level、結構共用及窗外引用計算。

兩個階段的候選放在同一套總排序裡：gain 由大到小，再依根或 pivot 的 ID 由小到大，同 ID 時 `rewrite` 候選在前，最後依候選編號。編號由輸入資料及列舉順序決定。全域結構去重用精確的 fanin literal 對。

選擇只用評估時的 gain。提交後的實際節點減少量只用於統計，不改變已選出的替換。在衝突規則下，實際減少量不小於勝出者預估 gain 的總和，差額來自新節點共用、與既有節點合併及連帶消失的節點，各輪分別記錄。CPU 參考版在除錯模式檢查這個不等式，違反時回報錯誤。

以整批重建產生下一版圖。結構雜湊是重建的主要成本，所以只對改動過的節點查雜湊：替換的新節點，以及 fanin 對應已改變的節點，改動在掃描中逐層傳遞。查兩張表。本輪的小表收錄每個改動過、且成為代表的 AND，不分新舊，鍵是改指後含相位的 fanin 對。快照雜湊表只用來找未改動的舊節點；命中的舊節點若已併入別的節點，改指它的代表。改動過的節點與鍵值較晚、未改動的舊節點結構相同時，把舊節點標成併入，它的 fanout 也算改動過，掃到它時改指過去。小表不能只收新節點：r、s 都改指到同一個 n 時，`u = r & d` 與 `v = s & d` 都改鍵為 `(n, d)`，快照表沒有這個鍵，v 只能在小表找到 u。結果必須和完整重新雜湊逐位元相同；首版先做完整重新雜湊，增量版以它為對照。

第二階段開工前還要補齊 window 擴張的完整規則與參數，包含各後端相同的每個 pivot 探訪上限與超限處置。不設上限時，`g₁ = a & b`、`gᵢ = gᵢ₋₁ & a` 這種鏈每個 pivot 都會收進整條鏈，總工作量是平方級；共用相同邊界的展開結果，並用這條鏈測建窗工作量。

## 正確性與安全

| 驗證點 | 必須成立 |
| --- | --- |
| 匯入 | Literal 與 ID 可表示、索引合法、圖無環，且讀取保留全部有序輸出。用寬整數檢查計數和配置乘法，錯誤輸入或超過資源上限時回傳錯誤。 |
| 候選 | 核對快照版本及邊界的完整性。單根候選核對替換子圖在 cut 葉子上的真值表等於 cut 的真值表，只驗被換的根；雙根候選對 window 全部外接輸出的所有輸入組合驗相等。替換資料的索引、拓撲及長度都要驗證。 |
| 套用 | 每個候選整筆接受或拒絕。排除跨候選讀寫衝突，再驗證合併後的拓撲與深度。引用計數包含所有 PO，活節點只能在確認無引用後回收。新圖通過檢查才發布，配置或 GPU 失敗保留上一版。拓撲檢查失敗時整條指令失敗，圖保留上一版。 |
| 回歸 | 測空 AND 圖、常數與反相、重複 PO、共享節點、過期候選、彼此衝突及深度超限。加小型隨機 DAG 比對全真值表，匯入匯出和各後端的測例由 ABC CEC 驗證。CEC 固定用 `cec -n` 依位置配對 PI／PO，因為匯出不含 symbol；ABC 的結束碼在讀檔失敗、不等價時都是 0，所以只有某一整行以 `Networks are equivalent` 開頭才算通過；ABC 的指令回顯和讀檔錯誤也可能包含這個字串，例如檔名 `Networks are equivalent.aig` 不存在時，不能誤判。逾時或未判定都不算。CEC 包裝本身要測「移除 symbol 仍等價」、「交換兩個不同 PO 必須失敗」，以及前述檔名的讀檔失敗必須失敗。ABC 不讀 ASCII `aag`，所以每個 ASCII fixture 配一份獨立產生並 commit 的 binary `.aig`，例如用 AIGER 工具 `aigtoaig` 轉出，拿它和本專案的輸出做 CEC，避免匯入與匯出用同一套錯誤互相抵消；非拓撲順序的 ASCII 檔也要有這種 fixture。規範化要測 `canon(canon(G)) == canon(G)` 與匯入後匯出的位元組穩定，增量雜湊要和完整重新雜湊逐位元相同，包含兩個舊節點改鍵後互相合併的 fixture。提交器要用固定勝出集合直接測，包含重用另一個勝出者之根的 fixture，比對輸出 literal 與匯出位元組，不能只靠 CEC。Cut 列舉在平衡 8 輸入 AND 樹加多個 PO 的 fixture 上，各後端的每個 slot 都要和單核版的預期值相同。平行選擇用衝突成鏈的 fixture 測結果與輪數。深度退回用專門建構、會讓單一快照判斷超過 D 的 fixture 測試。 |
| 子圖庫 | 65536 個真值表的類別、排列與相位都和 ABC 執行期算出的一致；每個子圖算出的真值表等於所屬類別的代表函數。另外讓執行期實際套用排列與相位的程式，對每個有子圖的真值表實例化後還原原始的 16-bit 函數，抓排列或相位用反的錯。 |

每個新演算法先加一個最小重現 fixture，再以短迭代合入。原型開始後，每個 PR 的快速檢查跑 CPU 單核與多核的核心測試、AIGER roundtrip 和小圖 CEC。改到 GPU 時，用下節的 CUDA 建置編譯並執行最小 host/device 測例，再比對同一批 fixtures 的 GPU 結果，並對變更的執行路徑做記憶體檢查。改到工具鏈時，再用候選組合執行同一套驗證，通過後才更新固定版本。對照測試直接保存失敗的 AIG、參數和種子，讓修正可以用小案例重跑。跨電路的效能 sweep 留給會影響執行行為的變更。單核、多核和 GPU 的輸出差異應能定位到某一輪、某個 window 和候選。

## Linux 工具鏈

引擎、CLI 與自動化介接統一用 C++，批次流程使用 `aig` 指令腳本。專案禁止使用 Python 程式、bindings 或執行期依賴，適用範圍包含測試、benchmark 與 CI 腳本。

建置用 CMake，測試用 CTest。每個測試是一支小型 C++ 執行檔，失敗時回傳非零值，不引入測試框架。多核用 GCC 內建的 OpenMP。CLI11 以 FetchContent 固定在 v2.7.2 的 tag 與雜湊。CEC 測試呼叫外部 `abc` 執行檔，路徑由 CMake 變數 `ABC_EXECUTABLE` 指定，版本固定在第一次接入時記錄的 commit。找不到 ABC 時 CEC 測試算失敗，不算略過。

開發、建置、測試與部署都以 Linux 為目標，程式以 C++23 撰寫。所有 C++ 程式與 CUDA host code 都用 GCC 16.2，CUDA kernel 用 `nvcc`。主機以具所有權的型別管理資源，AIGER 解析與 CUDA 呼叫可用 `std::expected` 回傳錯誤。CPU 和 GPU 共用同一份候選評估原始碼，kernel 介面使用定寬索引、長度及可直接搬運的資料。

- **CPU-only 建置**固定採用 **GCC 16.2** 和 C++23。 [GCC 16 發行紀錄](https://gcc.gnu.org/gcc-16/)
- **CUDA 建置**採用 GCC 16.2 + CUDA Toolkit 13.5。athena 上的 `nvcc` 13.5.37、NVIDIA driver 595.91.07 與 RTX 4090 已通過最小測試：旗標為 `--std=c++23 -ccbin <g++-16 路徑> -gencode arch=compute_89,code=sm_89`，host 端能用 `std::expected`、`<ranges>` 與 `<print>`，共用函式在 CPU 和 GPU 的結果一致。CUDA 13.4 起支援 GCC 16 作為 host compiler；13.3 只到 GCC 15.x，強制使用 GCC 16 也無法解析其 libstdc++。GCC 路徑由 CMake 偵測，不寫死。 [CUDA 13.4 Release Notes](https://docs.nvidia.com/cuda/archive/13.4.1/cuda-toolkit-release-notes/index.html) · [Linux host compiler 支援表](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html#host-compiler-support-policy)

效能比較先核對候選與輸出一致。分開量 kernel 的裝置執行時間和包含 host 工作的端到端時間，並記錄 GCC、CUDA Toolkit、driver 和 GPU 架構。各輪也記錄候選數及成功提交數，用來調整融合排程與資料搬運。

## 實作順序與效能門檻

1. **打通單核 `rewrite`。** 完成子圖庫產生器、AIGER 匯入匯出、規範順序與第一階段的 `rewrite`，改寫指令直接執行。用 CEC 驗等價，在 EPFL 小圖上和 ABC 的 `strash; rewrite` 對照 AND 數與深度並記錄差距，不設通過門檻；並測到會正確拒絕破壞共享節點或深度的候選。
2. **平行化 `rewrite`。** 單核、多核與 GPU 的輸出必須逐位元相同。用同一份計畫比較拆分及融合 kernel 的候選、選擇結果和規範化輸出，並對照 CULS-fast `rw`。量 cut 列舉、資料傳輸、kernel 時間與 launch 次數、暫存流量、套用時間與峰值顯存，包含冷啟動和暖跑。
3. **加入 `rewrite_pair`。** 先做單核，再接上同一套平行選擇與提交。測到確實有跨輸出的新共用。驗證相鄰的 `rewrite` 與 `rewrite_pair` 自動進入同一輪，中間有 `stats` 時則各自執行。
4. **分別量演算法和後端。** 在同一批 windows 上比較逐輸出搜尋與聯合搜尋。再用同機、相同輸入和牆鐘預算對照 CULS-fast 與 ABC。記錄對照用的實際命令與每輪的深度上限：ABC `rewrite` 每輪以當輪深度為上限，CULS 要用 `rw -l` 才保層；比較相同上限時，本專案每輪明確傳入同一個 `--max-depth`。報告驗證後省下的 AND 數、最終深度、牆鐘時間、峰值顯存及可用 window 比例。小圖可用 CPU，GPU 要在有足夠工作量的圖上展現可重複的端到端收益。大圖同時挑寬圖與窄深圖，以免把圖的大小當成可平行度。 [EPFL benchmarks](https://github.com/lsils/benchmarks)
5. **只擴張量到的瓶頸。** 若候選套用主導，將同一提交語意移到 GPU。若合格 windows 稀少，先改 window 產生。
