# AIG Improve on GPU 架構

## 範圍與研究問題

首版是獨立的組合 AIG → AIG 最佳化工具。執行檔讀入既有的 AIGER，最佳化後輸出等價的 AIGER，並保留 PI／PO 的順序與對應。第一個演算法在最多 6 個輸入、2 個輸出的子圖內一起搜尋兩個輸出的接法，目標是在相同時間與深度限制下，比逐輸出改寫省更多 AND。ABC 負責全圖等價驗證，也提供 CPU baseline。 [AIGER](https://fmv.jku.at/aiger/) · [Berkeley ABC](https://github.com/berkeley-abc/abc)

CULS-fast `main` 的 `5cb8a9de` 已有 GPU 選擇和套用 rewrite 的路徑，作為效能 baseline。聯合重合成本身已有先例，本專案要驗證的是有界候選搜尋能否在 GPU 上以低成本擴展，且收益能留到完整電路。 [CULS-fast PR #79](https://github.com/swear01/CULS-fast/pull/79) · [Boolean Rewriting Strikes Back](https://people.eecs.berkeley.edu/~alanmi/publications/2022/aspdac22_rwr.pdf) · [eSLIM](https://doi.org/10.4230/LIPICS.SAT.2024.23)

## 首版指令

對外只提供一個 `aig` 執行檔。CLI 使用 `alice` 現成的批次與互動模式，兩種模式共用同一套命令與 C++ 引擎。自動化在批次模式執行 `alice` 指令腳本。AI 探索時保持同一個互動程序開著，逐條下指令，等改寫提交並讀取統計後再決定下一步。 [alice CLI 文件](https://libalice.readthedocs.io/en/latest/cli.html)

程序在整個互動 session 內持有目前的 AIG 與可重用的工作緩衝區。GPU 路徑也可在輪次之間保留裝置端資料。每次提交後的 AIG 直接供下一條指令使用，只有 `write` 才匯出 AIGER。

| 指令 | 參數 | 用途 |
| --- | --- | --- |
| `read` | `<input.aig>` | 佇列為空時讀入組合 AIGER，保留 PI／PO 的順序與對應。有待執行的改寫時回報錯誤，原圖與佇列保留。 |
| `rewrite` | `[--max-depth N] [--max-candidates N]` | 對單輸出 window 搜尋替換，作為逐輸出改寫的對照組。 |
| `rewrite_pair` | `[--max-depth N] [--max-candidates N]` | 聯合搜尋同一 window 的兩個輸出，可共用中間 AND，兩個輸出的替換整筆接受或拒絕。 |
| `run` | 無 | 執行排隊的改寫，完成驗證和提交後回到命令提示。 |
| `stats` | 無 | 先完成待提交的改寫，再回報目前圖的 AND 數與深度。 |
| `write` | `<output.aig>` | 先完成待提交的改寫，再將目前圖輸出為 AIGER。 |

兩種改寫共用 `--max-depth` 和 `--max-candidates`。`--max-depth` 是全圖的邏輯層數上限，預設採用最近一次 `read` 所載入的 AIG 深度，也可指定整數層數。`--max-candidates` 限制每次改寫指令評估的候選總數。排程在評估前按固定 window 順序分配額度，各 window 按固定列舉順序用掉自己的額度。當輪剩餘額度留到該輪結束，CPU、拆分 GPU 和融合 GPU 共用同一份額度分配。實驗用同一份輸入 AIG、相同深度上限和候選預算分別跑兩種改寫，輸出由外部 ABC CEC 驗等價。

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

引擎把改寫請求放入佇列，收到 `run`、`stats`、`write` 或抵達批次腳本結尾時執行排隊的工作。Planner 自動決定哪些搜尋排在同一輪、哪些分析可共用、哪些操作可在同一個 kernel 執行。`stats` 和 `write` 讀取提交後的快照。執行改寫失敗時，指令回報錯誤並清除當批剩餘請求，圖維持在最後一次成功提交的快照。

批次入口由 `aig` 負責執行腳本結尾尚待提交的工作。指令或提交失敗時，停止該批次並以非零狀態退出，讓自動化流程能判斷結果。這兩項行為由 `aig` 的 C++ 入口定義。 [alice 批次執行原始碼](https://github.com/msoeken/alice/blob/master/include/alice/cli.hpp)

首版的 `rewrite` 與 `rewrite_pair` 分別把單輸出與雙輸出候選搜尋排入佇列。兩個請求相鄰，且採用相同的深度上限和接受規則時，planner 自動排到同一輪。兩者讀同一份快照，各自保留指定的搜尋預算，候選交給同一套固定排序與衝突檢查。若要讓 `rewrite_pair` 讀取 `rewrite` 提交後的圖，依序下達 `rewrite`、`run`、`rewrite_pair`、`run`。輪次由指令語意與設定決定，效能估計用於選擇該輪的執行方式。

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
| AIGER | 作為檔案邊界 | 保留與 ABC、CULS 的互通。匯入轉成運算用陣列，匯出重建合法的 AIGER 編號。 |
| AIG SoA | 首版的圖表示 | 以兩條 fanin literal 陣列和有序 PI／PO 表表示 DAG。32-bit literal 的最低位記反相，節點 0 表示常數 false。快照內 ID 穩定。輸出允許常數、PI、反相和重複引用。指標式節點會增加跨裝置搬運與間接讀取，先用索引。 |
| Window 與 truth table | 批次運算資料 | 包含快照版本、有序輸入、全部外接輸出和內部節點。最多 6 個輸入可用 `uint64_t` 表示一個輸出的完整真值表。統一 bit order，小於 6 輸入時比較前遮掉未使用的 bits。 |
| 替換描述 | 首版的局部 IR | 用拓撲有序的二輸入 AND 列表及輸出 literal 描述替換。引用只指向邊界輸入、常數或前面已定義的區域節點，可帶反相。兩個輸出可引用同一個中間節點。候選只占一份小描述，通過選擇後才配置全圖節點。 |

AIG 的 fanout count、level、拓撲與 cut 是針對快照計算的資料。結果帶快照版本。首版遇到圖更新就重算所需分析，接下來依量測逐項加入有明確失效條件的重用。

## 第一個演算法

選兩個邏輯錐有交集的輸出，合成一個小 window。邊界列出所有由外部進入的訊號，以及所有仍被窗外或 PO 引用的內部訊號。超過輸出上限或邊界無法滿足拓撲檢查的 window 直接跳過。先實作一個有界的搜尋族，枚舉一個兩輸出可共用的中間 AND，為各輸出找相符的接法。GPU 在不同 windows 和候選上同時工作。按 window 大小分批，批內使用固定容量的資料，重用暫存，避免在候選迴圈配置記憶體。GPU 完成套用後，讓圖留在裝置上供下一輪使用。

例如兩個輸出分別是 `(a & b) | (a & c)` 和 `(d & b) | (d & c)`。以 `t = b | c` 為共用訊號，可用 `a & t` 和 `d & t` 同時實作兩個輸出。深度和 AND 收益以實際輸入 arrival level、結構共用及窗外引用計算。

候選先經真值表和深度篩選，依預估 gain、深度、window 編號及候選編號建立固定的總排序。編號由輸入資料及列舉順序決定。初版保守地拒絕有重疊寫入，或會改動彼此邊界讀取的候選。全域結構去重用精確的 fanin literal 對。預估 gain 只用來排序，套用時按照實際仍被引用和新建的節點重新算成本。以整批重建產生下一版圖，量出多輪重建成本後再決定要不要做增量更新。

## 正確性與安全

| 驗證點 | 必須成立 |
| --- | --- |
| 匯入 | Literal 與 ID 可表示、索引合法、圖無環，且讀取保留全部有序輸出。用寬整數檢查計數和配置乘法，錯誤輸入或超過資源上限時回傳錯誤。 |
| 候選 | 核對快照版本及邊界的完整性，對全部邊界輸出的所有輸入組合驗相等。替換資料的索引、拓撲及長度都要驗證。 |
| 套用 | 每個候選整筆接受或拒絕。排除跨候選讀寫衝突，再驗證合併後的拓撲與深度。引用計數包含所有 PO，活節點只能在確認無引用後回收。新圖通過檢查才發布，配置或 GPU 失敗保留上一版。 |
| 回歸 | 測空 AND 圖、常數與反相、重複 PO、共享節點、過期候選、彼此衝突及深度超限。加小型隨機 DAG 比對全真值表，匯入匯出和各後端的測例由 ABC CEC 驗證。CEC 逾時或未判定不能算通過。 |

每個新演算法先加一個最小重現 fixture，再以短迭代合入。原型開始後，每個 PR 的快速檢查跑 CPU 單核與多核的核心測試、AIGER roundtrip 和小圖 CEC。改到 GPU 時，用下節「目前可重現的 CUDA 建置」編譯並執行最小 host/device 測例，再比對同一批 fixtures 的 GPU 結果，並對變更的執行路徑做記憶體檢查。改到工具鏈時，再用候選組合執行同一套驗證，通過後才更新固定版本。對照測試直接保存失敗的 AIG、參數和種子，讓修正可以用小案例重跑。跨電路的效能 sweep 留給會影響執行行為的變更。單核、多核和 GPU 的輸出差異應能定位到某一輪、某個 window 和候選。

## Linux 工具鏈

引擎、CLI 與自動化介接統一用 C++，批次流程使用 `alice` 指令腳本。專案禁止使用 Python 程式、bindings 或執行期依賴，適用範圍包含測試、benchmark 與 CI 腳本。

開發、建置、測試與部署都以 Linux 為目標，程式以 C++23 撰寫。CPU 程式和 CUDA host code 用 GCC，CUDA kernel 用 `nvcc`。主機以具所有權的型別管理資源，AIGER 解析與 CUDA 呼叫可用 `std::expected` 回傳錯誤。CPU 和 GPU 共用同一份候選評估原始碼，kernel 介面使用定寬索引、長度及可直接搬運的資料。

- **CPU-only 建置**固定採用 **GCC 16.2** 和 C++23。 [GCC 16 發行紀錄](https://gcc.gnu.org/gcc-16/)
- **目前可重現的 CUDA 建置**採用 GCC 15.2 + CUDA Toolkit 13.3.1。valkyrie 上的 Ubuntu 26.04.1、`nvcc` 13.3.73、NVIDIA driver 595.91.07 與 RTX 4090 已通過最小測試。編譯旗標為 `--std=c++23 -ccbin /usr/bin/g++-15 -gencode arch=compute_89,code=sm_89`，host 端能用 `std::expected`，共用函式在 CPU 和 GPU 的結果一致。CUDA 13.3 支援 C++23，該版的 host compiler 支援到 GCC 15.x。 [CUDA 13.3 Release Notes](https://docs.nvidia.com/cuda/archive/13.3.0/cuda-toolkit-release-notes/index.html) · [CUDA 13.3 Linux host compiler 支援表](https://docs.nvidia.com/cuda/archive/13.3.0/cuda-installation-guide-linux/index.html#host-compiler-support-policy)
- **CUDA 升級目標**為 GCC 16.2 + CUDA Toolkit 13.5。先在目標 server 跑通同一個 host/device 測例，再固定通過的 GCC、Toolkit、driver 與 GPU 架構。 [NVIDIA CUDA 功能版本紀錄](https://docs.nvidia.com/cuda/cuda-features-archive/index.html) · [Linux host compiler 支援表](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html#host-compiler-support-policy)

效能比較先核對候選與輸出一致。分開量 kernel 的裝置執行時間和包含 host 工作的端到端時間，並記錄 GCC、CUDA Toolkit、driver 和 GPU 架構。各輪也記錄候選數及成功提交數，用來調整融合排程與資料搬運。

## 實作順序與效能門檻

1. **打通單核。** 完成 AIGER 匯入匯出和一個雙輸出 window 的重寫。用 CEC 驗等價，測到確實有跨輸出的新共用，也能正確拒絕會破壞共享節點或深度的候選。
2. **平行化候選評估。** 同一份 windows 和候選預算，跑單核、多核與 GPU。驗證相鄰的 `rewrite` 與 `rewrite_pair` 自動進入同一輪，並驗證中間有 `stats` 時會各自執行。用同一份計畫比較拆分及融合 kernel 的候選、選擇結果和規範化輸出。量 window 發現、排程、資料傳輸、kernel 時間與 launch 次數、暫存流量、套用時間與峰值顯存，包含冷啟動和暖跑。
3. **分別量演算法和後端。** 在同一批 windows 上比較逐輸出搜尋與聯合搜尋。再用同機、相同輸入、相同深度上限和牆鐘預算對照 CULS-fast 與 ABC。報告驗證後省下的 AND 數、最終深度、牆鐘時間、峰值顯存及可用 window 比例。小圖可用 CPU，GPU 要在有足夠工作量的圖上展現可重複的端到端收益。大圖同時挑寬圖與窄深圖，以免把圖的大小當成可平行度。 [EPFL benchmarks](https://github.com/lsils/benchmarks)
4. **只擴張量到的瓶頸。** 若候選套用主導，將同一提交語意移到 GPU。若合格 windows 稀少，先改 window 產生。
