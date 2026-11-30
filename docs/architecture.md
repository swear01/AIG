# AIG Improve on GPU 架構

## 範圍與研究問題

首版是獨立的組合 AIG 最佳化工具，讀寫 AIGER，保留 PI／PO 的順序與對應。第一個演算法在最多 6 個輸入、2 個輸出的子圖內一起搜尋兩個輸出的接法，目標是在相同時間與深度限制下，比逐輸出改寫省更多 AND。ABC 負責全圖等價驗證，也提供 CPU baseline。對外先交付一個 AIGER 到 AIGER 的執行檔。 [AIGER](https://fmv.jku.at/aiger/) · [Berkeley ABC](https://github.com/berkeley-abc/abc)

CULS-fast `main` 的 `5cb8a9de` 已有 GPU 選擇和套用 rewrite 的路徑，作為效能 baseline。聯合重合成本身已有先例，本專案要驗證的是有界候選搜尋能否在 GPU 上以低成本擴展，且收益能留到完整電路。 [CULS-fast PR #79](https://github.com/swear01/CULS-fast/pull/79) · [Boolean Rewriting Strikes Back](https://people.eecs.berkeley.edu/~alanmi/publications/2022/aspdac22_rwr.pdf) · [eSLIM](https://doi.org/10.4230/LIPICS.SAT.2024.23)

## 一套改寫語意

每輪執行同一個流程。

```text
唯讀 AIG → 選 windows → 產生並評估候選 → 選可共存的替換 → 建立下一版 AIG
```

CPU 單核、多核和 GPU 共用資料定義、評分、驗證及寫入規則。後端只決定如何切批、執行和儲存工作。同一搜尋設定、固定 tie-break 和同一份輸入應產生相同的選擇及規範化輸出。改變搜尋預算可以改變結果，實驗必須記錄設定。

首版用 CPU 單核跑完整流程，建立易追蹤的參考結果。多核與 GPU 接上同一個候選評估介面。套用先用同一個 CPU 實作，之後再依同一組測試將選擇與套用移到 GPU。CPU 參考實作也能在沒有 GPU 的環境重現錯誤。

## 中間表示

| 表示 | 決定 | 用途與代價 |
| --- | --- | --- |
| AIGER | 作為檔案邊界 | 保留與 ABC、CULS 的互通。匯入轉成運算用陣列，匯出重建合法的 AIGER 編號。 |
| AIG SoA | 首版的圖表示 | 以兩條 fanin literal 陣列和有序 PI／PO 表表示 DAG。32-bit literal 的最低位記反相，節點 0 表示常數 false。快照內 ID 穩定。輸出允許常數、PI、反相和重複引用。指標式節點會增加跨裝置搬運與間接讀取，先用索引。 |
| Window 與 truth table | 批次運算資料 | 包含快照版本、有序輸入、全部外接輸出和內部節點。最多 6 個輸入可用 `uint64_t` 表示一個輸出的完整真值表。統一 bit order，小於 6 輸入時比較前遮掉未使用的 bits。 |
| 替換描述 | 首版的局部 IR | 用拓撲有序的二輸入 AND 列表及輸出 literal 描述替換。引用只指向邊界輸入、常數或前面已定義的區域節點，可帶反相。兩個輸出可引用同一個中間節點。候選只占一份小描述，通過選擇後才配置全圖節點。 |
| CIRCT／MLIR | 互通和未來排程的候選 | CIRCT 已有 `synth.aig.and_inv` 和 synthesis pipeline，可以評估匯入匯出。若將來需要表達並轉換多個可組合流程，再衡量用既有 dialect 或加一層 IR 的價值。 |
| LLVM IR | Clang/LLVM 對照組的編譯表示 | 在 Clang 對照組中用來觀察內聯、特化及目標機器最佳化。引擎以 C++ 函式組成流程，自行管理圖拓撲、分析失效及批次套用。 |

AIG 的 fanout count、level、拓撲與 cut 是針對快照計算的資料。結果帶快照版本。首版遇到圖更新就重算所需分析，接下來依量測逐項加入有明確失效條件的重用。自訂 MLIR dialect 或 LLVM JIT 要等到有具體的排程或特化，且端到端能穩定省時才採用。 [CIRCT Synth](https://circt.llvm.org/docs/Dialects/Synth/)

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

每個新演算法先加一個最小重現 fixture，再以短迭代合入。原型開始後，每個 PR 的快速檢查跑 CPU 單核與多核的核心測試、AIGER roundtrip 和小圖 CEC。改到 GPU 時，用下節「目前可重現的 CUDA 建置」編譯並執行最小 host/device 測例，再比對同一批 fixtures 的 GPU 結果，並對變更的執行路徑做記憶體檢查。改到工具鏈時，再用候選組合執行同一套驗證，通過後才更新固定版本。Clang 對照組在做效能比較前也跑同一個 host/device 測例。對照測試直接保存失敗的 AIG、參數和種子，讓修正可以用小案例重跑。跨電路的效能 sweep 留給會影響執行行為的變更。單核、多核和 GPU 的輸出差異應能定位到某一輪、某個 window 和候選。

## 語言與工具鏈

| 選項 | 首版決定 |
| --- | --- |
| C++23 + GCC + nvcc | Linux 預設工具鏈。CPU 端及 CUDA host code 用 GCC，CUDA kernel 用 `nvcc`。主機用具所有權的型別管理資源，AIGER 解析與 CUDA 呼叫可用 `std::expected` 回傳錯誤。CPU 和 GPU 共用同一份候選評估原始碼，kernel 介面使用定寬索引、長度及可直接搬運的資料。 |
| Clang/LLVM + Clang CUDA | 編譯器對照。CPU 比較 GCC 16.2 與 Clang。GPU 比較固定 `-ccbin` 的 `nvcc` 與 Clang CUDA，兩組共用 CUDA Toolkit、GPU 目標、候選工作量和 kernel 原始碼。 |
| Rust host + CUDA C++ | Rust 對 host 資源管理有優勢，會多出 FFI、建置和跨邊界測試。若未來有獨立的 host 元件，再重新評估。 |
| Rust to NVPTX | 可作獨立工具鏈試驗。官方 PTX 路徑涉及 `no_std`、nightly 和額外 linker，先等 C++ 版本有固定可重跑的比較對象。 |

- **CPU-only 建置**固定採用 **GCC 16.2** 和 C++23。 [GCC 16 發行紀錄](https://gcc.gnu.org/gcc-16/)
- **目前可重現的 CUDA 建置**採用 GCC 15.2 + CUDA Toolkit 13.3.1。valkyrie 上的 Ubuntu 26.04.1、`nvcc` 13.3.73、NVIDIA driver 595.91.07 與 RTX 4090 已通過最小測試。編譯旗標為 `--std=c++23 -ccbin /usr/bin/g++-15 -gencode arch=compute_89,code=sm_89`，host 端能用 `std::expected`，共用函式在 CPU 和 GPU 的結果一致。CUDA 13.3 支援 C++23，該版的 host compiler 支援到 GCC 15.x。 [CUDA 13.3 Release Notes](https://docs.nvidia.com/cuda/archive/13.3.0/cuda-toolkit-release-notes/index.html) · [CUDA 13.3 Linux host compiler 支援表](https://docs.nvidia.com/cuda/archive/13.3.0/cuda-installation-guide-linux/index.html#host-compiler-support-policy)
- **CUDA 升級目標**為 GCC 16.2 + CUDA Toolkit 13.5。先在目標 server 跑通同一個 host/device 測例，再固定通過的 GCC、Toolkit、driver 與 GPU 架構。 [NVIDIA CUDA 功能版本紀錄](https://docs.nvidia.com/cuda/cuda-features-archive/index.html) · [Linux host compiler 支援表](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html#host-compiler-support-policy)

Clang/LLVM 對照組先核對候選與輸出一致，再量 kernel 時間和端到端成本，並記錄兩組的 host compiler 與版本。kernel 計時量裝置執行時間，端到端計時包含 host 工作。各輪也記錄候選數及成功提交數，用來決定 kernel fusion 或資料搬運是否值得做。 [Clang CUDA](https://llvm.org/docs/CompileCudaWithLLVM.html) · [LLVM NVPTX](https://llvm.org/docs/NVPTXUsage.html) · [Rust NVPTX](https://doc.rust-lang.org/stable/rustc/platform-support/nvptx64-nvidia-cuda.html)

## 實作順序與效能門檻

1. **打通單核。** 完成 AIGER 匯入匯出和一個雙輸出 window 的重寫。用 CEC 驗等價，測到確實有跨輸出的新共用，也能正確拒絕會破壞共享節點或深度的候選。
2. **平行化候選評估。** 同一份 windows 和候選預算，跑單核、多核與 GPU。比較相同的候選、選擇結果和規範化輸出。量 window 發現、排程、資料傳輸、kernel、套用與峰值顯存，包含冷啟動和暖跑。
3. **分別量演算法和後端。** 在同一批 windows 上比較逐輸出搜尋與聯合搜尋。再用同機、相同輸入、相同深度上限和牆鐘預算對照 CULS-fast 與 ABC。報告驗證後省下的 AND 數、最終深度、牆鐘時間、峰值顯存及可用 window 比例。小圖可用 CPU，GPU 要在有足夠工作量的圖上展現可重複的端到端收益。大圖同時挑寬圖與窄深圖，以免把圖的大小當成可平行度。 [EPFL benchmarks](https://github.com/lsils/benchmarks)
4. **只擴張量到的瓶頸。** 若候選套用主導，將同一提交語意移到 GPU。若合格 windows 稀少，先改 window 產生。若 LLVM 特化能穩定降低端到端成本，再考慮讓流程的部分設定進入編譯表示。
