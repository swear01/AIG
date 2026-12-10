# AIG Improve on GPU

一個在 GPU 上執行的組合 AIG 最佳化引擎。第一個研究目標是在固定時間和深度上限下，藉由多輸出重合成找到更小的 AIG。時間預算由外部重複下達改寫指令達成，引擎本身每條指令只跑一輪。

首版提供 AIG → AIG 最佳化，讀寫 AIGER。AIG 和其他電路表示之間的轉換留到下一階段。

專案以 Linux 為開發、測試與部署平台，使用 C++23、GCC 和 `nvcc`。只有 CUDA 建置，所有指令都在 GPU 上執行。

[架構與開發規則](docs/architecture.md)定義資料表示、改寫語意、工具鏈和驗收方式。使用說明、指令參考、內部設計與效能量測見 [wiki](https://github.com/swear01/AIG/wiki)。

## 建置

```sh
cmake -S . -B build -G Ninja          # 自動在 PATH 找 g++-16；需 GCC 16.2 與 nvcc 13.5
cmake --build build
ctest --test-dir build --output-on-failure
```

需要 CUDA Toolkit 13.5：`nvcc` 不在 PATH、`CUDA_HOME`、`/usr/local/cuda-13.5` 或 `/usr/local/cuda` 時設 `CUDACXX`，找不到時設定步驟就失敗。沒有 GPU 的機器可以建置，需要裝置的測試回報為略過。ABC 不是建置需求：CEC 測試在執行時找 `$AIG_ABC` 或 PATH 上的 `abc`，找不到就略過。

CI 在自架的 GPU runner 上做 CUDA Release 建置並跑完整 `ctest`（含 GPU 與 CEC 測試），runner 的映像與維運方式見 [ci/runner](ci/runner/README.md)。

## 使用

`aig -f <script>` 跑批次腳本，遇到第一個錯誤就停並以非零狀態退出；`aig` 從 stdin 逐行讀指令（互動模式，錯誤後繼續，EOF 時曾失敗就非零退出）。每條指令結束時印一行 `ok` 或 `error: <訊息>`。`aig -t N` 設定 `fraig` SAT 階段的 CPU 執行緒數上限，預設使用程序可用的所有 CPU，也可與 `-f` 一起使用。

探索時可用 `checkpoint NAME` 記住目前的圖，`restore NAME` 回到它（逐位元相同，可重複），`discard NAME` 刪除，`checkpoints` 列出各自佔用的記憶體；`stats` 的 `last_ms` 是前一條指令的牆鐘時間。檢查點留在裝置上，只存與相鄰版本的差異，見[架構](docs/architecture.md)的「檢查點」。

## LLM 流程探索

`tools/explore/` 提供讓 LLM 透過 MCP 工具操作一個互動 `aig` 程序的 driver 與 MCP server，以及給 LLM 的指南。本 repo 不含呼叫 LLM 的程式。用法見 [tools/explore/README.md](tools/explore/README.md)。
