# AIG Improve on GPU

一個從多核 CPU 和 GPU 的工作方式出發設計的組合 AIG 最佳化引擎。第一個研究目標是在固定時間和深度上限下，藉由多輸出重合成找到更小的 AIG。時間預算由外部重複下達改寫指令達成，引擎本身每條指令只跑一輪，結果是確定的。

首版提供 AIG → AIG 最佳化，讀寫 AIGER。AIG 和其他電路表示之間的轉換留到下一階段。

專案以 Linux 為開發、測試與部署平台，使用 C++23、GCC 和 `nvcc`。

[架構與開發規則](docs/architecture.md)定義資料表示、改寫語意、工具鏈和驗收方式。目前處於設計階段。

## 建置

```sh
cmake -S . -B build -G Ninja          # 自動在 PATH 找 g++-16；需 GCC 16.2
cmake --build build
ctest --test-dir build --output-on-failure
```

選項：`-DAIG_ENABLE_CUDA=ON`（nvcc 13.5，不在 PATH 時設 `CUDACXX`）、`-DABC_EXECUTABLE=<abc>`、`-DAIG_ENABLE_CEC_TESTS=OFF`（只給沒有 ABC 的 CI 用）。

## 使用

`aig -f <script>` 跑批次腳本，遇到第一個錯誤就停並以非零狀態退出；`aig` 從 stdin 逐行讀指令（互動模式，錯誤後繼續，EOF 時曾失敗就非零退出）。每條指令結束時印一行 `ok` 或 `error: <訊息>`。目前 `read`／`rewrite`／`rewrite_pair`／`stats`／`write` 尚未接上圖，會回報 `error: not implemented`。
