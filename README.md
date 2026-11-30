# AIG Improve on GPU

一個從多核 CPU 和 GPU 的工作方式出發設計的組合 AIG 最佳化引擎。第一個研究目標是在固定時間和深度上限下，藉由多輸出重合成找到更小的 AIG。

首版提供 AIG → AIG 最佳化，讀寫 AIGER。AIG 和其他電路表示之間的轉換留到下一階段。

專案以 Linux 為開發、測試與部署平台，使用 C++23、GCC 和 `nvcc`。

[架構與開發規則](docs/architecture.md)定義資料表示、改寫語意、工具鏈和驗收方式。目前處於設計階段。
