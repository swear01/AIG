# AIG Improve on GPU

組合邏輯最佳化工具。它讀入 AIGER 格式的 AIG（And-Inverter Graph），寫出功能等價、AND 更少或深度更淺的 AIG，每一步都守住深度上限。

同一支程式有以下用法：

| 程式 | 適合 | 需要 |
| --- | --- | --- |
| `aig` | 幾萬到幾千萬個 AND 的電路。有 `balance`、`rewrite`、`refactor`、`resub`、`fraig`、`rewire` 等單一 pass，也有 `resyn2rs` 等現成流程 | NVIDIA GPU |
| `aig run search` | 最多 20 個輸入的小電路，花時間搜尋整條深度對 AND 數的前緣 | 只用 CPU |
| [`aig run`](docs/run.md) | 用指令或 C++20 編寫流程，超過 20 個輸入以 ABC 做 SAT 證明 | Linux CPU 或 NVIDIA GPU |

在一張 RTX 4090 上，`resyn2` 流程比單執行緒的 [ABC](https://github.com/berkeley-abc/abc) 快約 60 到 500 倍，AND 數相當或更少；兩千三百萬個 AND 的圖約 2 秒跑完。量測方法與逐圖結果見 wiki 的 [Benchmarks](https://github.com/swear01/AIG/wiki/Benchmarks)。

使用說明、指令參考和內部設計見 [wiki](https://github.com/swear01/AIG/wiki)。精確規格見[架構與開發規則](docs/architecture.md)。

## 建置

在 Linux 上開發與測試，需要 GCC 16.2、CUDA Toolkit 13.5、CMake 3.28 以上和 Ninja。

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

`CMAKE_BUILD_TYPE` 沒有預設值，省略時主機端程式不開最佳化。GPU 架構預設是 RTX 40 系列，其他顯示卡要設 `CMAKE_CUDA_ARCHITECTURES`。找不到 `nvcc` 時設 `CUDACXX`。

沒有 GPU 的機器也能建置，需要裝置的測試會回報略過。等價測試在執行時找 `$AIG_ABC` 或 PATH 上的 `abc`，找不到就略過。其他選項見[建置與安裝](https://github.com/swear01/AIG/wiki/Build-and-Install)，CI 用的自架 GPU runner 見 [ci/runner](ci/runner/README.md)。

## 使用

完整建置的互動模式：執行 `build/aig`，一行一條輸入：

```text
read in.aig
resyn2rs
stats
write out.aig
```


[`resyn2rs`](https://github.com/swear01/AIG/wiki/Command-Reference#別名) 是建議的起點，依序執行 13 個 pass，預設每一步都不增加深度；用 `--max-depth D` 可以放寬到 D 層。`stats` 印出 AND 數、深度和前一條指令的時間。

不帶參數時，`aig` 從 stdin 逐行讀指令，每條指令以一行 `ok` 或 `error: <訊息>` 結束。`checkpoint NAME` 和 `restore NAME` 可以記住並回到某個版本，方便從同一張圖比較不同流程。範例、深度上限和顯存設定見[使用方式](https://github.com/swear01/AIG/wiki/Usage)。

## 沒有 GPU 的小型電路

`aig run search` 是內建的多執行緒 CPU 搜尋，適合最多 20 個輸入、幾十到幾千個 AND 的電路。它從一張以上功能相同的 AIGER 出發，隨機搜尋整條深度對 AND 數的前緣。

```sh
cmake -S . -B build-cpu -G Ninja -DAIG_CPU_ONLY=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu
build-cpu/aig run "rewrite -z; resub -K 8" in.aig --out first
build-cpu/aig run examples/run/flow.cpp in.aig --out polish
build-cpu/aig run search start*.aig --out front --cpu-seconds 600 --seconds 900 --threads 4 --seed 1
```

每個前緣深度寫一個 `front/d<深度>.aig`，統計和驗證結果在 `front/summary.json`。流程寫法見[一頁說明](docs/run.md)。預設針對建置主機的指令集編譯，要搬到別台機器時加 `-DAIG_SEARCH_NATIVE=OFF`。做法見[架構](docs/architecture.md#cpu-小型電路搜尋)。

## 讓 LLM 探索流程

`aig` 是一般的命令列程式，不呼叫 LLM。想讓 LLM 自己試流程時，可以用 `tools/explore/` 裡選用的 MCP server：它讓 LLM 持續操作同一個 `aig` 程序，並管理深度上限、預算和最佳結果。用法見 [tools/explore/README.md](tools/explore/README.md)。
