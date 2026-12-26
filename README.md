# AIG Improve on GPU

一個在 GPU 上執行的組合 AIG 最佳化引擎。可在深度上限內減少 AND，也能先降低深度，再回收面積。支援單一 pass、多輪搜尋和具名流程。

首版提供 AIG → AIG 最佳化，讀寫 AIGER。AIG 和其他電路表示之間的轉換留到下一階段。

專案以 Linux 為開發、測試與部署平台，使用 C++23、GCC 和 `nvcc`。`aig` 只支援 CUDA 建置。`fraig` 的 SAT 求解以及 `rewire` 的 window 選取與重建使用 CPU。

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

### 用 `resyn2rs` 減少 AND

`resyn2rs` 依序執行 13 步。每一步都以該步開始時的深度為上限。若要讓所有步驟共用同一個上限 D，使用 `resyn2rs --max-depth D`。

四次 `resub` 都允許每個替換最多新增兩個 AND。第一次往扇出方向看兩層。若它比緊接的 `rewrite` 省下更多 AND，後三次就看三層，否則維持兩層。用 `-F` 可將四次的層數固定在 0 到 9 之間，例如 `resyn2rs -F 3`。`-F 0` 關閉可觀察性 don't-care 搜尋。

### 從同一張圖比較兩條流程

把以下內容存成 `compare.aigs`，在 `in.aig` 所在目錄執行 `aig -f compare.aigs`。兩條路線都從 `resyn2rs` 的結果出發，會覆寫同名的 `depth.aig` 和 `area.aig`。

```text
read in.aig
resyn2rs
stats
checkpoint base
rewrite -d -K 6 -C 8 -v
resyn2rs
stats
write depth.aig
restore base
resub -K 8 -N 2
refactor -z
stats
write area.aig
discard base
```

比較三次 `stats`，先排除超出目標深度的結果，再比 AND 數。若第二條路線必須守住基準深度，將第一個 `stats` 的 `depth` 值傳給 `resub --max-depth`。`stats` 的時間只涵蓋前一條指令。選擇 cut 預算與管理顯存見 [Wiki 使用指南](https://github.com/swear01/AIG/wiki/Usage)。

## 沒有 GPU 的小型電路

`aig-search` 是獨立的 CPU 執行檔，適合最多 20 個輸入、幾十到幾千個 AND 的電路。它從一張以上功能相同的 AIGER 出發，隨機搜尋整條深度對 AND 數的前緣。

```sh
cmake -S . -B build-cpu -G Ninja -DAIG_CPU_ONLY=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu
build-cpu/src/search/aig-search --out front --cpu 600 --threads 4 --seed 1 start*.aig
```

每個深度寫一個 `front/<深度>.aig`。預設針對建置主機的指令集編譯，要搬到別台機器時加 `-DAIG_SEARCH_NATIVE=OFF`。做法見[架構](docs/architecture.md#cpu-小型電路搜尋)。

## LLM 流程探索

`tools/explore/` 提供讓 LLM 透過 MCP 工具操作一個互動 `aig` 程序的 driver 與 MCP server，以及給 LLM 的指南。本 repo 不含呼叫 LLM 的程式。用法見 [tools/explore/README.md](tools/explore/README.md)。
