# LLM 流程探索

讓 LLM 開著一個互動 `aig --backend gpu` 程序，逐條下單輪指令、讀統計、用 checkpoint 分支，組出比固定腳本（resyn2）更好的流程。找到的流程可以用 `aig -f` 原樣重播。

## 組成

| 檔案 | 用途 |
| --- | --- |
| `aigdriver.py` | 包裝一個 `aig` 程序：送指令、解析 `ok`／`error:`／`stats`、逾時即終止程序、每條指令各自拿 GPU 鎖、JSONL trace、checkpoint、`replay()`。每步時間取引擎的 `last_ms`；檢查點用引擎的 `checkpoint`／`restore`／`discard`，記憶體取 `checkpoints` 清單。 |
| `mcp_server.py` | MCP stdio server（不依賴 SDK），把 driver 包成工具：`run`、`status`、`checkpoint`、`restore`、`discard`、`show_flow`、`write`。`run` 每條指令回報 AND／深度相對前一狀態的變化與引擎時間，最後附上最佳狀態、剩餘預算（含已用百分比）和進度（最佳 AND 數在已用引擎時間每四分之一處的值、上次刷新最佳是幾條指令前）。`status`、`checkpoint`、`restore` 附上檢查點樹（父節點是流程為其最長前綴的檢查點）和記憶體。最佳狀態另存成引擎檢查點 `best`（LLM 可以 restore，不能覆寫或刪除）。`explore.py` 結束 LLM 前透過控制用 unix socket（設定裡的 `control_socket`）要求把這張圖寫成 `best_state.aig`；不能等到關閉時才寫，因為 claude 要 MCP server 停止後約 1 秒就強制結束它，大圖來不及寫完。`best.json` 記最佳流程（含 `peak_checkpoint_bytes`），`progress.json` 記預算用量與刷新次數給 `explore.py` 判斷。 |
| `objective.py` | 目標：`ands`（深度不超過上限下最少 AND）或 `adp`（AND × 深度）。 |
| `explore.py` | 一次實驗：跑 resyn2 基準、以 `claude -p` 無頭啟動 LLM、重播最佳流程、暖跑計時、選出結果、ABC `&cec` 驗證。 |
| `fake_aig.py`、`test_explore.py` | 不需要 LLM 與 GPU 的測試（`ctest -R explore_driver_test`）；設 `AIG_BINARY` 時另測真的執行檔。 |

## 執行

```sh
tools/explore/explore.py --binary build/aig --graph ~/aig-bench-real/in/b19.aig \
    --out runs --max-turns 30 --engine-budget-ms 15000
```

- `--depth D` 是每個 pass 的 `--max-depth`（省略時查輸入目錄旁的 `MANIFEST.md`）；LLM 沒寫 `--max-depth` 時由 driver 補上。
- `--target-depth` 是目標的深度上限：`resyn2`（預設，等於 resyn2 鏈跑出的深度）、`cap` 或數字。只有不超過它的狀態才算最佳。
- 預算：`--engine-budget-ms`（引擎指令時間合計）、`--max-commands`、`--max-turns`（LLM 回合，另換算成工具呼叫上限）、`--max-budget-usd`。用完時 `run` 回 `STOP`。
- `--model` 預設 `claude-sonnet-5-5`。LLM 只拿到這個 MCP server 的工具（`--tools ""`、`--strict-mcp-config`、`--setting-sources ""`），自訂 system prompt，不帶 CLAUDE.md 或其他設定。
- `--prompt-extra TEXT` 附加到給 LLM 的提示後面。
- LLM 提早收尾時不接受：`claude -p` 以 stream-json 輸入執行，同一個程序（MCP server 和引擎 session 都還活著）可以再收訊息。LLM 結束一輪後，只要預算還沒用完，就送一則訊息告訴它剩多少預算、目前最佳，請它從檢查點分支繼續。以下情況接受結束：任一預算用完；上一次續跑整段都沒有刷新最佳（視為收斂）；或已續跑 `--max-nudges` 次（預設 10，只是保險）。`llm.json` 的 `segments` 記每段的回合、累計費用、引擎時間與刷新次數。
- `--replay-attempts N`（預設 5）：GPU pass 不保證可重現，流程裡偏緊的 `--max-depth` 重跑時可能失敗，`aig -f` 遇錯即停，所以重播失敗會重試並在 `summary.json` 記下失敗次數。
- `--flow FILE` 跳過 LLM，直接重播、計時、驗證一個流程。

每次執行在 `--out` 下建立 `<graph>-<時間>/`：`trace.jsonl`（每條指令的指令、結果、AND、深度、引擎時間、鎖等待、檢查點記憶體、當下流程）、`best.json`、`progress.json`、`best_flow.aigs`、`replay.aigs`（可直接 `aig --backend gpu -f`）、`llm.json`（回合數、費用、續跑訊息、每段紀錄、LLM 的總結）、`summary.json`。

結果圖取探索時保存的最佳狀態（`best_state.aig`）和重播結果中目標分數較好的一個（`summary.json` 的 `final.source`），只對它跑 `&cec`。GPU pass 不保證可重現，重播可能落在別處，甚至超過深度上限；保存的狀態就是 LLM 看到的那張圖。`--keep-aig` 保留兩張圖。

## 注意

- GPU 鎖（預設 `/tmp/aig-ge-gpu.lock`）每條指令各拿一次，LLM 思考時不佔鎖。
- 引擎時間預算含第一條 GPU 指令的 CUDA 初始化（約 0.2 s）；`summary.json` 的 `warm_ms` 是同一程序第二次跑整個流程的時間。
- 執行檔必須有 `checkpoint` 系列指令（`checkpoints` 不認得就直接報錯），`stats` 必須帶 `last_ms`。GPU 上的檢查點是裝置上的差異紀錄，不是整張圖的複本。
- GPU pass 不保證可重現，重播結果可能和探索時差幾個 AND 或幾層深度；報告以 `final` 為準，流程只作為可重播的紀錄。
