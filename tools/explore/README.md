# LLM 流程探索

提供讓 LLM 開著一個互動 `aig` 程序，逐條下單輪指令、讀統計、用 checkpoint 分支，組出比固定腳本（resyn2）更好的流程。找到的流程可以透過 `aig` 的 stdin 逐行重播，第一個錯誤就停止。AIG repo 只提供給 LLM 用的介面，不含任何呼叫 LLM 的程式；啟動 LLM、續跑與評估的 runner 在 repo 外的另一個專案。LLM 要知道的指令、成本與提示文字見 [LLM_GUIDE.md](LLM_GUIDE.md)。

`aig` 本身是一般的 CLI，自己寫腳本或互動操作都不需要這個目錄。MCP server 是包在外面的一層，解決 LLM 直接用 shell 時的三個問題：每次呼叫都重開程序，圖和檢查點就沒了；沒有人替它守預算和深度上限；最佳結果要自己記得存。`run` 接受所有會改圖的最佳化指令，其他操作由各自的工具提供。

## 組成

| 檔案 | 用途 |
| --- | --- |
| `aigdriver.py` | 包裝一個 `aig` 程序：送指令、解析 `ok`／`error:`／`stats`、逾時即終止程序、每條指令各自拿 GPU 鎖、JSONL trace、checkpoint、`replay()`。每步時間取引擎的 `last_ms`；檢查點用引擎的 `checkpoint`／`restore`／`discard`，記憶體取 `checkpoints` 清單。 |
| `mcp_server.py` | MCP stdio server（不依賴 SDK），把 driver 包成工具：`run`、`status`、`checkpoint`、`restore`、`discard`、`show_flow`、`write`。`run` 每條指令回報 AND／深度相對前一狀態的變化與引擎時間，最後附上最佳狀態、剩餘預算（含已用百分比）和進度（最佳 AND 數在已用引擎時間每四分之一處的值、上次刷新最佳是幾條指令前）。`status`、`checkpoint`、`restore` 附上檢查點樹（父節點是流程為其最長前綴的檢查點）和記憶體。最佳狀態另存成引擎檢查點 `best`（LLM 可以 restore，不能覆寫或刪除）。runner 結束 LLM 前透過控制用 unix socket（設定裡的 `control_socket`）要求把這張圖寫成 `best_state.aig`；不能等到關閉時才寫，因為 claude 要 MCP server 停止後約 1 秒就強制結束它，大圖來不及寫完。`best.json` 記最佳流程（含 `peak_checkpoint_bytes`），`progress.json` 記預算用量與刷新次數給 runner 判斷。 |
| `objective.py` | 目標：`ands`（深度不超過上限下最少 AND）或 `adp`（AND × 深度）。 |
| `fake_aig.py`、`test_explore.py` | 不需要 GPU 的測試（`ctest -R explore_driver_test`）；設 `AIG_BINARY` 時另測真的執行檔。 |

## Runner

`explore.py` 與一切呼叫 LLM 的程式（`claude -p`、provider／model 選擇、API key）不在這個 repo，放在 repo 外的另一個專案，用 `AIG_REPO` 或 `--aig-repo` 指到這個 repo 後 import `aigdriver.py`、`objective.py` 並啟動 `mcp_server.py`。runner 要做的事：

- 跑 resyn2 基準，寫好 MCP 設定，把 `mcp_server.py` 當 MCP server 交給 LLM（只開這些工具）。
- LLM 結束一輪後讀 `progress.json`，預算未用完就送續跑訊息；收斂（上一次續跑沒有刷新最佳）、預算用完或超過續跑上限才接受結束。
- 結束 LLM 前透過控制 socket 要求寫出 `best_state.aig`。
- 重播最佳流程（`aigdriver.replay`，GPU pass 不保證可重現，要重試並記失敗次數）、暖跑計時，結果取 `best_state.aig` 與重播中目標分數較好的一個，用 ABC `&cec` 驗證。

每次執行目錄含 `trace.jsonl`（每條指令的指令、結果、AND、深度、引擎時間、鎖等待、檢查點記憶體、當下流程）、`best.json`、`progress.json`、`config.json`。

## 注意

- driver 的 GPU 鎖（`lock_path`，runner 通常設 `/tmp/aig-ge-gpu.lock`）每條指令各拿一次，LLM 思考時不佔鎖。
- 引擎時間預算含第一條 GPU 指令的 CUDA 初始化（約 0.2 s）。
- 執行檔必須有 `checkpoint` 系列指令（`checkpoints` 不認得就直接報錯），`stats` 必須帶 `last_ms`。檢查點是裝置上的差異紀錄或完整副本（`storage=delta|full|live`）。
- GPU pass 不保證可重現，重播結果可能和探索時差幾個 AND 或幾層深度；報告以 `final` 為準，流程只作為可重播的紀錄。
