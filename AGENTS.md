# 給 agent 與貢獻者的規則

- 權威規格是 [docs/architecture.md](docs/architecture.md)。改到行為時，同一個 PR 更新它。
- 批次最佳化一律走 `aig run "指令" INPUT` 或 `aig run flow.cpp INPUT`。長時間搜尋是 `aig run search`，不另建執行檔。互動模式和流程共用 `src/run/include/run/commands.hpp`；不支援的指令或旗標必須報錯，不可偷換其他操作。
- `-DAIG_CPU_ONLY=ON` 建置 Linux 上的 `aig run`、`tools/step_check` 和主機端測試，不需 CUDA，也不下載東西。互動模式需要 CUDA。所有正式結果都必須由主程序對照原始輸入檔驗證。
- 需要 CUDA 裝置的測試用 `aig_add_gpu_test`（或 `aig_require_device`）註冊，沒有裝置時回報略過；需要 ABC 的測試在找不到 `$AIG_ABC` 或 PATH 上的 `abc` 時回報略過。
- 使用說明在 [GitHub wiki](https://github.com/swear01/AIG/wiki)。wiki 只記兩件事：怎麼用這個工具，以及它內部怎麼實作；不記 PR 歷史、逐 PR 的量測或決策紀錄。它描述 `main` 現在的樣子，必須跟著 `main` 走。

## Wiki 必須跟著 PR 更新

改到 CLI、行為或結果的 PR，合併前要更新 wiki。wiki 是獨立的 repo（`https://github.com/swear01/AIG.wiki.git`），直接 clone、修改、push，並在 PR 說明裡寫出改了哪些頁面；不需要改 wiki 時寫明原因。

| 改了什麼 | 要更新的頁面 |
| --- | --- |
| 指令、旗標、預設值、輸出格式、別名 | `Command-Reference`、該指令的頁面；用 `tools/wiki/command-help.sh build/aig > Command-Help.md` 重新產生 `Command-Help` |
| 協定、`stats`、檢查點、`tools/explore` 的 driver 或 MCP 工具 | `Usage`、`LLM-Interface`、`Command-Checkpoints` |
| 演算法、資料表示、提交或深度控制、記憶體配置、設計原則 | `Architecture`、`Architecture-Passes` |
| 建置需求、CMake 選項、測試 | `Build-and-Install` |
| 品質或速度（AND、深度、時間、顯存）的目前結果 | 只改 `Benchmarks`，並更新頁首的 commit 與日期；指令頁和內部設計頁不放數字 |

wiki 是公開的：不要寫入個人資訊、帳號、金鑰、機器名稱或本機路徑。
