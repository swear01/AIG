# 給 agent 與貢獻者的規則

- 權威規格是 [docs/architecture.md](docs/architecture.md)。改到行為時，同一個 PR 更新它。
- 使用說明在 [GitHub wiki](https://github.com/swear01/AIG/wiki)。wiki 描述工具現在是什麼、怎麼用，必須跟著 `main` 走。

## Wiki 必須跟著 PR 更新

改到 CLI、行為或結果的 PR，合併前要更新 wiki。wiki 是獨立的 repo（`https://github.com/swear01/AIG.wiki.git`），直接 clone、修改、push，並在 PR 說明裡寫出改了哪些頁面；不需要改 wiki 時寫明原因。

| 改了什麼 | 要更新的頁面 |
| --- | --- |
| 指令、旗標、預設值、輸出格式 | `Command-Reference`、該指令的頁面；用 `tools/wiki/command-help.sh build/aig > Command-Help.md` 重新產生 `Command-Help` |
| 協定、`stats`、檢查點、`tools/explore` 的 driver 或 MCP 工具 | `Usage`、`LLM-Interface`、`Command-Checkpoints` |
| 品質或速度（AND、深度、時間、顯存） | `Benchmarks` 與受影響的指令頁，註明量測日期與 commit |
| 建置需求、CMake 選項、測試 | `Build-and-Install`、`Development` |
| 重大設計決策 | `Decision-Log`，附日期、理由與 PR |

wiki 是公開的：不要寫入個人資訊、帳號、金鑰、機器名稱或本機路徑。
