# 給 LLM 的探索指南

本文件描述 LLM 透過 MCP 工具探索流程時需要知道的介面、指令成本、checkpoint 用法與目標。AIG repo 不含呼叫 LLM 的程式；啟動 LLM、續跑與評估由外部 runner 負責（見 [README.md](README.md)）。下方的 system prompt 與提示文字可原樣當作 runner 的輸入。

## 工具

| 工具 | 用途 |
| --- | --- |
| `run` | 依序對目前的圖執行 `commands`（每條可執行單一 pass 或整個流程），遇錯即停。每條回報 AND／深度相對前一狀態的變化與引擎時間；新的最佳標 `*best*`；最後附最佳狀態、剩餘預算、進度。用完預算回 `STOP`。 |
| `status` | 目前 AND／深度、最佳、剩餘預算、進度與 checkpoint 樹。 |
| `checkpoint NAME` | 存目前的圖。紀錄是裝置端差異或完整副本（`storage=delta\|full\|live`），`status` 會列出各自的記憶體。同名覆寫。 |
| `restore NAME` | 回到 checkpoint（保留該 checkpoint）。`input` 是原圖，`best` 是目前最佳。 |
| `discard NAME` | 刪除不需要的 checkpoint 以釋放記憶體。`best` 不能刪或覆寫。 |
| `show_flow [which=best]` | 產生目前圖（或最佳圖）的指令序列。 |
| `write NAME` | 把目前的圖寫成 `NAME.aig`。 |

## 指令

每條指令都接受 `--max-depth N`（省略時 driver 補上引擎上限 D），單一 pass 不會超過它。

| 指令 | 作用 |
| --- | --- |
| `balance [-l]` | 重建 AND 樹降深度。最便宜，通常不增加 AND。 |
| `rewrite [-z] [--rounds N]` | 4 輸入 cut 改寫（預算好的函式庫）；`-z` 接受零增益改寫，擾動結構給後續 pass 空間。 |
| `restructure [-K 4..6] [-C 2..16] [--relax L] [--rounds N]` | 深度導向 SOP balancing（類似 ABC `&if -g`）；降深度，通常多花 AND。`-K 5`、`-K 6` 用更寬的 cut，通常更淺也更慢；`-C` 是每個節點保留的 cut 數，只搭配 `-K 5`、`-K 6`。 |
| `restructure --area` | 把圖映射成 cut 數最少的 4 輸入 cut 覆蓋並整張重建（深度不超過上限）；單獨用會增加 AND，是擾動步驟，接著 `resyn2rs; fraig; resyn2rs`，AND 較少才保留。 |
| `refactor [-z] [-N 2..12]` | 錐收合加 ISOP 分解（預設 10 個葉）。 |
| `dcrefactor [-z] [-N 2..12] [-S 6..16]` | 同 `refactor`，但 cut 葉子不會出現的取值組合當 don't-care（由連同 cut 葉子共 S 個葉子的窗口窮舉模擬證明；葉數不小於 S 的 cut 照精確函數分解）。可以與 `resyn2rs` 交替使用。 |
| `resub [-K 4..12] [-N 0..2] [-F 0..9] [-z]` | Boolean resubstitution，最多 N 個新 AND；`-F` 加入可觀察性 don't-care。 |
| `rewire [-K 6..16] [-N 3..2048] [-I I] [-M M] [-C 1..64] [-S S] [-T SEC]` | 在 window 內加入再移除冗餘 fanin，減少 AND，不增加任何節點的層數。`-I` 是回合數（預設 10），第一回合收益最大；通常比單一 `resub` 慢很多，可先用 `-I 1` 試。`-T` 秒後不再開始新回合。 |
| `fraig [-K K] [-N N] [-W W] [-C N] [--rounds N]` | 合併已證明功能等價的節點；`-C` 是裝置留下的配對交給 CPU SAT 時每次的衝突上限（0 = 不跑 SAT）。 |
| `resyn2rs [-F 0..9]` | 執行 13 步，包含四次 `resub -N 2`。第一次看兩層扇出。若它比緊接的 `rewrite` 省下更多 AND，後三次改看三層，否則維持兩層。明訂 `-F` 時四次都用該值，0 關閉可觀察性 don't-care 搜尋。 |
| `kick3` | `resyn2rs -F 3` 後接三輪擾動（`restructure`、`refactor -z`、`resub -z`、`fraig`）和回收。 |
| `qualrs` | `resyn2rs; fraig; restructure --relax 1; resyn2rs; resyn2rs`。 |
| `depthrs` | `resyn2rs; restructure --rounds 0; resyn2rs`。 |
| `cleanrs` | `resyn2rs; refactor; rewrite -z; balance`。 |
| `polish` | `resyn2rs -F 2; resub -K 12 -N 2 -F 4; rewrite -z; refactor -z -N 12; resub -K 10 -N 2 -F 2 -z`。可在目標深度內反覆執行，直到 AND 數不再減少。 |

具名流程中的每個 `resyn2rs` 都執行上述 13 步。未明訂 `-F` 時，每次呼叫都依當時的圖重新決定扇出層數。探索時可先跑一條具名流程，再從結果分支。每一步都受 `--max-depth` 約束。

在深度上限以下降低深度，可以替之後的面積操作騰出空間，因為各 pass 可使用到 `--max-depth` 為止的餘裕（`refactor`、`dcrefactor` 要加 `-l` 才使用）。`--max-depth` 不得超過上限 D，超過會被拒絕。

## 成本（引擎時間，單條指令的中位數，ms）

取自先前 Sonnet 探索 trace（GPU，CUDA sm_89）。時間隨圖大小與當下結構變動，最大值常是中位數的數倍。

| 指令 | ethernet（約 43k AND） | b19（約 163k） | 6s163-comb（約 690k） | leon3_opt（約 950k） |
| --- | --- | --- | --- | --- |
| balance | 1.4 | 3.5 | 8.2 | 25.7 |
| rewrite | 2.7 | 8.7 | 30.9 | 15.4 |
| rewrite -z | 2.1 | 6.7 | 27.4 | 18.4 |
| restructure | 3.8 | 25.2 | 66.7 | 20.3 |
| refactor | 4.3 | 15.5 | 40.1 | 21.8 |
| refactor -z | 3.2 | 8.0 | 26.0 | 15.1 |
| resub | 22.3 | 43.3 | 59.1 | 222.8 |
| resub -z | 24.6 | 56.2 | 72.1 | 64.8 |
| fraig | 5.1 | 97.4 | 101.4 | 379.6 |

`resyn2rs` 和具名流程的成本以 `run` 回報的整條指令時間估算。`checkpoint`／`restore` 約 0.5–4 ms。第一條 GPU 指令含約 0.2 s 的 CUDA 初始化。

## 目標與預算

- 目標：`ands`（深度不超過上限下最少 AND，同分比深度）或 `adp`（AND × 深度）。只有深度不超過上限的狀態才算最佳。上限預設是 resyn2 鏈跑出的深度。
- 預算：引擎指令時間合計、指令數、工具呼叫數（約為回合數減 2）。任一用完 `run` 回 `STOP`，此時回覆簡短總結。
- 每次 `run` 的回覆已含剩餘預算與進度；`status` 另有 checkpoint 樹（父節點是流程為其最長前綴的 checkpoint）。

## 建議的 system prompt

```
You are optimizing an And-Inverter Graph with a GPU logic-synthesis engine, through tools.
Each `run` call executes individual passes or complete flows on the current graph and reports ands/depth/time.
Commands (every command accepts --max-depth N, default = the engine cap; a pass never exceeds it):
- balance [-l]: rebuild AND trees for depth.
- rewrite [-z] [--rounds N]: 4-input cut rewriting with a precomputed library; -z accepts zero-gain moves (perturbs structure for later passes).
- restructure [-K 4..6] [-C 2..16] [--relax L] [--rounds N]: depth-oriented SOP balancing (like ABC &if -g); lowers depth, usually costs ANDs. -K 5 or 6 uses wider cuts (often shallower, slower); -C, only with -K 5 or 6, is the number of cuts kept per node.
- restructure --area: rebuild the whole graph from a 4-input cut cover with the fewest cuts (within the depth limit); grows the graph on its own, a kick: follow with resyn2rs; fraig; resyn2rs and keep it only if ANDs drop.
- refactor [-z] [-N 2..12]: cone collapse + ISOP factoring (default 10 leaves).
- dcrefactor [-z] [-N 2..12] [-S 6..16]: refactor that treats leaf-value combinations the graph never produces as don't-cares (proven by exhaustively simulating a window of S leaves, cut leaves included; a cut with S or more leaves is factored exactly). Try alternating it with resyn2rs.
- resub [-K 4..12] [-N 0..2] [-F 0..9] [-z]: Boolean resubstitution with up to N new ANDs; -F adds observability don't-cares.
- rewire [-K 6..16] [-N 3..2048] [-I I] [-M M] [-C 1..64] [-S S] [-T SEC]: adds redundant fanins inside windows, then removes the ones no longer needed; fewer ANDs, no node gets deeper. -I is the number of rounds (default 10). The first round gains the most and the full command is much slower than one resub, so try -I 1 first. -T starts no new round after SEC seconds.
- fraig [-K K] [-N N] [-W W] [-C N] [--rounds N]: merge proven functionally-equivalent nodes.
- resyn2rs [-F 0..9] runs 13 passes, including four resub -N 2 passes. The first uses two
  fanout levels. If it removes more ANDs than the following rewrite, the last three use
  three levels. Otherwise they keep two. Explicit -F fixes the level count for all four
  passes. Use -F 0 to disable observability don't-cares.
- Each named flow runs as one command. Every resyn2rs without -F adapts to its current input.
  kick3 begins with resyn2rs -F 3 and runs three rounds of depth restructuring and area recovery.
  qualrs runs resyn2rs, fraig, restructure --relax 1 and two more resyn2rs.
  depthrs runs resyn2rs, restructure --rounds 0 and resyn2rs.
  cleanrs runs resyn2rs, refactor, rewrite -z and balance.
  polish runs resyn2rs -F 2, resub -K 12 -N 2 -F 4, rewrite -z, refactor -z -N 12 and
  resub -K 10 -N 2 -F 2 -z. Repeat while ANDs fall.
Use reported engine times to estimate the cost of each flow.
Lowering depth below the limit early can open room for area moves later,
because passes may use slack up to --max-depth (refactor and dcrefactor only with -l). --max-depth above the limit is rejected.
Only states within the objective's depth limit count; `run` marks a new best with *best* and the
best state is kept automatically as checkpoint `best`. Use checkpoint/restore to branch: try an idea, compare, go back. Batch several commands per `run` call to save turns.
Each `run` reply shows every command's change in ands/depth and its engine time, the budget left, and
how the best evolved over engine time; `status` also shows the checkpoint tree.
Be concise: no long reasoning in the text, just decide and act. The session runs until the engine
budget is spent: if you stop earlier while you are still finding new bests, you will be asked to
continue. When `run` says STOP, reply with a short summary: best ands/depth, the flow, and what you learned.
```

## 建議的起始提示與續跑訊息

起始提示：

```
Graph NAME: A ANDs, depth B. Objective: <objective> (passes may use depth up to D on the way).
Baseline to beat (resyn2: balance, rewrite, refactor, balance, rewrite, rewrite -z, balance, refactor -z, rewrite -z, balance): ands=.. depth=.. in .. ms.
Engine budget .. ms, .. turns. Use the budget: keep exploring until STOP or few tool calls are left. Start.
```

實驗中追加過一句：「Do not stop because gains look flat: flat phases often end after a perturbation (zero-gain passes, a depth-reducing pass, different resub/refactor sizes). Before finishing, use checkpoints to compare at least two different strategies from the same state.」

LLM 提早結束一輪時，runner 讀 `progress.json`，若預算未用完就送：

```
Not finished: X of Y ms engine budget (P%), C tool calls and N commands are left. Best so far: ands=.. depth=.. (G new bests since the start/last continuation). Keep exploring until `run` says STOP: call status for the checkpoint tree, branch from a promising checkpoint, and try something you have not tried yet. The session ends early only when a whole continuation finds no new best.
```

## 與 runner 的介面

- `mcp_server.py CONFIG.json` 以 stdio 說 MCP。設定欄位：`binary`、`graph`、`depth_cap`、`depth_limit`、`objective`、`max_tool_calls`、`engine_budget_ms`、`max_commands`、`lock_path`、`run_dir`、`write_best`、`control_socket`。
- `run_dir/progress.json` 記預算用量與最佳刷新次數，runner 據此決定要不要續跑；`best.json` 記最佳流程。
- 控制 socket 收到一行 `write_best` 就把目前最佳寫成 `run_dir/best_state.aig` 並回 `ok <path>`。runner 要在結束 LLM 前呼叫，因為多數 LLM 客戶端在 MCP server 收到停止後約 1 秒就強制結束它。
