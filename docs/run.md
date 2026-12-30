# aig run：CPU 與 GPU 批次流程

**CPU 離線手冊**　`aig run --help` 列出 CPU 指令，`aig run --help resub` 等列用途、旗標、範圍與預設；`aig run --help manual` 顯示[完整手冊](cpu-run.md)，含 Builder 與逐閘 API、輸入輸出和結束碼。輸入是現成的 .aig 或 .aag，不是函數。搜尋設定的每一項說明見 `aig run search --settings`。

`resub` 的 -K 限制切割葉數，-N 限制新增 AND 數，-F 是判定不影響輸出的扇出層數，-l 保留根的層級。`rewrite -C` 限制每個節點考慮的切割數。`restructure --noise` 對面積估計乘上隨機係數。搜尋預設使用 opening=2、ladder=0.5、rebuild=0.2、rebuild_between=0.5、rebuild_trees=0.5、polish=0.3、pause=1。

在範例目錄執行下面三行。每行都是獨立的例子；重跑請換一個輸出目錄。
從原始碼建置時，在 Linux 使用 CUDA 建置；只需要 CPU 時加 `-DAIG_CPU_ONLY=ON`，執行檔在建置目錄，範例在 `examples/run/`，把 `tests/gpu/fixtures/iwls_ex277_before_resub.aig` 複製為 `demo.aig`。

```sh
./aig run 'resyn2rs' demo.aig --out first
./aig run flow.cpp demo.aig --out polish
./aig run epochs.cpp demo.aig --epochs 3 --seed 7 --out search
```

**選裝置。** 例如 `./aig run 'rewrite -z; resub -K 8' demo.aig --gpu --out gpu-front`。也可指定 `--cpu`。省略時只在開始時選一次：整串指令都支援 GPU 且偵測到 CUDA 時沿用 GPU，否則選能執行整串的 CPU。兩邊都不支援整串就報錯。動態 C++ 預設 CPU，使用 `--gpu` 可讓 `w.run` 在 GPU 執行；逐閘操作及內建 `search` 只支援 CPU。強制的裝置不可用或執行出錯就報錯，不換裝置。`summary.json` 的 `device`、`reason` 和 `steps` 記錄選擇和實作。

**看結果。** 打開輸出目錄的 `summary.json`，看 `status`、`error` 和 `results`。頂層 `cpu_seconds` 包括主程序和子程序，含編譯及驗證。指令名稱、旗標拼錯時不會建立輸出目錄，可直接改正再跑。每筆有深度、AND 數、檔名與驗證結果。起點也參賽；如果另一張電路不比它深、AND 也不比它多，就只留較好的那張。每個深度最多一個 `d深度.aig`。逾時、崩潰會回傳非零，仍輸出已驗證的結果。沒指定 `--out` 時用 `front`，不覆寫舊電路或摘要。

**改流程。** 第一個位置參數以 `.cpp` 結尾才當成流程檔。指令字串依序對每個輸入檔跑同一串指令、自動保留最後結果。改寫 C++ 時，編譯和載入都由工具做；最小的檔案是：

```cpp
#include <aig/flow.hpp>
AIG_FLOW(my_flow) {
  auto w = flow.worker(flow.seed);
  for (auto c : flow.starts()) {
    auto d = w.run(c, "balance; rewrite -z; resub -K 8");
    if (d.ands() <= c.ands()) flow.keep(d);
    else flow.keep(c);
  }
}
```

- `c` 可以複製，`w.run` 回傳新電路，不改原圖。字串常數在編譯時檢查指令和旗標，動態字串用 `std::string` 或 `aig::text("resub -K %d", k)`；每串最多 4096 bytes。迴圈、條件直接寫 C++。
- CPU 支援 `balance`、`rewrite [-z] [-C 1..64]`、`refactor [-z] [-N 5..12]`、`resub [-K 4..12] [-N 0..2] [-F 0..9] [-z] [-l]`、`fraig`、`restructure [--goal 深度] [--noise 0..10]`、`resyn2rs`。CPU 的 `restructure --goal` 可填絕對深度、相對目前深度的 `+N`／`-N` 或 `none`；`--max-depth` 是硬上限。
- GPU 沿用互動模式的全圖指令和旗標，如 `rewrite --rounds 2`、`restructure -K 4`、`restructure --area` 和 `fraig`。兩種裝置的 `restructure` 預設以深度為目標，`--area` 改以面積為目標。結果的 AND 數和深度不一定相同。
- 逐閘修改：`w.load(d)` 後可呼叫 `w.shrink(d.depth())`、`w.deepen(目標深度)`、`w.shake(次數)`。用 `flow.keep(w.save())` 送出。每個流程至少要成功送出一次。
- `--epochs N` 時，每輪最後呼叫 `flow.epoch()`；只有完整的輪次才算。指令字串自動重複 N 輪。固定 `--seed`（預設 1）可重跑用同一亂數來源的流程，不保證任意 C++ 都可重現。

**長時間搜尋。** `./aig run search demo.aig --threads 4 --cpu-seconds 300 --seconds 510 --seed 7 --set patience=600 --out long`。預設 1 個執行緒、`--epoch-ms 500`（每輪的估計工作量）、`--max-depth 64`。限時搜尋不等交換完成，每次改善前緣就送交主程序。即使 `settings.epochs_done` 為 0，仍會保留截止前收齊並對原圖驗證通過的改善。若只有起點，`settings.improved` 為 `false`，終端也會明說；時間用完仍是正常結束。每次交換才計入一整輪；`--epochs N` 可固定交換次數。用 `./aig run search --settings` 列出所有可用設定。搜尋跑完時間預算是正常結束，設定固定輪數卻未跑完則報錯。

**限制。** 可給多個同功能、同 PI/PO 順序的組合 AIGER，以第一個原檔為準。最多 20 個輸入時比對所有輸入組合。`--cpu` 指裝置。CPU 的 `resub` 和寬圖上的 `restructure` 在工作量夠大時自動使用最多四核，指令字串與 C++ 的 `w.run` 相同；摘要 `steps[].threads` 記錄這一步使用的最大執行緒數。搜尋仍由各核心獨立搜尋。預設 `--seconds 60` 實際秒，可另限 `--cpu-seconds N`，先到先停。只計截止前主程序收齊的結果。預設 `--memory-mib 4096`，還受機器與 cgroup 可用記憶體限制；20 輸入的單份真值表每閘約 128 KiB，啟動前會連同暫存空間一起估算。

**超過 20 個輸入。** 全圖指令先用隨機模擬找反例，再由 ABC 以 FRAIG + SAT 對照原圖（整批另限 30 秒）。摘要 `settings.proof_seconds` 和 `proof_verified` 記錄證明時間與通過數。未證明的電路只放在 `unproven/`，不進正式前緣。看摘要的 `unproven[].reason`：`abc_missing` 請設 `AIG_ABC` 或讓 PATH 找到 `abc`；`timeout` 是整批逾時；`undecided` 是 ABC 沒給結論；`abc_failed` 請查錯誤輸出。CPU fraig、逐閘修改、search 只接受最多 20 個輸入。

**執行環境。** 流程編譯只從 `/usr/bin:/bin` 找系統 g++，需支援 C++20，和建置工具本身用的 GCC 16.2 分開（另限 30 秒編譯），只帶入該檔及內建標頭。指令字串和內建搜尋不需要編譯器。預設用 Landlock 與 seccomp 限制檔案和連網，無法啟用就報錯。只在已隔離的環境用 `--no-sandbox` 關閉檔案和網路限制。這不是完整的安全沙箱，請只跑信任的程式。
