# AIGER fixtures

每份手寫的 ASCII `.aag` 都配一份獨立產生的 binary `.aig`，用來和本專案的匯入匯出互相對照：

| 檔案 | 內容 |
| --- | --- |
| `empty` | 沒有 PI、PO 與 AND |
| `and2` | 單一 AND |
| `const_neg` | 常數 PO、反相 PI／AND、帶常數 fanin 的 AND、註解 |
| `shared_dup` | 共享節點、重複 PO、結構相同的 AND、`x & x`、`x & !x`、懸空 AND |
| `nontopo` | AND 行不是拓撲序、變數編號未排序，附 symbol 與註解 |

binary 檔由 AIGER 1.9.9 的 `aigtoaig` 轉出。athena 沒有安裝這個工具，從原始碼編譯，不執行壓縮檔裡的建置腳本：

```sh
curl -sSfLO https://fmv.jku.at/aiger/aiger-1.9.9.tar.gz
# sha256 1e50d3db36f5dc5ed0e57aa4c448b9bcf82865f01736dde1f32f390b780350c7
tar xzf aiger-1.9.9.tar.gz
gcc -O2 -DNDEBUG -o aigtoaig aiger-1.9.9/aigtoaig.c aiger-1.9.9/aiger.c
for f in *.aag; do ./aigtoaig "$f" "${f%.aag}.aig"; done
```

`redundant.aig` 是 3000 個 AND 的隨機圖，含重複 fanin 對、`x & x`、`x & !x` 與懸空節點。`redundant_abc_rehash.aig` 是 ABC 1.01（athena `/usr/local/bin/abc`）以 `abc -c '&r redundant.aig; &st; &w redundant_abc_rehash.aig'` 產生的結果，作為規範順序的對照。
