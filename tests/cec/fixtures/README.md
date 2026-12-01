手寫的 binary AIGER，不依賴本專案的匯出器。

- `and_or.aig`：2 PI、2 PO，`o0 = a & b`（literal 6）、`o1 = a | b`（literal 9 = !(!a & !b)）。
- `and_or_symbols.aig`：同一個圖，加上 symbol 表與註解。
- `and_or_swapped.aig`：同一個圖，兩個 PO 對調。
