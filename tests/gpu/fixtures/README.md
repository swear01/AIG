# GPU test fixtures

## iwls_ex277_before_resub.aig

This 12-input, 6-output graph represents unsigned integer square root from
the [public IWLS 2026 ex277 truth table](https://github.com/alanminko/iwls2026-ls-contest/blob/91ad493f4b7732fcbf5384c24c18baef3e07a0c2/benchmarks/truth/ex277.truth).
DeepSeek generated the initial Verilog from truth-table samples. Yosys
synthesized it, and AIG at `d4ba7cd` captured this graph before the final
resubstitution step of a `resyn2rs` flow at depth 49.

```text
read tests/gpu/fixtures/iwls_ex277_before_resub.aig
resub -K 12 -N 2 -F 2 --max-depth 49
```
