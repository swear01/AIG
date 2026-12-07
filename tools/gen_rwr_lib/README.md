# gen_rwr_lib

Generates `src/rwr/rwr_lib.inc` (the 65536-entry NPN table and the 222-class
subgraph library used by `aig_rwr`) from ABC commit
`4669be7aff551411bb05fe724389300818625205`, pinned in `CMakeLists.txt`. The
rwr subgraph array and `Extra_Truth4VarNPN` there are unchanged since
`039f05cb`, the ABC commit CULS-fast `5cb8a9de` uses.

The normal build uses the committed file and does not fetch ABC. To regenerate
and run the ABC comparison tests:

```sh
cmake -S . -B build-gen -DAIG_BUILD_RWR_GEN=ON   # fetches and builds ABC
cmake --build build-gen --target rwr_lib_regen     # rewrites src/rwr/rwr_lib.inc
cmake --build build-gen && ctest --test-dir build-gen -R rwr
```

`-DFETCHCONTENT_SOURCE_DIR_AIG_ABC=<checkout>` uses a local ABC checkout of the
same commit instead of cloning.


## Regenerating the CULS GPU library

Run the converter against a CULS checkout. It validates the NPN mapping against
the ABC table and checks every packed graph's canonical truth table, including
its output polarity.

```sh
python3 tools/gen_rwr_lib/gen_culs_depth_library.py /path/to/CULS src/gpu/depth_library.inc
```
