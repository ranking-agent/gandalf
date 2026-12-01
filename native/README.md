# gandalf_native

Optional compiled kernels for gandalf's response building, written in Rust
with [PyO3](https://pyo3.rs) and built with [maturin](https://www.maturin.rs).

**gandalf runs the same without them.**  `gandalf.search.lookup` imports
`gandalf_native` if it is installed and otherwise uses its own Python, which
builds exactly the same responses (`tests/test_native.py` checks that, byte
for byte; it is skipped when the module is not installed).

## What it does

Both kernels serve `_single_path_json`, which writes a query's plain results
(no inferred subclass edges) as JSON:

| Function | Replaces | Needs |
|---|---|---|
| `build_edges` | `_minimal_edge` / `_full_edge` per distinct edge (edges with `source_record_urls` stay in Python) | an `EdgePropertyStore` graph |
| `write_results` | encoding node IDs and joining the results' JSON | memory-mapped node and edge IDs (`node_ids.bin`, `edge_ids.bin`) |

On the synthetic medium graph, large lookups run 1.3-1.6x faster end to end
with them, and `_single_path_json` 2.1-2.5x faster.

## Building

Needs a Rust toolchain (1.75+).  The wheel uses the stable ABI, so one build
serves CPython 3.10 and later.

```bash
pip install maturin
cd native
maturin develop --release        # into the active virtualenv
# or: maturin build --release   # a wheel in target/wheels/
```

`gandalf.search.lookup._NATIVE` switches the kernels off at run time (for
A/B runs); it is True whenever the module imports.
