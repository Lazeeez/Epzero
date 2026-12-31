# `epzero-c` — Safe Rust Bindings for Epzero

Safe, zero-Python Rust bindings over Epzero's versioned C11 ABI (`epzero_c.h`), supporting:

- Standalone SIMD HNSW (`Index`) with save/load, layer-0 in-degree stats, and bounded tail repair (`repair_tail`).
- Durable hybrid vector + Okapi BM25 + JSON metadata stores (`Store`) backed by crash-safe CRC32C WALs, including single-lock batch ingestion (`upsert_batch`).

## Linking `libepzero_c`

Download a prebuilt archive from [GitHub Releases](https://github.com/Lazeeez/Epzero/releases) (or build from `engine/` with CMake) and point `EPZERO_LIB_DIR` at the directory containing `libepzero_c.so` / `libepzero_c.dylib` / `epzero_c.lib`:

```bash
export EPZERO_LIB_DIR=/path/to/epzero_c/lib
cargo test
```

## Example

```rust
use epzero_c::{Metric, Store, SyncMode};

let mut store = Store::open("./my_store", 4, Metric::Cosine, 0, 16, 200, SyncMode::Batch, true)?;
store.upsert_batch(
    &[1, 2],
    &[1.0, 0.0, 0.0, 0.0, 0.95, 0.3, 0.0, 0.0],
    4,
    Some(&[Some("error E-1042"), Some("overview doc")]),
    Some(&[Some(r#"{"lang":"en"}"#), Some(r#"{"lang":"en"}"#)]),
)?;
let hits = store.search_hybrid(Some(&[0.95, 0.3, 0.0, 0.0]), Some("E-1042"), 2, 32, 1.0, 2.0, 60.0)?;
assert_eq!(hits[0].label, 1);
```
