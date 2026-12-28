# `colpali-bench` (`HIP-1347` / `hanzoai/index#23`)

Zero-dependency, pure-Rust `std` (`#![forbid(unsafe_code)]`, `Apache-2.0 OR MIT`) benchmark harness for native `D=128` ColPali/ColQwen2-compatible visual page retrieval against a real text-only BM25 baseline extracted from deterministic PDF files (`pypdf` + `pdfplumber`).

## What This Measures (and What It Does Not)
- **Measured locally (offline, `is_projected: false`)**:
  - Real binary PDF generation & verbatim `pypdf`/`pdfplumber` text extraction (zero hand-set OCR-loss or recall constants).
  - Native `D=128` masked `MaxSim` (explicitly rejecting zero-padding corruption on all-negative patch scores).
  - 1-bit binary Hamming/popcount shortlist (`16 B/patch`) + resident SQ8 rerank (`136 B/patch`, fully counted in `measured_ram_bytes`).
  - Honest negative control feeding pure text n-gram queries to the pixel-patch stand-in encoder.
  - `CPAL` v1 binary pack integrity with IEEE CRC32 trailer excluded from rebuild fingerprint.
  - Fail-closed tenant/ACL prefilter verified against exact-clone trap pages (`0` leaks).
- **Not run locally**: neural `ColPali` / `ColQwen2` GPU inference on full Hugging Face ViDoRe datasets (see `docs/research/hip-1347-colpali/eval_vidore_colqwen2.py`).

## Commands

```bash
# Optional: regenerate real-PDF fixture (requires Pillow, pypdf, pdfplumber)
python docs/research/hip-1347-colpali/build_pdf_fixture.py \
  --out crates/colpali-bench/fixtures/scientific_pages.json

# Verify offline build, clippy, and tests
cargo fmt -p colpali-bench -- --check
cargo clippy -p colpali-bench --all-targets --offline -- -D warnings
cargo test -p colpali-bench --release --offline

# Generate machine-readable benchmark receipt
cargo run -p colpali-bench --release --offline --bin colpali-bench -- \
  --output docs/research/hip-1347-colpali/results.json
```

See [`docs/research/hip-1347-colpali/README.md`](../../docs/research/hip-1347-colpali/README.md) for full methodology, license audit, raw tables, and HIP-1347 recommendation.
