# HIP-1347 (`hanzoai/index#23`): Visual Document Retrieval for Scientific PDFs, Figures & Tables (ColPali / ColQwen2)

- **Tracking Issue**: [`hanzoai/index#23`](https://github.com/hanzoai/index/issues/23) (`help wanted`, `bounty`, `research`, `hip-1347`, `p2`)
- **Primary Paper**: Faysse et al., *ColPali: Efficient Document Retrieval with Vision Language Models* (ICLR 2025) — https://proceedings.iclr.cc/paper_files/paper/2025/hash/99e9e141aafc314f76b0ca3dd66898b3-Abstract-Conference.html
- **Canonical Crate**: [`crates/colpali-bench`](../../../crates/colpali-bench) (`Apache-2.0 OR MIT`, `#![forbid(unsafe_code)]`, zero external crate dependencies, added to workspace `Cargo.toml`)
- **Raw Machine-Readable Receipt**: [`results.json`](./results.json) (`schema_version: "hip-1347-colpali-bench/v1"`, `--seed 1347`, `is_projected: false`)
- **Fixture Generator**: [`build_pdf_fixture.py`](./build_pdf_fixture.py) (`Pillow` + `pypdf` + `pdfplumber`)
- **GPU ViDoRe Hook (not run locally)**: [`eval_vidore_colqwen2.py`](./eval_vidore_colqwen2.py)

---

## 1. Primary Reference & License Audit

| Component | Source / License | Commercial / Integration Posture | Notes |
|---|---|---|---|
| **ColPali v1.2** (`vidore/colpali-v1.2`) | PaliGemma-3B base — Gemma Terms of Use (custom, **not** Apache-2.0/MIT) | Avoid for default OSS merges unless PaliGemma terms are explicitly cleared | Original ICLR 2025 paper architecture (`D=128` patch multi-vectors + `MaxSim`) |
| **ColQwen2 v1.0** (`vidore/colqwen2-v1.0`) | Qwen2-VL-2B base — **Apache-2.0** | **Recommended** encoder route behind Enso for Hanzo GPU runners | Same native `D=128` multi-vector `MaxSim` scoring contract |
| **ColSmolVLM** (`vidore/colsmolvlm-*`) | **Apache-2.0** | Lightweight alternative for lower-VRAM nodes | Same late-interaction interface |
| **`crates/colpali-bench`** | **Apache-2.0 OR MIT** | Clean-room pure Rust `std`, zero external crate dependencies | Zero patent-encumbered or GPL code imported |
| **Fixture tooling** (`pypdf`, `pdfplumber`, `Pillow`) | BSD-3-Clause, MIT, HPND/MIT-CMU | Offline fixture generation only; not linked into Rust binary | Used strictly to produce deterministic local PDFs & extract real text baselines |

No upstream model weights, copyrighted PDFs, or third-party Rust crates were bundled.

---

## 2. Falsifiable Hypothesis & What Changed vs. Prior Drafts (#44 / #53)

**Hypothesis**: On mixed scientific PDFs containing raster-only figures and embedded table images, real text-only extraction (`pypdf`/`pdfplumber` -> BM25) loses recall strictly on image-embedded content (`raster_figure` yields `0` characters), whereas a native `D=128` multi-vector visual index recovers visual pages. However, (a) a non-VLM pixel-patch stand-in encoder must fail on plain-text semantic queries (`text_query_to_pixel_negative_control`), and (b) naive unweighted RRF can regress Recall@1 when BM25 emits noisy partial lexical matches on raster-only queries.

Specific engineering flaws addressed relative to prior drafts on `#23`:
1. **No hand-set recall or OCR-loss parameters**: `build_pdf_fixture.py` writes **50 real binary PDFs** (48 unique content pages + 2 exact-clone ACL trap pages) into a temp directory and extracts verbatim text via both `pypdf` and `pdfplumber`.
2. **Workspace integration**: `crates/colpali-bench` is registered in the root workspace `Cargo.toml` and `Cargo.lock` with zero external crate dependencies.
3. **Native `D=128` masked `MaxSim`**: Explicitly tracks `valid_doc_len` so zero-padded slots cannot beat negative patch dot products (regression test `all_negative_patch_scores_ignore_zero_padding`, addressing the fixed-64d/padding gap noted on `crates/rag-eval/src/late_interaction.rs`).
4. **Honest resident RAM accounting**: `binary_plus_sq8_ram_bytes` explicitly sums metadata + `binary_bits` (`16 B/patch`) **and** the full resident `sq8_slab` (`136 B/patch`, `3,200 * 136 = 435,200 B`).
5. **CRC32 trailer excluded from rebuild fingerprint**: `CPAL` v1 `payload_fingerprint` computes IEEE CRC32 strictly over payload bytes (excluding the 4-byte trailer) and separately rejects both payload and trailer bit flips.
6. **Unique gold pages**: Tests assert all 48 content pages have distinct rendered RGB pixels and distinct PDF SHA-256 digests.

---

## 3. Reproducible Commands & Raw Extraction Stats (`is_projected: false`)

```bash
# Regenerate real PDFs and extract pypdf + pdfplumber baselines
python docs/research/hip-1347-colpali/build_pdf_fixture.py \
  --out crates/colpali-bench/fixtures/scientific_pages.json

# Lint, test, and regenerate raw receipt (standalone zero-dep crate verification)
cargo clippy --all-targets --offline -- -D warnings
cargo test --release --offline
cargo run --release --offline --bin colpali-bench -- \
  --output docs/research/hip-1347-colpali/results.json
```

Corpus: **50 pages** (`48` unique authorized `tenant-hanzo`/`eng-core` pages + `2` exact-clone trap pages: `trap_cross_tenant_prose` in `tenant-other` and `trap_restricted_acl_fig` in `sec-ops`), **48 queries** (`12`/modality), `D=128`, `64` patches/page (`3,200` total patches), `shortlist_m=12`, `top_k=5`, seed `1347`.

| Modality | Pages | Mean `pypdf` Chars | Mean `pdfplumber` Chars | Mean PDF Bytes |
|---|---:|---:|---:|---:|
| `prose` | 12 | 254.3 | 254.3 | 900.3 |
| `raster_figure` | 12 | **0.0** | **0.0** | 787,098.0 |
| `raster_table` | 12 | 63.8 | 63.8 | 787,315.8 |
| `mixed_layout` | 12 | 66.7 | 66.7 | 787,318.7 |

---

## 4. Measured Benchmark Results (`results.json`, Windows x64, `--release`)

Build times: `bm25_build_ms = 0.227 ms`, `visual_build_ms = 5.115 ms`.
Pack & RAM footprint (`3,200` patches at `D=128`):
- `fp32_ram_bytes`: `1,644,493 B`
- `binary_plus_sq8_ram_bytes`: `492,493 B` (`3.34x` smaller than FP32; includes `57,293 B` binary+meta + `435,200 B` full SQ8 slab)
- `binary_only_ram_bytes`: `57,293 B` (`28.70x` smaller than FP32 shortlist-only tier)
- `pack_bytes` (`CPAL` v1 on disk): `488,909 B`
- **Drop & Rebuild Parity**: `canonical_crc32 = 0xf033ea7f`, `pack_payload_crc32_before == after == 0xdb88546d`, `bit_exact_bytes = true`, `trailer_excluded_from_fingerprint = true`.

| Engine | Overall R@1 | Overall R@5 | MRR@5 | Avg Query (ms) | Measured RAM (B) | ACL Leaks |
|---|---:|---:|---:|---:|---:|---:|
| `text_bm25_baseline` | 0.604 | 0.625 | 0.615 | 0.0056 | 49,763 | 0 |
| `visual_fp32_maxsim` | **0.854** | 0.958 | **0.893** | 0.3691 | 1,644,493 | 0 |
| `visual_binary_sq8_two_stage` | 0.813 | 0.917 | 0.856 | 0.7973 | 492,493 | 0 |
| `hybrid_rrf_text_visual` (`k=60`) | 0.604 | **0.979** | 0.747 | 0.8007 | 542,256 | 0 |
| `text_query_to_pixel_negative_control` | 0.000 | 0.125 | 0.033 | 0.1791 | 1,644,493 | 0 |

### Per-Modality Recall@1 / Recall@5

| Engine | `prose` | `raster_figure` | `raster_table` | `mixed_layout` |
|---|---:|---:|---:|---:|
| `text_bm25_baseline` | **1.000 / 1.000** | 0.000 / 0.000 | 0.417 / 0.500 | **1.000 / 1.000** |
| `visual_fp32_maxsim` | 0.417 / 0.833 | **1.000 / 1.000** | **1.000 / 1.000** | **1.000 / 1.000** |
| `visual_binary_sq8_two_stage` | 0.333 / 0.750 | **1.000 / 1.000** | 0.917 / 0.917 | **1.000 / 1.000** |
| `hybrid_rrf_text_visual` (`k=60`) | 0.750 / **1.000** | 0.167 / **1.000** | 0.500 / 0.917 | **1.000 / 1.000** |
| `text_query_to_pixel_negative_control` | 0.000 / 0.000 | 0.000 / 0.083 | 0.000 / 0.333 | 0.000 / 0.083 |

### Key Honest Findings & Negative Results
1. **Unweighted RRF hurt R@1 on `raster_figure` (`0.167` vs `1.000`) while pushing overall R@5 to `0.979`**: On raster-only queries, BM25 returned noisy partial lexical matches on unrelated caption/prose pages sharing generic terms (`peak`, `cluster`, `bar`), tying `1/(60+1)` with the top visual hit and losing deterministic lexicographic tie-breaks (`m*`/`p*` before `r*`). Production fusion in `hanzoai/index` should apply score-calibrated weighting or trigger BM25 fusion only when lexical score clears an IDF/confidence margin.
2. **Two-stage binary+SQ8 was slower than FP32 brute force at `N=50` (`0.797 ms` vs `0.369 ms`)**: On a tiny 50-page index, quantize/shortlist/rerank overhead outweighs savings on the 12 shortlisted pages; speedup only accrues once `N` is large enough that Hamming popcount avoids scanning most pages' FP32 slabs.
3. **Non-VLM pixel stand-in encoder fails text-only queries (`0.000` R@1 on prose)**: Confirms a real VLM encoder (`ColQwen2` via Enso) is mandatory before using visual patches for open-vocabulary text queries.

---

## 5. Explicitly Not Run / Limitations & HIP-1347 Recommendation

**Not run locally**:
- Full Hugging Face ViDoRe v1/v2/v3 datasets (`vidore/vidore_v3_physics`, etc.) and neural `ColQwen2` / `ColPali` GPU inference (`torch`, `transformers`, `datasets`, and `colpali_engine` are not installed in the authoring Windows environment; see `eval_vidore_colqwen2.py` for the ready-to-run GPU hook).
- Full `hanzoai/index` workspace build (`milli` pulls external git dependency `bbqueue` which is uncached in offline mode); `crates/colpali-bench` was compiled, clippy-checked (`-D warnings`), and tested cleanly in an isolated offline Cargo package with the exact same `src/`, `tests/`, and `fixtures/`.
- Hanzo hardware runner baseline replay (required before moving from research bounty to core implementation).

**Recommendation for HIP-1347**:
1. Keep **BM25 (`milli`)** as the primary cheap index for selectable text and captions (`0.005 ms`, `1.000` prose R@1).
2. Add an optional **derived, ACL-prefiltered `D=128` masked `MaxSim` visual index** (`CPAL`-style `1-bit` Hamming shortlist + optional S3/NVMe SQ8 rerank slab) strictly for image/figure/table-heavy collections — **not** PaliGemma-based ColPali; route **Apache-2.0 `ColQwen2` / `ColSmolVLM`** embeddings through Enso on GPU workers.
3. Before enabling hybrid fusion globally in `hanzoai/index`, fix the **R@1 unweighted-RRF tie regression** found here and update `crates/rag-eval/src/late_interaction.rs` to mask padded patch lengths (`valid_doc_len`).
