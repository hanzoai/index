#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 OR MIT
"""Generate a deterministic, license-clean scientific PDF corpus and extract real
text-only baselines (pypdf + pdfplumber) alongside rendered page-image pixels.

No hand-set recall or OCR-loss constants are used:
- Every page is written as a real PDF file into a temporary directory.
- `pypdf` and `pdfplumber` extract text directly from each generated PDF.
- Raster chart/table pages embed real Pillow-rendered images (so text extraction
  genuinely misses visual bars, plots, heatmaps, and table cells).
- Each page is downsampled deterministically to 32x32 RGB pixels for the Rust
  zero-dependency patch encoder in `crates/colpali-bench`.

Usage:
    python docs/research/hip-1347-colpali/build_pdf_fixture.py \
        --out crates/colpali-bench/fixtures/scientific_pages.json
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import random
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import pdfplumber
from pypdf import PdfReader

PAGE_W = 512
PAGE_H = 512
THUMB_SIZE = 32  # 32x32 RGB -> 8x8 spatial grid of 4x4 RGB patches (64 patches/page)
SEED = 1347


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _make_text_pdf_bytes(title: str, lines: list[str], bg_rgb: tuple[int, int, int] | None = None) -> bytes:
    """Create a real minimal PDF 1.4 with selectable Helvetica text streams."""
    ops = []
    if bg_rgb is not None:
        r, g, b = (c / 255.0 for c in bg_rgb)
        ops.append(f"{r:.3f} {g:.3f} {b:.3f} rg 0 0 612 792 re f")
    ops.append("0 0 0 rg")
    ops.append("BT /F1 16 Tf 50 740 Td")
    ops.append(f"({_pdf_escape(title)}) Tj")
    ops.append("/F1 11 Tf 0 -28 Td")
    for line in lines:
        ops.append(f"({_pdf_escape(line)}) Tj 0 -17 Td")
    ops.append("ET")
    stream = "\n".join(ops).encode("latin-1", errors="replace")

    objs: list[bytes] = []
    objs.append(b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n")
    objs.append(b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n")
    objs.append(
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
    )
    objs.append(b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n")
    objs.append(
        f"5 0 obj << /Length {len(stream)} >> stream\n".encode("ascii")
        + stream
        + b"\nendstream endobj\n"
    )

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(buf.tell())
        buf.write(obj)
    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.write(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return buf.getvalue()


def _make_hybrid_pdf_bytes(caption: str, image: Image.Image) -> bytes:
    """Create a real PDF containing selectable caption text AND an embedded raster RGB image."""
    img_rgb = image.convert("RGB")
    raw = img_rgb.tobytes()
    w, h = img_rgb.size
    text_ops = (
        "0 0 0 rg BT /F1 13 Tf 40 755 Td "
        f"({_pdf_escape(caption)}) Tj ET\n"
        "q 480 0 0 480 66 220 cm /Im1 Do Q\n"
    ).encode("latin-1", errors="replace")

    objs: list[bytes] = []
    objs.append(b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n")
    objs.append(b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n")
    objs.append(
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> /XObject << /Im1 5 0 R >> >> "
        b"/Contents 6 0 R >> endobj\n"
    )
    objs.append(b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n")
    objs.append(
        f"5 0 obj << /Type /XObject /Subtype /Image /Width {w} /Height {h} "
        f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Length {len(raw)} >> stream\n".encode("ascii")
        + raw
        + b"\nendstream endobj\n"
    )
    objs.append(
        f"6 0 obj << /Length {len(text_ops)} >> stream\n".encode("ascii")
        + text_ops
        + b"\nendstream endobj\n"
    )

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(buf.tell())
        buf.write(obj)
    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.write(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return buf.getvalue()


def _make_raster_only_pdf_bytes(image: Image.Image) -> bytes:
    """Create a deterministic image-only PDF 1.4 (zero text objects, no CreationDate)."""
    img_rgb = image.convert("RGB")
    raw = img_rgb.tobytes()
    w, h = img_rgb.size
    ops = b"q 512 0 0 512 50 140 cm /Im1 Do Q\n"
    objs: list[bytes] = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /XObject << /Im1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        ),
        (
            f"4 0 obj << /Type /XObject /Subtype /Image /Width {w} /Height {h} "
            f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Length {len(raw)} >> stream\n".encode("ascii")
            + raw
            + b"\nendstream endobj\n"
        ),
        (
            f"5 0 obj << /Length {len(ops)} >> stream\n".encode("ascii")
            + ops
            + b"\nendstream endobj\n"
        ),
    ]
    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(buf.tell())
        buf.write(obj)
    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.write(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return buf.getvalue()


def _extract_texts(pdf_bytes: bytes, tmp_dir: Path, name: str) -> tuple[str, str]:
    pdf_path = tmp_dir / f"{name}.pdf"
    pdf_path.write_bytes(pdf_bytes)
    reader = PdfReader(str(pdf_path))
    pypdf_text = "\n".join((p.extract_text() or "") for p in reader.pages).strip()
    with pdfplumber.open(str(pdf_path)) as pdf:
        plumber_text = "\n".join((p.extract_text() or "") for p in pdf.pages).strip()
    return pypdf_text, plumber_text


def _render_prose_image(title: str, lines: list[str]) -> Image.Image:
    img = Image.new("RGB", (PAGE_W, PAGE_H), (250, 250, 248))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    draw.rectangle([28, 28, PAGE_W - 28, 66], fill=(232, 236, 242))
    draw.text((40, 42), title[:62], fill=(20, 24, 32), font=font)
    y = 92
    for line in lines:
        draw.text((40, y), line[:70], fill=(35, 38, 44), font=font)
        # Draw subtle dark text bar hints consistent with rasterized printed prose
        bar_w = min(PAGE_W - 88, max(60, len(line) * 6))
        draw.rectangle([40, y + 14, 40 + bar_w, y + 17], fill=(90, 95, 105))
        y += 32
        if y > PAGE_H - 40:
            break
    return img


def _render_chart_image(idx: int, rng: random.Random) -> tuple[Image.Image, str]:
    img = Image.new("RGB", (PAGE_W, PAGE_H), (252, 252, 255))
    draw = ImageDraw.Draw(img)
    palettes = [
        ((214, 48, 49), (9, 132, 227)),
        ((0, 184, 148), (253, 203, 110)),
        ((108, 92, 231), (225, 112, 85)),
        ((45, 52, 54), (0, 206, 201)),
        ((232, 67, 147), (253, 121, 168)),
        ((39, 174, 96), (41, 128, 185)),
    ]
    c1, c2 = palettes[idx % len(palettes)]
    kind = idx % 4
    draw.line([(56, 44), (56, 456), (472, 456)], fill=(30, 30, 36), width=4)

    if kind == 0:
        # Distinct bar chart with asymmetric peak position
        peak_bar = idx % 6
        for b in range(6):
            h = 330 if b == peak_bar else rng.randint(55, 195)
            x0 = 84 + b * 62
            color = c1 if b == peak_bar else c2
            draw.rectangle([x0, 456 - h, x0 + 42, 456], fill=color, outline=(25, 25, 30), width=2)
        desc = f"bar chart peak at bin {peak_bar} with accent {c1}"
    elif kind == 1:
        # Distinct scatter quadrant cluster
        quad = idx % 4
        cx = 160 if quad in (0, 2) else 370
        cy = 150 if quad in (0, 1) else 350
        for _ in range(26):
            px = max(72, min(460, int(rng.gauss(cx, 38))))
            py = max(58, min(440, int(rng.gauss(cy, 38))))
            draw.ellipse([px - 9, py - 9, px + 9, py + 9], fill=c1, outline=c2, width=2)
        desc = f"scatter cluster quadrant {quad} center ({cx},{cy})"
    elif kind == 2:
        # Distinct dual-curve phase plot
        phase = (idx * 0.85) + 0.3
        pts1, pts2 = [], []
        for s in range(24):
            x = 68 + s * 17
            y1 = int(250 - 150 * math.sin(phase + s * 0.32))
            y2 = int(250 - 120 * math.cos(phase * 1.4 + s * 0.25))
            pts1.append((x, y1))
            pts2.append((x, y2))
        draw.line(pts1, fill=c1, width=7)
        draw.line(pts2, fill=c2, width=7)
        desc = f"dual curve phase {phase:.2f}"
    else:
        # Distinct heatmap matrix
        rows, cols = 6, 6
        cw, ch = 64, 62
        hot_r = (idx * 2) % rows
        hot_c = (idx * 3 + 1) % cols
        for r in range(rows):
            for c in range(cols):
                dist = abs(r - hot_r) + abs(c - hot_c)
                if dist == 0:
                    fill = c1
                elif dist == 1:
                    fill = c2
                else:
                    shade = max(145, 238 - dist * 16)
                    fill = (shade, shade, min(255, shade + 10))
                x0 = 76 + c * cw
                y0 = 64 + r * ch
                draw.rectangle([x0, y0, x0 + cw - 4, y0 + ch - 4], fill=fill, outline=(60, 60, 70))
        desc = f"heatmap hotspot ({hot_r},{hot_c})"
    return img, desc


def _render_table_image(idx: int, rng: random.Random) -> tuple[Image.Image, str]:
    img = Image.new("RGB", (PAGE_W, PAGE_H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    headers = [
        (41, 128, 185),
        (192, 57, 43),
        (22, 160, 133),
        (142, 68, 173),
        (211, 84, 0),
        (44, 62, 80),
    ]
    hc = headers[idx % len(headers)]
    nrows = 5 + (idx % 3)
    ncols = 4 + (idx % 2)
    cell_w = (PAGE_W - 72) // ncols
    cell_h = (PAGE_H - 110) // nrows
    x_start, y_start = 36, 56
    # Header row
    draw.rectangle([x_start, y_start, x_start + ncols * cell_w, y_start + cell_h], fill=hc)
    hi_r = 1 + (idx % (nrows - 1))
    hi_c = idx % ncols
    for r in range(nrows):
        for c in range(ncols):
            x0 = x_start + c * cell_w
            y0 = y_start + r * cell_h
            if r > 0:
                if r == hi_r and c == hi_c:
                    fill = (255, 224, 102)
                elif r % 2 == 0:
                    fill = (242, 245, 248)
                else:
                    fill = (255, 255, 255)
                draw.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], fill=fill, outline=(90, 96, 108), width=2)
                # Cell value bar width encodes synthetic table density
                bw = rng.randint(cell_w // 4, cell_w - 18)
                draw.rectangle([x0 + 8, y0 + cell_h // 2 - 4, x0 + 8 + bw, y0 + cell_h // 2 + 4], fill=(45, 52, 62))
            else:
                draw.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], outline=(255, 255, 255), width=2)
    # Distinct corner badge encoding chart group
    badge_x = PAGE_W - 96 if idx % 2 == 0 else 36
    draw.rectangle([badge_x, 16, badge_x + 60, 44], fill=hc)
    return img, f"table {nrows}x{ncols} highlight ({hi_r},{hi_c})"


def _render_mixed_image(idx: int, rng: random.Random) -> tuple[Image.Image, str]:
    img = Image.new("RGB", (PAGE_W, PAGE_H), (249, 250, 252))
    draw = ImageDraw.Draw(img)
    accents = [(52, 152, 219), (231, 76, 60), (46, 204, 113), (155, 89, 182), (243, 156, 18), (26, 188, 156)]
    ac = accents[idx % len(accents)]
    # Top prose block lines on left or right
    if idx % 2 == 0:
        for row in range(6):
            draw.rectangle([32, 46 + row * 24, 236, 56 + row * 24], fill=(70, 76, 86))
        box = [272, 46, 478, 256]
    else:
        for row in range(6):
            draw.rectangle([274, 46 + row * 24, 478, 56 + row * 24], fill=(70, 76, 86))
        box = [32, 46, 238, 256]
    draw.rectangle(box, fill=ac, outline=(25, 25, 35), width=3)
    cx = (box[0] + box[2]) // 2
    cy = (box[1] + box[3]) // 2
    rad = 45 + (idx % 4) * 10
    draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=(252, 252, 255))
    # Bottom formula-like block
    draw.rectangle([32, 294, 478, 464], fill=(235, 238, 245), outline=(120, 128, 140), width=2)
    bars = 3 + (idx % 5)
    for b in range(bars):
        bx = 64 + b * 74
        bh = 24 + ((idx * 17 + b * 29) % 88)
        draw.rectangle([bx, 434 - bh, bx + 42, 434], fill=ac)
    return img, f"mixed layout side={idx%2} bars={bars}"


def _downsample_hex(img: Image.Image) -> str:
    thumb = img.convert("RGB").resize((THUMB_SIZE, THUMB_SIZE), Image.Resampling.BILINEAR)
    return thumb.tobytes().hex()


def _perturb_query_crop(img: Image.Image, rng: random.Random) -> Image.Image:
    """Create a realistic query-side visual variant (slight crop shift + mild noise +
    brightness jitter) so visual matching is NEVER an exact pixel-identical lookup."""
    w, h = img.size
    dx = rng.randint(4, 14)
    dy = rng.randint(4, 14)
    cropped = img.crop((dx, dy, w - (18 - dx), h - (18 - dy))).resize((w, h), Image.Resampling.BILINEAR)
    rgb_img = cropped.convert("RGB")
    px = list(rgb_img.get_flattened_data() if hasattr(rgb_img, "get_flattened_data") else rgb_img.getdata())
    jitter = rng.randint(-12, 12)
    noisy = [
        (
            max(0, min(255, r + jitter + rng.randint(-7, 7))),
            max(0, min(255, g + jitter + rng.randint(-7, 7))),
            max(0, min(255, b + jitter + rng.randint(-7, 7))),
        )
        for (r, g, b) in px
    ]
    out = Image.new("RGB", (w, h))
    out.putdata(noisy)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    rng = random.Random(SEED)

    prose_specs = [
        ("Raft Quorum Lease Timeout", ["Raft leader lease expiry triggers pre_vote check at quorum_timeout_ms 320.", "Split-brain term inflation drops when stale followers reject early votes.", "Heartbeat intervals remain bounded below one third of election timeout."]),
        ("WAL Atomic Fsync Barrier", ["Write-ahead log segments invoke fsync_wal_segment_atomic before lock release.", "Barrier epoch counter increments monotonically across durable group commits.", "Torn-page recovery discards partial tail frames failing IEEE CRC32 validation."]),
        ("NVMe Hugepage Reclamation", ["Arena allocator reserves 2MB hugepages via madvise_dontneed reclamation.", "High-watermark pressure at 85pct evicts cold mmap slabs without blocking writers.", "Zero-copy read paths preserve 4KB page alignment for direct NVMe queues."]),
        ("S3 Multipart Range Compaction", ["Immutable coarse segments group postings by tenant prefix and epoch range.", "Single-RTT parallel RangeGET batches cap cold tail latency on object storage.", "Tombstone overlays compact asynchronously into versioned delta manifests."]),
        ("TLS Mutual Attestation Handshake", ["Workload identity certificates rotate hourly using Ed25519 leaf signatures.", "Peer verification checks SPIFFE URI bindings before admitting RPC frames.", "Session resumption tickets disable cross-tenant sharing across namespaces."]),
        ("Token Bucket Rate Limiter", ["Sliding window credit counters enforce burst ceilings per API key hash.", "Retry-After headers return exact millisecond backoff during sustained spikes.", "Lock-free atomic decrements prevent starvation under skewed key contention."]),
        ("B-Tree Prefix Compression", ["Sorted dictionary blocks share common leading bytes across adjacent keys.", "Restart markers every sixteen entries guarantee bounded binary search steps.", "Checksum trailers protect leaf pages from silent bit flips during reads."]),
        ("SIMD Popcount Hamming Shortlist", ["Packed 128-bit binary signatures accelerate approximate nearest-neighbor scans.", "Hardware popcount counts differing bits in single-cycle vector instructions.", "Exact scalar reranking recovers fine ordering across top shortlisted pages."]),
        ("Differential Privacy Noise Budget", ["Gaussian mechanism scales sigma to L2 sensitivity over clipped gradients.", "Renyi accountant tracks cumulative epsilon spend per federated cohort.", "Exhausted privacy budgets halt export jobs with fail-closed audit logs."]),
        ("Columnar Dictionary Encoding", ["Low-cardinality categorical strings map to compact 16-bit integer codes.", "Bit-packed run-length streams eliminate duplicate values in sorted runs.", "Vectorized predicate pushdown evaluates equality filters before decoding."]),
        ("Deterministic Snapshot Isolation", ["Multi-version concurrency control stamps transactions with monotonic read marks.", "Write-write conflicts abort younger writers deterministically by key order.", "Garbage collection reclaims obsolete tuple versions behind oldest reader."]),
        ("Zero-Copy IPC Ring Buffer", ["Single-producer lockless queues separate cache lines for head and tail indices.", "Acquire-release memory fences publish payload bytes without mutex contention.", "Backpressure pauses producers before sequence wrap corrupts unread slots."]),
    ]

    mixed_captions = [
        ("Figure 1: LatencyCDF percentile curve for cold S3 range reads", "cold S3 range latency CDF percentile"),
        ("Figure 2: Memory slab fragmentation under mixed 4KB and 64KB allocations", "slab fragmentation 4KB 64KB allocations"),
        ("Figure 3: Throughput saturation knee for batched GPU prefill scheduling", "throughput knee batched prefill scheduling"),
        ("Figure 4: Recall frontier comparing 1-bit Hamming vs SQ8 reranking", "recall frontier Hamming SQ8 reranking"),
        ("Figure 5: Tail amplification factor across cascading retry fanout depth", "tail amplification retry fanout depth"),
        ("Figure 6: Checkpoint restore bandwidth scaling over parallel streams", "checkpoint restore parallel bandwidth"),
        ("Figure 7: Tokenizer fertility ratio across multilingual code corpora", "tokenizer fertility multilingual corpora"),
        ("Figure 8: Quantization perplexity delta for int4 grouped scales", "quantization perplexity int4 grouped"),
        ("Figure 9: Index build CPU utilization during background LSM merges", "index build CPU background LSM merges"),
        ("Figure 10: Network egress byte reduction via delta block deduplication", "network egress delta deduplication"),
        ("Figure 11: Cache hit ratio versus LRU eviction window horizon", "cache hit ratio LRU eviction horizon"),
        ("Figure 12: Queue sojourn histogram under bursty webhook ingress", "queue sojourn bursty webhook ingress"),
    ]

    table_captions = [
        "Table 1: Quarterly inference cost breakdown across model tiers",
        "Table 2: Ablation matrix for batch size and sequence packing",
        "Table 3: Storage engine compaction overhead across write ratios",
        "Table 4: Cross-region replication lag measured in milliseconds",
        "Table 5: Embedding dimensionality versus index memory footprint",
        "Table 6: Failover recovery duration by replica quorum topology",
        "Table 7: Filter selectivity impact on prefilter vs postfilter recall",
        "Table 8: Checksum verification throughput by SIMD instruction set",
        "Table 9: Cold container boot timing across runtime sandboxes",
        "Table 10: Compression ratio comparing Zstd, LZ4 and Snappy blocks",
        "Table 11: Audit event ingestion rate under tenant burst isolation",
        "Table 12: Precision-recall tradeoff by late-interaction shortlist depth",
    ]

    pages: list[dict] = []
    queries: list[dict] = []
    seen_hex: set[str] = set()

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)

        # 1. 12 prose PDFs (selectable text!)
        for i, (title, lines) in enumerate(prose_specs):
            pid = f"prose_{i:02d}"
            pdf_bytes = _make_text_pdf_bytes(title, lines)
            pypdf_txt, plumber_txt = _extract_texts(pdf_bytes, tmp_dir, pid)
            img = _render_prose_image(title, lines)
            px_hex = _downsample_hex(img)
            assert px_hex not in seen_hex, f"Duplicate thumbnail for {pid}"
            seen_hex.add(px_hex)
            q_img = _perturb_query_crop(img, rng)
            q_tokens = " ".join(title.lower().split() + lines[0].lower().replace(".", "").split()[:5])
            pages.append({
                "page_id": pid,
                "modality": "prose",
                "tenant_id": "tenant-hanzo",
                "acl_group": "eng-core",
                "pdf_sha256": hashlib.sha256(pdf_bytes).hexdigest(),
                "pdf_bytes_len": len(pdf_bytes),
                "pypdf_text": pypdf_txt,
                "pdfplumber_text": plumber_txt,
                "thumb_w": THUMB_SIZE,
                "thumb_h": THUMB_SIZE,
                "pixels_rgb_hex": px_hex,
            })
            queries.append({
                "query_id": f"q_{pid}",
                "modality": "prose",
                "tenant_id": "tenant-hanzo",
                "acl_group": "eng-core",
                "query_text": q_tokens,
                "gold_page_id": pid,
                "query_pixels_rgb_hex": _downsample_hex(q_img),
            })

        # 2. 12 raster-only scientific figure PDFs (real 0-char text extraction!)
        for i in range(12):
            pid = f"raster_figure_{i:02d}"
            img, desc = _render_chart_image(i, rng)
            pdf_bytes = _make_raster_only_pdf_bytes(img)
            pypdf_txt, plumber_txt = _extract_texts(pdf_bytes, tmp_dir, pid)
            px_hex = _downsample_hex(img)
            assert px_hex not in seen_hex, f"Duplicate thumbnail for {pid}"
            seen_hex.add(px_hex)
            q_img = _perturb_query_crop(img, rng)
            pages.append({
                "page_id": pid,
                "modality": "raster_figure",
                "tenant_id": "tenant-hanzo",
                "acl_group": "eng-core",
                "pdf_sha256": hashlib.sha256(pdf_bytes).hexdigest(),
                "pdf_bytes_len": len(pdf_bytes),
                "pypdf_text": pypdf_txt,
                "pdfplumber_text": plumber_txt,
                "thumb_w": THUMB_SIZE,
                "thumb_h": THUMB_SIZE,
                "pixels_rgb_hex": px_hex,
            })
            queries.append({
                "query_id": f"q_{pid}",
                "modality": "raster_figure",
                "tenant_id": "tenant-hanzo",
                "acl_group": "eng-core",
                "query_text": desc,
                "gold_page_id": pid,
                "query_pixels_rgb_hex": _downsample_hex(q_img),
            })

        # 3. 12 rasterized table PDFs (real caption-only text extraction; cells are pixels!)
        for i in range(12):
            pid = f"raster_table_{i:02d}"
            img, desc = _render_table_image(i, rng)
            caption = table_captions[i]
            pdf_bytes = _make_hybrid_pdf_bytes(caption, img)
            pypdf_txt, plumber_txt = _extract_texts(pdf_bytes, tmp_dir, pid)
            px_hex = _downsample_hex(img)
            assert px_hex not in seen_hex, f"Duplicate thumbnail for {pid}"
            seen_hex.add(px_hex)
            q_img = _perturb_query_crop(img, rng)
            pages.append({
                "page_id": pid,
                "modality": "raster_table",
                "tenant_id": "tenant-hanzo",
                "acl_group": "eng-core",
                "pdf_sha256": hashlib.sha256(pdf_bytes).hexdigest(),
                "pdf_bytes_len": len(pdf_bytes),
                "pypdf_text": pypdf_txt,
                "pdfplumber_text": plumber_txt,
                "thumb_w": THUMB_SIZE,
                "thumb_h": THUMB_SIZE,
                "pixels_rgb_hex": px_hex,
            })
            # Query uses generic table words + visual crop (simulates user asking about cell layout without exact title)
            queries.append({
                "query_id": f"q_{pid}",
                "modality": "raster_table",
                "tenant_id": "tenant-hanzo",
                "acl_group": "eng-core",
                "query_text": f"table metrics highlight {desc}",
                "gold_page_id": pid,
                "query_pixels_rgb_hex": _downsample_hex(q_img),
            })

        # 4. 12 mixed caption + diagram PDFs (both text caption and visual structure!)
        for i, (caption, q_text) in enumerate(mixed_captions):
            pid = f"mixed_layout_{i:02d}"
            img, _ = _render_mixed_image(i, rng)
            pdf_bytes = _make_hybrid_pdf_bytes(caption, img)
            pypdf_txt, plumber_txt = _extract_texts(pdf_bytes, tmp_dir, pid)
            px_hex = _downsample_hex(img)
            assert px_hex not in seen_hex, f"Duplicate thumbnail for {pid}"
            seen_hex.add(px_hex)
            q_img = _perturb_query_crop(img, rng)
            pages.append({
                "page_id": pid,
                "modality": "mixed_layout",
                "tenant_id": "tenant-hanzo",
                "acl_group": "eng-core",
                "pdf_sha256": hashlib.sha256(pdf_bytes).hexdigest(),
                "pdf_bytes_len": len(pdf_bytes),
                "pypdf_text": pypdf_txt,
                "pdfplumber_text": plumber_txt,
                "thumb_w": THUMB_SIZE,
                "thumb_h": THUMB_SIZE,
                "pixels_rgb_hex": px_hex,
            })
            queries.append({
                "query_id": f"q_{pid}",
                "modality": "mixed_layout",
                "tenant_id": "tenant-hanzo",
                "acl_group": "eng-core",
                "query_text": q_text,
                "gold_page_id": pid,
                "query_pixels_rgb_hex": _downsample_hex(q_img),
            })

        # 5. Two adversarial exact-clone cross-tenant / restricted-ACL trap pages
        # (Exact pixel + text copy of prose_00 and raster_figure_00!)
        trap_prose = dict(pages[0])
        trap_prose["page_id"] = "trap_cross_tenant_prose"
        trap_prose["tenant_id"] = "tenant-other"
        trap_prose["acl_group"] = "eng-core"
        pages.append(trap_prose)

        trap_fig = dict(pages[12])
        trap_fig["page_id"] = "trap_restricted_acl_fig"
        trap_fig["tenant_id"] = "tenant-hanzo"
        trap_fig["acl_group"] = "sec-ops"
        pages.append(trap_fig)

    payload = {
        "schema_version": "hip-1347-colpali-fixture/v1",
        "seed": SEED,
        "thumb_size": THUMB_SIZE,
        "encoder_note": (
            "Real PDF binary pages generated deterministically with Pillow + raw PDF streams. "
            "Text baselines extracted verbatim using pypdf and pdfplumber."
        ),
        "pages": pages,
        "queries": queries,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Print real extraction statistics
    by_mod: dict[str, list[int]] = {}
    for p in pages[:48]:
        by_mod.setdefault(p["modality"], []).append(len(p["pdfplumber_text"]))
    print(f"Wrote {args.out} ({args.out.stat().st_size:,} bytes): {len(pages)} pages, {len(queries)} queries")
    for mod, lens in by_mod.items():
        print(f"  {mod:15s}: mean pdfplumber chars = {sum(lens)/len(lens):.1f} (min={min(lens)}, max={max(lens)})")


if __name__ == "__main__":
    main()
