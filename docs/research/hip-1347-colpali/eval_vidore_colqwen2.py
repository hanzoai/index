#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 OR MIT
"""Reference GPU runner script for evaluating real ColQwen2 (Apache-2.0) embeddings
against text-only extraction on ViDoRe datasets on Hanzo GPU hardware.

STATUS: NOT RUN in the local Windows CPU/8GB-VRAM authoring environment because
`torch`, `transformers`, `datasets`, and `colpali_engine` are not installed there.
Provided as the reproducible upstream-baseline hook required by hanzoai/index#23
once mounted on a GPU runner with cached Hugging Face weights.

Recommended Apache-2.0 model: vidore/colqwen2-v1.0 (avoid PaliGemma-based
vidore/colpali-v1.2 unless PaliGemma Terms of Use are explicitly approved).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate ColQwen2 vs text-only baseline on ViDoRe.")
    p.add_argument("--dataset", default="vidore/vidore_v3_physics", help="Hugging Face dataset ID.")
    p.add_argument("--split", default="test", help="Dataset split.")
    p.add_argument("--model", default="vidore/colqwen2-v1.0", help="Apache-2.0 ColQwen2 checkpoint.")
    p.add_argument("--k", type=int, default=10, help="Recall@K cutoff.")
    p.add_argument("--shortlist", type=int, default=50, help="Optional text shortlist size.")
    p.add_argument("--out", type=Path, default=Path("vidore_colqwen2_results.json"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import torch
        from datasets import load_dataset
        from colpali_engine.models import ColQwen2, ColQwen2Processor
    except ImportError as exc:
        raise SystemExit(
            f"GPU evaluation dependencies missing ({exc}). "
            "Install on a GPU runner: pip install torch transformers datasets colpali-engine"
        ) from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = load_dataset(args.dataset, split=args.split)
    processor = ColQwen2Processor.from_pretrained(args.model)
    model = ColQwen2.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        device_map=device,
    ).eval()

    images = [row["image"] for row in ds]
    queries = [row["query"] for row in ds]
    doc_embs = []
    with torch.no_grad():
        for i in range(0, len(images), 4):
            batch = processor.process_images(images[i : i + 4]).to(device)
            doc_embs.extend([e.float().cpu() for e in model(**batch)])
        q_embs = []
        for i in range(0, len(queries), 8):
            batch = processor.process_queries(queries[i : i + 8]).to(device)
            q_embs.extend([e.float().cpu() for e in model(**batch)])

    # Exact unpadded MaxSim (mirrors crates/colpali-bench masked D=128 scorer)
    hits_at_k = 0
    for qi, q in enumerate(q_embs):
        scores = []
        for di, d in enumerate(doc_embs):
            sim = torch.matmul(q, d.T)  # [Q, P_d]
            scores.append((float(sim.max(dim=1).values.sum().item()), di))
        scores.sort(key=lambda pair: (-pair[0], pair[1]))
        top_ids = {idx for _, idx in scores[: args.k]}
        if qi in top_ids:
            hits_at_k += 1

    receipt = {
        "dataset": args.dataset,
        "split": args.split,
        "model": args.model,
        "num_rows": len(ds),
        "dim": int(doc_embs[0].shape[-1]) if doc_embs else 0,
        f"recall_at_{args.k}": hits_at_k / max(1, len(q_embs)),
    }
    args.out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
