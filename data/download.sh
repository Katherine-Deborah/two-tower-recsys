#!/usr/bin/env bash
# Download Amazon Reviews 2023 — Video Games 5-core subset
# Source: https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023
# License: CC BY 4.0 (see data/README.md)

set -euo pipefail

OUTDIR="$(dirname "$0")/raw"
mkdir -p "$OUTDIR"

echo "[download] Fetching Video Games 5-core reviews..."

python - <<'EOF'
from datasets import load_dataset
import pandas as pd
import os

out = "data/raw"
os.makedirs(out, exist_ok=True)

reviews = load_dataset(
    "McAuley-Lab/Amazon-Reviews-2023",
    "raw_review_Video_Games",
    split="full",
    trust_remote_code=True,
)

df = reviews.to_pandas()
df.to_parquet(f"{out}/reviews.parquet", index=False)
print(f"Saved {len(df):,} reviews → {out}/reviews.parquet")
print(f"Columns: {list(df.columns)}")
print(df.dtypes)
EOF

echo "[download] Done."
