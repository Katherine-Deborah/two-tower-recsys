#!/usr/bin/env bash
# Download MovieLens 25M — 25M ratings, 162K users, 62K movies
# Source: https://grouplens.org/datasets/movielens/25m/
# License: see data/README.md (research use permitted with citation)

set -euo pipefail

OUTDIR="$(dirname "$0")/raw"
mkdir -p "$OUTDIR"

ZIP="$OUTDIR/ml-25m.zip"

if [ ! -f "$ZIP" ]; then
  echo "[download] Fetching MovieLens 25M (~250MB)..."
  curl -L --fail -o "$ZIP" https://files.grouplens.org/datasets/movielens/ml-25m.zip
else
  echo "[download] $ZIP already exists, skipping download."
fi

echo "[download] Extracting..."
unzip -o -q "$ZIP" -d "$OUTDIR"

echo "[download] Converting CSV -> parquet..."
python - <<'EOF'
import pandas as pd

raw = "data/raw"

ratings = pd.read_csv(
    f"{raw}/ml-25m/ratings.csv",
    dtype={"userId": str, "movieId": str, "rating": "float32", "timestamp": "int64"},
)
ratings = ratings.rename(columns={"userId": "user_id", "movieId": "item_id"})
ratings.to_parquet(f"{raw}/movielens.parquet", index=False)
print(f"Saved {len(ratings):,} ratings -> {raw}/movielens.parquet")

movies = pd.read_csv(f"{raw}/ml-25m/movies.csv", dtype={"movieId": str})
movies = movies.rename(columns={"movieId": "item_id"})
movies.to_parquet(f"{raw}/movies.parquet", index=False)
print(f"Saved {len(movies):,} movies -> {raw}/movies.parquet")

genome = pd.read_csv(
    f"{raw}/ml-25m/genome-scores.csv",
    dtype={"movieId": str, "tagId": "int32", "relevance": "float32"},
)
genome = genome.rename(columns={"movieId": "item_id", "tagId": "tag_id"})
genome.to_parquet(f"{raw}/genome_scores.parquet", index=False)
print(f"Saved {len(genome):,} genome scores -> {raw}/genome_scores.parquet")
EOF

echo "[download] Done."
