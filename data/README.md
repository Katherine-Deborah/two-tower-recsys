# Data

## Source

**MovieLens 25M**
- Homepage: [grouplens.org/datasets/movielens/25m](https://grouplens.org/datasets/movielens/25m/)
- License: research use permitted with citation; redistribution of the raw data is not
- Citation: F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM TiiS 5, 4.

## Stats (raw)

| Metric | Value |
|--------|-------|
| Ratings | 25,000,095 |
| Users | 162,541 |
| Movies | 62,423 |
| Rating scale | 0.5–5.0 (half-star steps) |
| Date range | 1995–2019 |

The training pipeline converts explicit ratings to **implicit feedback**: ratings >= 4.0
count as a positive interaction, then an iterative 5-core filter keeps only users and
items with at least 5 interactions.

## Schema (after `download.sh` conversion)

`data/raw/movielens.parquet`:

| Column | Type | Description |
|--------|------|-------------|
| `user_id` | str | MovieLens user ID |
| `item_id` | str | MovieLens movie ID |
| `rating` | float | 0.5–5.0 star rating |
| `timestamp` | int | Unix seconds |

`data/raw/movies.parquet`:

| Column | Type | Description |
|--------|------|-------------|
| `item_id` | str | MovieLens movie ID |
| `title` | str | Movie title with year |
| `genres` | str | Pipe-separated genres |

`data/raw/genome_scores.parquet` (only used with `--genome`):

| Column | Type | Description |
|--------|------|-------------|
| `item_id` | str | MovieLens movie ID |
| `tag_id` | int | Tag-genome tag ID (1–1128) |
| `relevance` | float | 0–1 relevance of the tag to the movie |

## Download

```bash
bash data/download.sh
```

This saves `data/raw/movielens.parquet`, `data/raw/movies.parquet` and
`data/raw/genome_scores.parquet`.
Raw data files are **not** committed to git (see `.gitignore`).
