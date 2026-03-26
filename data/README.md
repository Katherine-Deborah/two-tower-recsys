# Data

## Source

**Amazon Reviews 2023 — Video Games (5-core subset)**
- Repository: [McAuley-Lab/Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)
- License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Paper: *Towards Open-World Recommendation with Knowledge Augmentation from Large Language Models* (McAuley Lab, UCSD, 2023)

## Stats (Video Games 5-core)

| Metric | Value |
|--------|-------|
| Reviews | 857,517 |
| Users | 98,908 |
| Items (ASINs) | 26,355 |
| Sparsity | 99.97% |
| Rating scale | 1–5 stars |
| Date range | 1999–2023 |
| Avg reviews / user | 8.7 (median 6) |
| Avg reviews / item | 32.5 (median 12) |

5-core means every user and item has at least 5 reviews.

## Schema

| Column | Type | Description |
|--------|------|-------------|
| `rating` | float | 1.0–5.0 star rating |
| `title` | str | Review title |
| `text` | str | Review body |
| `images` | list | Review images (URLs) |
| `asin` | str | Item ASIN (Amazon Standard ID) |
| `parent_asin` | str | Parent product ASIN |
| `user_id` | str | Anonymised user ID |
| `timestamp` | int | Unix milliseconds |
| `helpful_vote` | int | # helpful votes |
| `verified_purchase` | bool | Verified purchase flag |

## Download

```bash
bash data/download.sh
```

This saves `data/raw/reviews.parquet`. The raw data file is **not** committed to git (see `.gitignore`).
