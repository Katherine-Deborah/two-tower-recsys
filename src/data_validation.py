import pandas as pd


def validate_interactions(df: pd.DataFrame) -> dict:
    """
    Run a suite of data quality checks on the interactions DataFrame
    (columns: user_id, item_id, rating, timestamp).
    Returns a dict with 'success' (bool) and 'results' (list of check dicts).
    """
    results = []

    def check(name: str, passed: bool, detail: str = "") -> None:
        results.append({"name": name, "passed": bool(passed), "detail": detail})

    # 1. Required columns exist
    required_cols = {"user_id", "item_id", "rating", "timestamp"}
    missing = required_cols - set(df.columns)
    check("required_columns_present", len(missing) == 0, f"missing: {missing}")

    if missing:
        return {"success": False, "results": results}

    # 2. No null user_id
    null_users = df["user_id"].isna().sum()
    check("no_null_user_id", null_users == 0, f"{null_users} nulls")

    # 3. No null item_id
    null_items = df["item_id"].isna().sum()
    check("no_null_item_id", null_items == 0, f"{null_items} nulls")

    # 4. Ratings in [0.5, 5] (MovieLens uses half-star ratings from 0.5)
    bad_ratings = ((df["rating"] < 0.5) | (df["rating"] > 5)).sum()
    check("ratings_in_range", bad_ratings == 0, f"{bad_ratings} out-of-range")

    # 5. Minimum row count
    min_rows = 1_000
    check("min_row_count", len(df) >= min_rows, f"{len(df):,} rows (min {min_rows:,})")

    # 6. No duplicate (user_id, item_id) pairs — dedup must happen upstream
    dup_pairs = df.duplicated(subset=["user_id", "item_id"]).sum()
    check("no_duplicate_user_item_pairs", dup_pairs == 0, f"{dup_pairs} duplicates")

    # 7. timestamp is numeric
    try:
        pd.to_numeric(df["timestamp"])
        check("timestamp_numeric", True)
    except (ValueError, TypeError) as e:
        check("timestamp_numeric", False, str(e))

    # 8. rating dtype is numeric
    check("rating_numeric", pd.api.types.is_numeric_dtype(df["rating"]))

    success = all(r["passed"] for r in results)
    return {"success": success, "results": results}


def print_validation_report(report: dict) -> None:
    print(f"\n{'='*50}")
    print(f"Data Validation: {'PASSED' if report['success'] else 'FAILED'}")
    print(f"{'='*50}")
    for r in report["results"]:
        status = "PASS" if r["passed"] else "FAIL"
        detail = f" — {r['detail']}" if r["detail"] else ""
        print(f"  {status} {r['name']}{detail}")
    print()
