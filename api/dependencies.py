import os
from pathlib import Path

import torch

from src.inference import load_model_and_mappings, load_user_history
from src.model import TwoTowerModel
from src.utils import get_device

# Resolved at startup — filled by lifespan handler in main.py
MODEL: TwoTowerModel | None = None
USER2ID: dict[str, int] = {}
ITEM2ID: dict[str, int] = {}
ID2ITEM: dict[int, str] = {}
ALL_ITEM_EMB: torch.Tensor | None = None
MODEL_VERSION: str = "unknown"
ITEM_TITLES: dict[str, str] = {}
POPULAR_ITEMS: list[str] = []  # item_ids ordered by train popularity (cold-start fallback)
USER_HISTORY: dict[int, list[int]] = {}  # user_idx -> train item_idx (exclude-seen)


def _resolve_paths() -> tuple[str, str, str]:
    """
    Prefer env vars, fall back to default artifact paths.
    """
    model_path = os.getenv("MODEL_PATH", "artifacts/models/two-tower-v1.pt")
    mappings_path = os.getenv(
        "MAPPINGS_PATH",
        model_path.replace("models/", "mappings/").replace(".pt", "_mappings.json"),
    )
    history_path = os.getenv(
        "HISTORY_PATH",
        mappings_path.replace("_mappings.json", "_history.parquet"),
    )
    return model_path, mappings_path, history_path


def load_artifacts() -> None:
    global MODEL, USER2ID, ITEM2ID, ID2ITEM, ALL_ITEM_EMB, MODEL_VERSION
    global ITEM_TITLES, POPULAR_ITEMS, USER_HISTORY

    model_path, mappings_path, history_path = _resolve_paths()

    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model artifact not found at {model_path!r}. "
            "Run `make train` first or set MODEL_PATH env var."
        )

    device = get_device()
    MODEL, mappings, ALL_ITEM_EMB = load_model_and_mappings(
        model_path, mappings_path, device
    )
    USER2ID = mappings["user2id"]
    ITEM2ID = mappings["item2id"]
    ITEM_TITLES = mappings["item_titles"]
    POPULAR_ITEMS = mappings["popular_items"]
    ID2ITEM = {v: k for k, v in ITEM2ID.items()}
    USER_HISTORY = load_user_history(history_path)
    MODEL_VERSION = Path(model_path).stem
    print(
        f"[startup] Loaded model {MODEL_VERSION!r} "
        f"({len(USER2ID):,} users, {len(ITEM2ID):,} items, "
        f"history for {len(USER_HISTORY):,} users)"
    )
