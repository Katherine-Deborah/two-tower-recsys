import os
from pathlib import Path

import torch

from src.inference import load_model_and_mappings
from src.model import TwoTowerModel

# Resolved at startup — filled by lifespan handler in main.py
MODEL: TwoTowerModel | None = None
USER2ID: dict[str, int] = {}
ITEM2ID: dict[str, int] = {}
ID2ITEM: dict[int, str] = {}
ALL_ITEM_EMB: torch.Tensor | None = None
MODEL_VERSION: str = "unknown"


def _resolve_paths() -> tuple[str, str]:
    """
    Prefer env vars, fall back to default artifact paths.
    """
    model_path = os.getenv(
        "MODEL_PATH",
        "artifacts/models/two-tower-v3.pt",
    )
    mappings_path = os.getenv(
        "MAPPINGS_PATH",
        "artifacts/mappings/two-tower-v3_mappings.json",
    )
    return model_path, mappings_path


def load_artifacts() -> None:
    global MODEL, USER2ID, ITEM2ID, ID2ITEM, ALL_ITEM_EMB, MODEL_VERSION

    model_path, mappings_path = _resolve_paths()

    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model artifact not found at {model_path!r}. "
            "Run `make train` first or set MODEL_PATH env var."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MODEL, USER2ID, ITEM2ID, ALL_ITEM_EMB = load_model_and_mappings(
        model_path, mappings_path, device
    )
    ID2ITEM = {v: k for k, v in ITEM2ID.items()}
    MODEL_VERSION = Path(model_path).stem
    print(f"[startup] Loaded model {MODEL_VERSION!r} ({len(USER2ID):,} users, {len(ITEM2ID):,} items)")
