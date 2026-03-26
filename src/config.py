from dataclasses import dataclass, field


@dataclass
class Config:
    # Data
    data_path: str = "data/raw/reviews_5core.parquet"
    min_interactions: int = 5  # 5-core filter (already satisfied by dataset)
    negative_samples: int = 4  # negatives per positive in training
    train_split: float = 0.8  # leave-one-out: last=test, second-to-last=val

    # Model
    embedding_dim: int = 64
    hidden_dim: int = 128
    model_name: str = "two-tower-v1"

    # Training
    epochs: int = 20
    batch_size: int = 1024
    lr: float = 1e-3
    weight_decay: float = 1e-5
    early_stopping_patience: int = 10

    # Evaluation
    top_k: int = 10

    # MLflow
    mlflow_tracking_uri: str = "mlruns"
    mlflow_experiment: str = "recsys-two-tower"

    # Artifacts
    model_dir: str = "artifacts/models"
    mappings_dir: str = "artifacts/mappings"

    # Reproducibility
    seed: int = 42
