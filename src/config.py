from dataclasses import dataclass


@dataclass
class Config:
    # Data
    data_path: str = "data/raw/movielens.parquet"
    movies_path: str = "data/raw/movies.parquet"  # item_id -> title, genres
    min_rating: float = 4.0  # treat ratings >= this as positive implicit feedback
    min_interactions: int = 5  # iterative k-core filter on users AND items
    sample_users: int | None = None  # subsample users for quick experiments (None = all)
    negative_samples: int = 4  # negatives per positive in training (BPR path)
    use_content_features: bool = True  # multi-hot genre features in the item tower
    use_inbatch_negatives: bool = False  # sampled-softmax over in-batch negatives instead of BPR
    genome_path: str = "data/raw/genome_scores.parquet"  # item_id, tag_id, relevance
    use_genome_features: bool = False  # tag-genome relevance scores in the item tower
    history_len: int = 0  # user tower sees the mean of this many recent items (0 = ID only)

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
    eval_batch_size: int = 2048

    # MLflow
    mlflow_tracking_uri: str = "mlruns"
    mlflow_experiment: str = "recsys-two-tower"

    # Artifacts
    model_dir: str = "artifacts/models"
    mappings_dir: str = "artifacts/mappings"
    n_popular_items: int = 500  # popularity list saved for cold-start fallback

    # Reproducibility
    seed: int = 42
