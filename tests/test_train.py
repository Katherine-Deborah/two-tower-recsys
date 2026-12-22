import numpy as np
import pandas as pd
import pytest

from src import train as train_module
from src.config import Config


def test_interrupted_training_resumes_to_the_same_result(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    data = tmp_path / "ratings.parquet"
    pd.DataFrame(
        {
            "user_id": rng.integers(0, 100, 3000).astype(str),
            "item_id": rng.integers(0, 80, 3000).astype(str),
            "rating": 5.0,
            "timestamp": np.arange(3000),
        }
    ).to_parquet(data)
    monkeypatch.setattr(train_module, "get_device", lambda: train_module.torch.device("cpu"))

    def config(name):
        return Config(
            data_path=str(data), movies_path=str(tmp_path / "none"), epochs=3, batch_size=64,
            use_inbatch_negatives=True, history_len=5, model_name=name,
            model_dir=str(tmp_path / "models"), mappings_dir=str(tmp_path / "mappings"),
            mlflow_tracking_uri=(tmp_path / "mlruns").as_uri(),
        )

    straight = train_module.train(config("straight"))

    real_evaluate, calls = train_module.evaluate, []

    def die_in_second_epoch(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real_evaluate(*args, **kwargs)

    monkeypatch.setattr(train_module, "evaluate", die_in_second_epoch)
    with pytest.raises(KeyboardInterrupt):
        train_module.train(config("resumed"))
    monkeypatch.setattr(train_module, "evaluate", real_evaluate)
    resumed = train_module.train(config("resumed"))

    assert resumed["test_metrics"] == pytest.approx(straight["test_metrics"])
    assert resumed["best_hr"] == pytest.approx(straight["best_hr"])
