from pathlib import Path

import polars as pl
import pytest

from item_embeddings.data import Dataset
from item_embeddings.models.item2vec import Item2Vec
from item_embeddings.study import run_study
from item_embeddings.synthetic import SyntheticConfig, generate


def test_study_runs_on_events_alone(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Real data may have string IDs, no categories, and no ground truth."""
    events = generate(SyntheticConfig(n_users=200, n_items=50, n_categories=5)).events
    ids = ("user_id", "item_id", "basket_id")
    events = events.with_columns(pl.format("id-{}", column).alias(column) for column in ids)
    models = {"a": Item2Vec(epochs=1), "b": Item2Vec(epochs=2)}
    results = run_study("My study", Dataset(events), models, seeds=[0], output_dir=tmp_path)

    assert set(results["model"]) == {"a", "b", "popularity", "user frequency", "random"}
    assert results["value"].is_not_nan().all()
    assert "category prec" not in capsys.readouterr().out
    assert (tmp_path / "my_study.json").exists()
