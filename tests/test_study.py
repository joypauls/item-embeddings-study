from pathlib import Path

import polars as pl
import pytest

from item_embeddings.data import Dataset
from item_embeddings.models.item2vec import Item2Vec
from item_embeddings.study import run_study
from item_embeddings.synthetic import SyntheticConfig, generate


def test_study_runs_on_events_alone(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Real data may have string IDs, and no baskets, categories, or ground truth."""
    events = generate(SyntheticConfig(n_users=200, n_items=50, n_categories=5)).events
    events = events.select(
        pl.format("user-{}", "user_id").alias("user_id"),
        pl.format("item-{}", "item_id").alias("item_id"),
        "timestamp",
    )
    models = {
        "a": Item2Vec(sequences="histories", epochs=1),
        "b": Item2Vec(sequences="histories", epochs=2),
    }
    results = run_study(
        "My study", Dataset(events), models, seeds=[0], output_dir=tmp_path, cache_dir=None
    )

    assert set(results["model"]) == {"a", "b", "popularity", "user frequency", "random", "ease"}
    assert results["value"].is_not_nan().all()
    assert "category prec" not in capsys.readouterr().out
    assert (tmp_path / "my_study.json").exists()


def test_study_skips_ease_above_the_item_limit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = generate(SyntheticConfig(n_users=200, n_items=50, n_categories=5))
    models = {"a": Item2Vec(sequences="baskets", epochs=1)}
    results = run_study(
        "s", dataset, models, seeds=[0], ease_max_items=10, output_dir=tmp_path, cache_dir=None
    )
    assert "ease" not in set(results["model"])
    assert "over ease_max_items=10" in capsys.readouterr().out


def test_study_reuses_cached_embeddings(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dataset = generate(SyntheticConfig(n_users=200, n_items=50, n_categories=5))
    models = {"a": Item2Vec(sequences="baskets", epochs=1)}
    settings = {"seeds": [0], "output_dir": tmp_path, "cache_dir": tmp_path / "cache"}
    first = run_study("s", dataset, models, **settings)
    assert "Reused" not in capsys.readouterr().out
    second = run_study("s", dataset, models, **settings)
    assert "Reused" in capsys.readouterr().out
    assert first.equals(second)
