"""Benchmark Gensim and PyTorch Item2Vec on synthetic data. See benchmarks/README.md.

Run with: uv run python benchmarks/run_item2vec.py --seeds 0 1 2
"""

import argparse
import json
import platform
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl
import torch

from item_embeddings import evaluation as ev
from item_embeddings.corpus import split_by_customer
from item_embeddings.embeddings import normalized_vectors
from item_embeddings.item2vec import Item2VecConfig, train_gensim
from item_embeddings.item2vec_torch import TorchTrainingConfig, train_torch
from item_embeddings.synthetic import SyntheticConfig, SyntheticDataset, generate

NEIGHBOR_K = 10
RETRIEVAL_KS = (5, 10, 20)


@dataclass(frozen=True)
class BenchmarkConfig:
    data: SyntheticConfig
    model: Item2VecConfig
    torch_training: TorchTrainingConfig
    seeds: list[int]
    """Each seed sets both the data seed and the model seed."""
    evaluate_on: str
    """The split used for retrieval: "validation" or "test"."""


def run_seed(config: BenchmarkConfig, seed: int) -> pl.DataFrame:
    """Return metrics in long format: seed, method, metric, scope, value."""
    dataset = generate(replace(config.data, seed=seed))
    model_config = replace(config.model, seed=seed)
    split = split_by_customer(dataset.events)
    held_out = split.test if config.evaluate_on == "test" else split.validation
    data = ev.retrieval_data(split.train, held_out, model_config.min_item_count)

    rows: list[dict[str, object]] = []

    def record(method: str, metric: str, value: float, scope: str = "all") -> None:
        rows.append(
            {
                "seed": seed,
                "method": method,
                "metric": metric,
                "scope": scope,
                "value": float(value),
            }
        )

    def fit(name: str, train: Callable[[], pl.DataFrame]) -> np.ndarray:
        """Train a model, check it covers the vocabulary, and return its unit vectors."""
        start = time.perf_counter()
        embeddings = train()
        record(name, "train_seconds", time.perf_counter() - start)
        if not np.array_equal(embeddings["item_id"].to_numpy(), data.item_ids):
            raise RuntimeError(f"{name} does not embed the shared vocabulary")
        record(name, "items_represented", len(embeddings))
        record(name, "catalog_coverage", len(embeddings) / len(dataset.items))
        return normalized_vectors(embeddings)

    vectors = {
        "gensim": fit("gensim", lambda: train_gensim(split.train, model_config)),
        "torch": fit(
            "torch", lambda: train_torch(split.train, model_config, config.torch_training)
        ),
    }
    # How much does the same implementation vary with the seed alone?
    reseeded = normalized_vectors(
        train_gensim(split.train, replace(model_config, seed=seed + 10_000))
    )

    true_items, true_affinity = ground_truth(dataset, data)
    categories = dataset.items.sort("item_id")["category_id"].to_numpy()[data.item_ids]
    scopes = {"all": np.ones_like(data.seen), "seen": data.seen, "unseen": ~data.seen}

    neighbors = {name: ev.top_neighbors(v, NEIGHBOR_K) for name, v in vectors.items()}
    for name, v in vectors.items():
        precision = ev.category_precision(neighbors[name], categories)
        record(name, f"category_precision@{NEIGHBOR_K}", precision)
        record(name, "item_similarity_spearman", ev.similarity_correlation(v, true_items))
    record(
        "torch",
        f"neighbor_overlap_with_gensim@{NEIGHBOR_K}",
        ev.neighbor_overlap(neighbors["gensim"], neighbors["torch"]),
    )
    record(
        "gensim_reseeded",
        f"neighbor_overlap_with_gensim@{NEIGHBOR_K}",
        ev.neighbor_overlap(neighbors["gensim"], ev.top_neighbors(reseeded, NEIGHBOR_K)),
    )

    scores = {name: ev.embedding_scores(data.train_counts, v) for name, v in vectors.items()}
    for name, model_scores in scores.items():
        for scope, candidates in scopes.items():
            correlation = ev.affinity_correlation(model_scores, true_affinity, candidates)
            record(name, "affinity_spearman", correlation, scope)

    scores["popularity"] = ev.popularity_scores(data.train_counts)
    scores["customer_frequency"] = ev.frequency_scores(data.train_counts)
    scores["random"] = np.random.default_rng(seed).random(data.seen.shape)
    for name, method_scores in scores.items():
        for scope, candidates in scopes.items():
            for k in RETRIEVAL_KS:
                recall, ndcg = ev.recall_and_ndcg(method_scores, data.held_out, candidates, k)
                record(name, f"recall@{k}", recall.mean(), scope)
                record(name, f"ndcg@{k}", ndcg.mean(), scope)

    in_vocabulary = held_out["item_id"].is_in(data.item_ids.tolist())
    record("dataset", "train_events", len(split.train))
    record("dataset", "held_out_events", len(held_out))
    record("dataset", "held_out_events_in_vocabulary", in_vocabulary.mean())
    for scope, candidates in scopes.items():
        evaluated = (data.held_out & candidates).any(axis=1)
        record("dataset", "customers_evaluated", evaluated.sum(), scope)
        mean_candidates = candidates[evaluated].sum(axis=1).mean()
        record("dataset", "mean_candidates", mean_candidates, scope)
    return pl.DataFrame(rows)


def ground_truth(
    dataset: SyntheticDataset, data: ev.RetrievalData
) -> tuple[np.ndarray, np.ndarray]:
    """Return latent item vectors and customer-item affinities, aligned with `data`."""
    # Synthetic IDs are 0 to n - 1 in row order, so they can index rows directly.
    items = dataset.ground_truth.items["latent"].to_numpy()[data.item_ids]
    customers = dataset.ground_truth.customers["latent"].to_numpy()[data.customer_ids]
    return items, customers @ items.T


def summarize(metrics: pl.DataFrame) -> pl.DataFrame:
    return metrics.group_by("metric", "scope", "method", maintain_order=True).agg(
        pl.col("value").mean().alias("mean"), pl.col("value").std().alias("std")
    )


def print_summary(summary: pl.DataFrame) -> None:
    def show(value: float, digits: int) -> str:
        return f"{value:,.{digits}f}"

    cells = summary.with_columns(
        pl.struct("mean", "std")
        .map_elements(
            lambda s: (
                show(s["mean"], 0 if s["mean"] >= 100 else 3)
                + (f" ± {show(s['std'], 0 if s['mean'] >= 100 else 3)}" if s["std"] else "")
            ),
            return_dtype=pl.String,
        )
        .alias("cell")
    )
    is_dataset = pl.col("method") == "dataset"
    with pl.Config(
        tbl_rows=-1,
        tbl_cols=-1,
        tbl_width_chars=200,
        fmt_str_lengths=50,
        tbl_hide_dataframe_shape=True,
        tbl_hide_column_data_types=True,
    ):
        print(cells.filter(is_dataset).select("metric", "scope", "cell"))
        print(
            cells.filter(~is_dataset)
            .pivot(on="method", index=["metric", "scope"], values="cell")
            .fill_null("")
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--corpus", choices=["baskets", "histories"], default="baskets")
    parser.add_argument("--window", type=int, help="default: the whole sequence")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--customers", type=int, default=5_000)
    parser.add_argument("--items", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=256, help="PyTorch only")
    parser.add_argument("--evaluate-on", choices=["validation", "test"], default="test")
    parser.add_argument("--output", type=Path, help="default: outputs/item2vec_<corpus>")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = BenchmarkConfig(
        data=SyntheticConfig(n_customers=args.customers, n_items=args.items),
        model=Item2VecConfig(
            corpus=args.corpus,
            window=args.window,
            epochs=args.epochs,
            embedding_dim=args.embedding_dim,
        ),
        torch_training=TorchTrainingConfig(batch_size=args.batch_size),
        seeds=args.seeds,
        evaluate_on=args.evaluate_on,
    )

    results = []
    for seed in config.seeds:
        print(f"Running seed {seed}...", flush=True)
        results.append(run_seed(config, seed))
    metrics = pl.concat(results)
    summary = summarize(metrics)

    output = args.output or Path("outputs") / f"item2vec_{args.corpus}"
    output.mkdir(parents=True, exist_ok=True)
    metrics.write_csv(output / "metrics.csv")
    summary.write_csv(output / "summary.csv")
    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch_threads": torch.get_num_threads(),
        **{name: version(name) for name in ("gensim", "numpy", "polars", "torch")},
    }
    # The seeds in `data` and `model` are placeholders that each run replaces.
    settings = asdict(config)
    del settings["data"]["seed"], settings["model"]["seed"]
    (output / "config.json").write_text(
        json.dumps({"config": settings, "environment": environment}, indent=2, default=str) + "\n"
    )

    print_summary(summary)
    print(f"Results written to {output}/")


if __name__ == "__main__":
    main()
