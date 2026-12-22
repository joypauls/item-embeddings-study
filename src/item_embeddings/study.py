"""Compare models on one dataset and print the results."""

import hashlib
import inspect
import json
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl

from item_embeddings import data as data_module
from item_embeddings import evaluation as ev
from item_embeddings.data import Dataset, filter_rare_items, split_by_user
from item_embeddings.embeddings import UserAndItemEmbeddings, normalized_vectors
from item_embeddings.models import EmbeddingModel

SCOPES = ("all", "seen", "new")


SLOW_MODELS = ("SASRec", "Item2Vec", "LightGCN")
"""Model classes that `fast` leaves out: the slowest to train on real datasets."""


def run_study(
    name: str,
    dataset: Dataset,
    models: Mapping[str, EmbeddingModel],
    *,
    seeds: Sequence[int] = (0, 1, 2),
    k: int = 10,
    min_item_count: int = 5,
    n_held_out: int = 1,
    evaluate_on: Literal["validation", "test"] = "test",
    max_users: int | None = 5_000,
    ease_max_items: int = 10_000,
    ease_regularization: float = 250.0,
    output_dir: Path = Path("output"),
    cache_dir: Path | None = Path("output/cache"),
    detailed: bool = False,
    fast: bool = False,
    bias_scales: Sequence[float] = (),
) -> pl.DataFrame:
    """Train each model with each seed, print a summary, and save the results as JSON.

    The seeds replace each model's own. The dataset and its split stay fixed, so spread
    across seeds reflects training randomness only. The first model is the reference that
    the others' nearest neighbors are compared with.

    `n_held_out` is the number of baskets, or of events if there are no baskets, held out
    per user for each of validation and test.

    The EASE baseline inverts an item-by-item matrix, so it is skipped if there are more
    than `ease_max_items` items. Set that to 0 to always skip it. The best
    `ease_regularization` depends on the data, so tune it before relying on EASE.

    Trained embeddings are cached in `cache_dir` and reused when nothing that determines
    them has changed: the model's settings and seed, the training data, and the source code
    of the model's module and of `data.py`. Changes elsewhere, such as in libraries the model
    imports, are not detected: delete the folder, or pass `cache_dir=None`, to retrain.

    With `detailed`, it also measures and prints results by item popularity, what linear
    probes can read from the embeddings, and the shape of the embedding space.

    For each value in `bias_scales`, models that return a popularity bias are also scored
    with their bias multiplied by it, reported as extra rows in the retrieval tables. Lower
    values trade popular items for rare ones, without retraining.

    Models with `uses_item_features = True` get `dataset.items` too: `fit(events, items)`.
    Their category precision is not comparable with other models', since they see the
    category.

    With `fast`, models of the classes in `SLOW_MODELS` are left out, for quicker iteration.
    Their earlier results are not reported, even if cached.

    Returns one row per measurement: model, seed, metric, value.
    """
    left_out = [n for n, m in models.items() if fast and type(m).__name__ in SLOW_MODELS]
    models = {n: m for n, m in models.items() if n not in left_out}
    split = split_by_user(dataset.events, n_validation=n_held_out, n_test=n_held_out)
    train = filter_rare_items(split.train, min_item_count)
    held_out = split.test if evaluate_on == "test" else split.validation
    data = ev.retrieval_data(train, held_out, max_users)
    if len(data.user_ids) == 0:
        raise ValueError("no users to evaluate: lower n_held_out or min_item_count")

    rows: list[dict[str, object]] = []

    def record(model: str, seed: int | None, metrics: Mapping[str, float]) -> None:
        for metric, value in metrics.items():
            rows.append({"model": model, "seed": seed, "metric": metric, "value": float(value)})

    groups = ev.popularity_groups(data.popularity)
    carts = None
    if "basket_id" in held_out.columns:
        categories = None
        if dataset.items is not None:
            categories = _lookup(dataset.items, data.item_ids, "category")
        carts = ev.held_out_carts(held_out, data.item_ids, categories)
    reference_neighbors: dict[int, np.ndarray] = {}
    reused: list[str] = []
    variants: list[str] = []
    context_variants: list[str] = []
    for model_name, model in models.items():
        for seed in seeds:
            embeddings, users, seconds, cached = _fit(
                replace(model, seed=seed), train, dataset.items, cache_dir
            )
            print(
                f"{'Reusing' if cached else 'Trained'} {model_name}, seed {seed}",
                file=sys.stderr,
                flush=True,
            )
            if cached and model_name not in reused:
                reused.append(model_name)
            if not embeddings["item_id"].equals(data.item_ids):
                raise ValueError(f"{model_name} must return every training item, sorted by ID")

            vectors = normalized_vectors(embeddings)
            neighbors = ev.top_neighbors(vectors, k)
            if users is None:
                scores = ev.embedding_scores(data.train_counts, vectors)
            else:
                user_vectors = _lookup(users, data.user_ids, "embedding")
                if np.isnan(user_vectors).any():
                    raise ValueError(f"{model_name} must return a vector for every user")
                scores = user_vectors @ vectors.T
            record(model_name, seed, {"train seconds": seconds})
            ranking = scores
            if "bias" in embeddings.columns:
                ranking = scores + embeddings["bias"].to_numpy()
            record(model_name, seed, _retrieval_metrics(ranking, data, k))
            if detailed:
                record(model_name, seed, _group_recall(ranking, data, groups, k))
                record(model_name, seed, _structure_metrics(dataset, data, vectors, neighbors))
            for scale in bias_scales if "bias" in embeddings.columns else ():
                variant = f"{model_name}, bias x{scale:g}"
                if variant not in variants:
                    variants.append(variant)
                scaled = scores + scale * embeddings["bias"].to_numpy()
                record(variant, seed, _retrieval_metrics(scaled, data, k))
                if detailed:
                    record(variant, seed, _group_recall(scaled, data, groups, k))
            record(model_name, seed, _label_metrics(dataset, data, vectors, neighbors, scores))
            if "basket_id" in held_out.columns:
                co_bought = ev.co_bought_precision(neighbors, data.item_ids, held_out)
                record(model_name, seed, {"co-bought precision": co_bought})
                if dataset.items is not None:
                    categories = _lookup(dataset.items, data.item_ids, "category")
                    complements = ev.co_bought_precision(
                        neighbors, data.item_ids, held_out, categories
                    )
                    record(model_name, seed, {"complement precision": complements})
            if "context" in embeddings.columns:
                # Neighbors by item vector against context vector: items that occur with
                # this one, rather than items like it.
                variant = f"{model_name}, item-context"
                if variant not in context_variants:
                    context_variants.append(variant)
                context = embeddings["context"].to_numpy()
                context = context / np.linalg.norm(context, axis=1, keepdims=True)
                crossed = ev.context_neighbors(vectors, context, k)
                metrics = {}
                if dataset.items is not None:
                    categories = _lookup(dataset.items, data.item_ids, "category")
                    metrics["category precision"] = ev.category_precision(crossed, categories)
                if "basket_id" in held_out.columns:
                    metrics["co-bought precision"] = ev.co_bought_precision(
                        crossed, data.item_ids, held_out
                    )
                    if dataset.items is not None:
                        metrics["complement precision"] = ev.co_bought_precision(
                            crossed, data.item_ids, held_out, categories
                        )
                record(variant, seed, metrics)
            if carts is not None:
                record(model_name, seed, _cart_metrics(carts, embeddings, vectors, k))
            if seed in reference_neighbors:
                overlap = ev.neighbor_overlap(reference_neighbors[seed], neighbors)
                record(model_name, seed, {"neighbor overlap": overlap})
            else:
                reference_neighbors[seed] = neighbors

    baselines = {
        "popularity": np.broadcast_to(data.popularity.astype(np.float64), data.held_out.shape),
        "user frequency": ev.frequency_scores(data.train_counts, data.popularity),
        "random": np.random.default_rng(0).random(data.held_out.shape),
    }
    run_ease = len(data.item_ids) <= ease_max_items
    if run_ease:
        print("Fitting the EASE baseline...", file=sys.stderr, flush=True)
        weights = ev.ease_weights(train, data.item_ids, ease_regularization)
        baselines["ease"] = data.seen @ weights
    for baseline, scores in baselines.items():
        record(baseline, None, _retrieval_metrics(scores, data, k))
        if detailed:
            record(baseline, None, _group_recall(scores, data, groups, k))
    cart_baselines = []
    if carts is not None:
        # Best sellers, and the items most often bought with the cart's items in training.
        together = ev.bought_together(ev.basket_membership(train, data.item_ids))
        popularity = data.popularity.astype(np.float64)
        cart_scores = {
            "best sellers": lambda rows: np.broadcast_to(
                popularity, (len(carts.hidden[rows]), len(popularity))
            ),
            "bought together": lambda rows: (carts.items[rows] @ together).toarray(),
        }
        for baseline, score in cart_scores.items():
            record(baseline, None, ev.cart_hits(carts, score, k))
            cart_baselines.append(baseline)

    results = pl.DataFrame(rows, schema_overrides={"seed": pl.Int64})
    unit = "basket" if "basket_id" in dataset.events.columns else "event"
    facts = {
        "Data": (
            f"{dataset.events['user_id'].n_unique():,} users, "
            f"{dataset.events['item_id'].n_unique():,} items, {len(dataset.events):,} events"
        ),
        "Training": (
            f"{len(train):,} events, {len(data.item_ids):,} items seen at least "
            f"{min_item_count} times"
        ),
        "Evaluation": (
            f"{len(data.user_ids):,} users, {evaluate_on} split "
            f"({n_held_out} {unit}{'s' if n_held_out > 1 else ''} each), top {k}"
        ),
        "Seeds": ", ".join(map(str, seeds)),
    }
    if reused:
        facts["Reused"] = f"cached embeddings for {', '.join(reused)}"
    if left_out:
        facts["Left out"] = f"{', '.join(left_out)} (--fast)"
    if not run_ease:
        facts["Skipped"] = (
            f"EASE baseline, {len(data.item_ids):,} items is over ease_max_items={ease_max_items:,}"
        )
    notes = []
    if detailed:
        notes.append(f"Popular, middle and rare are thirds of the {len(data.item_ids):,} items.")
        notes.append("Without hubs, the hub share would be about 0.010.")
        if dataset.items is not None:
            categories = _lookup(dataset.items, data.item_ids, "category")
            most_common = np.unique(categories, return_counts=True)[1].max() / len(categories)
            notes.append(f"Always guessing the most common category gives {most_common:.3f}.")
    if any(getattr(m, "uses_item_features", False) for m in models.values()):
        notes.append("Models that use item features see the category: ignore their category prec.")
    if carts is not None:
        facts["Carts"] = (
            f"{len(carts.hidden):,} held-out baskets with at least two known items, one hidden"
        )
    _print_report(
        name,
        facts,
        results,
        [*models, *context_variants],
        [*variants, *baselines, *cart_baselines],
        k,
        notes,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{name.lower().replace(' ', '_')}.json"
    report = {
        "study": name,
        **facts,
        "models": {n: {"class": type(m).__name__, **asdict(m)} for n, m in models.items()},
        "results": results.to_dicts(),
    }
    path.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"\nSaved to {path}")
    return results


def _cart_metrics(
    carts: ev.Carts, embeddings: pl.DataFrame, vectors: np.ndarray, k: int
) -> dict[str, float]:
    """Hit rate at completing held-out carts, scoring items against the cart's mean vector.

    The cart uses the `cart` vectors if the model has them, otherwise the item vectors.
    Scores add the bias, if any.
    """
    cart = vectors
    if "cart" in embeddings.columns:
        cart = embeddings["cart"].to_numpy()
        cart = cart / np.linalg.norm(cart, axis=1, keepdims=True)
    bias = embeddings["bias"].to_numpy() if "bias" in embeddings.columns else 0.0

    def score(rows: slice) -> np.ndarray:
        return ev.cart_vectors(carts, rows, cart) @ vectors.T + bias

    return ev.cart_hits(carts, score, k)


def _retrieval_metrics(scores: np.ndarray, data: ev.RetrievalData, k: int) -> dict[str, float]:
    candidates = {"all": np.ones_like(data.seen), "seen": data.seen, "new": ~data.seen}
    metrics = {}
    for scope in SCOPES:
        recall, ndcg = ev.recall_and_ndcg(scores, data.held_out, candidates[scope], k)
        # A scope can be empty: if no user ever repeats an item, nothing "seen" is held out.
        if len(recall) > 0:
            metrics[f"recall {scope}"] = recall.mean()
            metrics[f"ndcg {scope}"] = ndcg.mean()
    return metrics


def _fit(
    model: EmbeddingModel,
    train: pl.DataFrame,
    items: pl.DataFrame | None,
    cache_dir: Path | None,
) -> tuple[pl.DataFrame, pl.DataFrame | None, float, bool]:
    """Train `model`, or load what it produced before. Returns item embeddings, user
    vectors or None, training seconds, and whether the result came from the cache."""
    uses_items = getattr(model, "uses_item_features", False)
    if uses_items and items is None:
        raise ValueError(f"{type(model).__name__} needs item features: pass Dataset(items=...)")
    folder = None
    if cache_dir is not None:
        digest = hashlib.sha256(repr(model).encode())
        for module in (sys.modules[type(model).__module__], data_module):
            digest.update(inspect.getsource(module).encode())
        digest.update(train.hash_rows(seed=0).to_numpy().tobytes())
        if uses_items:
            digest.update(items.sort("item_id").hash_rows(seed=0).to_numpy().tobytes())
        folder = cache_dir / f"{type(model).__name__}-{digest.hexdigest()[:16]}"
        if (folder / "items.parquet").exists():
            users = folder / "users.parquet"
            return (
                pl.read_parquet(folder / "items.parquet"),
                pl.read_parquet(users) if users.exists() else None,
                json.loads((folder / "info.json").read_text())["train seconds"],
                True,
            )

    start = time.perf_counter()
    output = model.fit(train, items) if uses_items else model.fit(train)
    seconds = time.perf_counter() - start
    items, users = (
        (output.items, output.users)
        if isinstance(output, UserAndItemEmbeddings)
        else (output, None)
    )
    if folder is not None:
        # Write to a temporary folder first, so that an interrupted run leaves no half entry.
        partial = folder.with_suffix(".partial")
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir(parents=True)
        items.write_parquet(partial / "items.parquet")
        if users is not None:
            users.write_parquet(partial / "users.parquet")
        info = {"model": repr(model), "train seconds": seconds}
        (partial / "info.json").write_text(json.dumps(info, indent=2) + "\n")
        shutil.rmtree(folder, ignore_errors=True)
        partial.rename(folder)
    return items, users, seconds, False


def _group_recall(
    scores: np.ndarray, data: ev.RetrievalData, groups: np.ndarray, k: int
) -> dict[str, float]:
    """Recall of new items, counting only right answers from each popularity group."""
    metrics = {}
    for group, label in enumerate(("popular", "middle", "rare")):
        relevant = data.held_out & (groups == group)
        recall, _ = ev.recall_and_ndcg(scores, relevant, ~data.seen, k)
        if len(recall) > 0:
            metrics[f"recall {label}"] = recall.mean()
    return metrics


def _structure_metrics(
    dataset: Dataset, data: ev.RetrievalData, vectors: np.ndarray, neighbors: np.ndarray
) -> dict[str, float]:
    """What the embeddings encode, and the shape of the space they form."""
    groups = ev.popularity_groups(data.popularity)
    # Probes are fitted on half the items and tested on the rest.
    metrics = {
        "popularity probe": ev.regression_probe(vectors, np.log(data.popularity)),
        "effective dims": ev.effective_dimensions(vectors),
        "mean cosine": ev.mean_cosine(vectors),
        "hub share": ev.hub_share(neighbors),
    }
    if dataset.items is not None:
        categories = _lookup(dataset.items, data.item_ids, "category")
        metrics["category probe"] = ev.category_probe(vectors, categories)
        same = categories[neighbors] == categories[:, None]
        for group, label in enumerate(("popular", "middle", "rare")):
            metrics[f"category {label}"] = same[groups == group].mean()
    if dataset.ground_truth is not None:
        true_items = _lookup(dataset.ground_truth.items, data.item_ids, "latent")
        metrics["true vector probe"] = ev.regression_probe(vectors, true_items)
    return metrics


def _label_metrics(
    dataset: Dataset,
    data: ev.RetrievalData,
    vectors: np.ndarray,
    neighbors: np.ndarray,
    scores: np.ndarray,
) -> dict[str, float]:
    """Metrics that need categories or ground truth, for whichever the dataset has."""
    metrics = {}
    if dataset.items is not None:
        categories = _lookup(dataset.items, data.item_ids, "category")
        metrics["category precision"] = ev.category_precision(neighbors, categories)
    if dataset.ground_truth is not None:
        true_items = _lookup(dataset.ground_truth.items, data.item_ids, "latent")
        true_users = _lookup(dataset.ground_truth.users, data.user_ids, "latent")
        everything = np.ones_like(data.seen)
        metrics["item similarity"] = ev.similarity_correlation(vectors, true_items)
        metrics["user affinity"] = ev.affinity_correlation(
            scores, true_users @ true_items.T, everything
        )
    return metrics


def _lookup(frame: pl.DataFrame, ids: pl.Series, column: str) -> np.ndarray:
    """Return `column` for each ID, in the order of `ids`."""
    return (
        ids.to_frame()
        .join(frame, on=ids.name, how="left", maintain_order="left")[column]
        .to_numpy()
    )


def _print_report(
    name: str,
    facts: Mapping[str, str],
    results: pl.DataFrame,
    models: list[str],
    baselines: list[str],
    k: int,
    notes: list[str],
) -> None:
    means = {
        (model, metric): value
        for model, metric, value in results.group_by("model", "metric")
        .agg(pl.col("value").mean())
        .iter_rows()
    }
    label_width = max(len(row) for row in [*models, *baselines]) + 2

    def table(title: str, columns: Mapping[str, str], names: list[str]) -> None:
        """Print a table. `columns` maps metric names to headers. Empty ones are left out."""
        columns = {m: h for m, h in columns.items() if any((row, m) in means for row in names)}
        # Rows with no values here, such as baselines in the quality table, are left out.
        names = [row for row in names if any((row, m) in means for m in columns)]
        if not columns:
            return
        widths = {metric: max(len(header), 7) + 2 for metric, header in columns.items()}
        header = "".join(h.rjust(widths[metric]) for metric, h in columns.items())
        print(f"\n{title}\n{'':{label_width}}{header}")
        for row in names:
            cells = ""
            for metric, width in widths.items():
                value = means.get((row, metric), np.nan)
                digits = 1 if metric in ("train seconds", "effective dims") else 3
                cells += ("-" if np.isnan(value) else f"{value:.{digits}f}").rjust(width)
            print(f"{row:{label_width}}{cells}")

    print(f"\n{name}\n{'=' * len(name)}")
    for fact, value in facts.items():
        print(f"{fact:{label_width}}{value}")

    retrieval = {f"{m} {scope}": f"{m} {scope}" for m in ("recall", "ndcg") for scope in SCOPES}
    table(f"Held-out retrieval @{k}", retrieval, [*models, *baselines])

    quality = (
        "category precision",
        "co-bought precision",
        "complement precision",
        "item similarity",
        "user affinity",
        "neighbor overlap",
    )
    short = {
        "category precision": "category prec",
        "co-bought precision": "co-bought prec",
        "complement precision": "complement prec",
        "neighbor overlap": f"overlap {models[0]}",
        "train seconds": "seconds",
    }
    columns = {m: short.get(m, m) for m in (*quality, "train seconds")}
    table("Embedding quality and cost", columns, models)

    by_popularity = {f"recall {g}": f"recall {g}" for g in ("popular", "middle", "rare")}
    by_popularity |= {f"category {g}": f"category {g}" for g in ("popular", "middle", "rare")}
    cart = {"cart hits": "hit rate", "cart hits new category": "new category"}
    table(f"Completing a held-out basket @{k}", cart, [*models, *baselines])
    table("New items by popularity", by_popularity, [*models, *baselines])
    probes = ("category probe", "popularity probe", "true vector probe")
    table("What linear probes can read from the embeddings", {p: p for p in probes}, models)
    shape = ("effective dims", "mean cosine", "hub share")
    table("Shape of the embedding space", {s: s for s in shape}, models)

    spread = (
        # Only scores between 0 and 1, not times or dimension counts.
        results.filter(~pl.col("metric").is_in(["train seconds", "effective dims"]))
        .group_by("model", "metric")
        .agg(pl.col("value").std())["value"]
        .max()
    )
    if spread is not None:
        print(f"\nStandard deviation across seeds is at most {spread:.3f} for any score.")
    if notes:
        print("\n" + "\n".join(notes))
