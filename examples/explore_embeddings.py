"""Plot item embeddings with PCA and compare nearest neighbors between models.

Run with: uv run python examples/explore_embeddings.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from item_embeddings.data import filter_rare_items
from item_embeddings.embeddings import nearest_neighbors, normalized_vectors
from item_embeddings.models.item2vec import Item2Vec
from item_embeddings.models.item2vec_gensim import GensimItem2Vec
from item_embeddings.synthetic import SyntheticConfig, generate

SEED = 42
OUTPUT = Path("outputs/embeddings_pca.png")
# More than three colors are hard to tell apart in a scatter plot, so the rest are gray.
HIGHLIGHTED = {0: ("#257de0", "o"), 1: ("#f47230", "s"), 2: ("#00b894", "^")}
INK, MUTED_INK, OTHER = "#191919", "#666666", "#d4d4d4"


def pca_2d(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return 2D coordinates and the share of variance each axis explains."""
    centered = vectors - vectors.mean(axis=0)
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    return u[:, :2] * s[:2], s[:2] ** 2 / (s**2).sum()


def main() -> None:
    dataset = generate(SyntheticConfig(n_users=5_000, seed=SEED))
    events = filter_rare_items(dataset.events, 5)
    models = {
        "Item2Vec": Item2Vec(sequences="baskets", seed=SEED).fit(events),
        "Gensim": GensimItem2Vec(sequences="baskets", seed=SEED).fit(events),
    }
    category = dict(dataset.items.select("item_id", "category").iter_rows())

    counts = events["item_id"].value_counts().sort("count", "item_id", descending=True)
    for item_id in counts["item_id"].head(5):
        print(f"\nItem {item_id} (category {category[item_id]}), nearest neighbors:")
        for name, embeddings in models.items():
            neighbors = nearest_neighbors(embeddings, item_id, k=5)
            described = ", ".join(
                f"{n} (cat {category[n]}, {similarity:.2f})"
                for n, similarity in neighbors.iter_rows()
            )
            print(f"  {name:8} {described}")

    panels = {name: (e["item_id"].to_numpy(), normalized_vectors(e)) for name, e in models.items()}
    truth = dataset.ground_truth.items
    panels["Ground truth"] = (truth["item_id"].to_numpy(), truth["latent"].to_numpy())

    figure, axes = plt.subplots(1, len(panels), figsize=(13, 4.8), layout="constrained")
    for ax, (name, (item_ids, vectors)) in zip(axes, panels.items(), strict=True):
        points, explained = pca_2d(vectors)
        categories = np.array([category[i] for i in item_ids])
        other = ~np.isin(categories, list(HIGHLIGHTED))
        ax.scatter(*points[other].T, s=18, color=OTHER, linewidth=0, label="Other categories")
        for c, (color, marker) in HIGHLIGHTED.items():
            ax.scatter(
                *points[categories == c].T,
                s=48,
                color=color,
                marker=marker,
                edgecolor="white",
                linewidth=1,
                label=f"Category {c}",
            )
        ax.set_title(name, color=INK, loc="left")
        ax.set_xlabel(f"PC1 ({explained[0]:.0%} of variance)", color=MUTED_INK)
        ax.set_ylabel(f"PC2 ({explained[1]:.0%} of variance)", color=MUTED_INK)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="datalim")
        ax.spines[:].set_color("#e7e7e7")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="outside lower center", ncols=4, frameon=False, labelcolor=MUTED_INK
    )
    figure.suptitle(
        "Item vectors in two dimensions. Each panel has its own axes, so compare grouping, "
        "not position.",
        color=MUTED_INK,
        fontsize=10,
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=150, facecolor="white")
    print(f"\nPlot written to {OUTPUT}")


if __name__ == "__main__":
    main()
