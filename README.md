# item-embeddings

A starting point for learning item embeddings from user behavior: vectors that place
items close together when the same users interact with them. Fork it, point it at your own
data, and try your own variations.

It has readable PyTorch versions of Item2Vec, two-tower models, SASRec, LightGCN and matrix
factorization, with Gensim's Item2Vec as a benchmark, plus synthetic data and studies on
public datasets. It's an experiment, not production code: everything runs in memory on one
machine. What we've learned so far is in [JOURNAL.md](JOURNAL.md).

## Quick start

Requires [uv](https://docs.astral.sh/uv/), which installs the right Python version if
needed.

```sh
uv sync
uv run python studies/item2vec_baseline.py
```

This trains the models on synthetic data and prints a comparison. Add `--detailed` to any
study (or `ARGS=--detailed` to a `make` target) for more measures of embedding quality.

Studies cache trained embeddings in `output/cache/`, so a rerun only retrains models whose
settings, data or source file changed. Delete the folder to retrain everything, and add
`--fast` to skip the slowest models.

[studies/README.md](studies/README.md) lists the other studies (MovieLens, Online Retail,
Amazon reviews, Instacart) and explains the output. `make summary` compares models across
every study you've run.

## Use your own data

A complete example, from your files to similar items and recommendations. Load your events
with Polars, rename the columns, compare a few models, then train the one you pick and use
its vectors:

```python
import numpy as np
import polars as pl

from item_embeddings.data import Dataset, filter_rare_items
from item_embeddings.embeddings import nearest_neighbors, normalized_vectors
from item_embeddings.models.item2vec_gensim import GensimItem2Vec
from item_embeddings.models.two_tower import TwoTower
from item_embeddings.study import run_study

# 1. Load: one row per positive interaction.
events = pl.read_parquet("orders.parquet").select(
    user_id="account",
    item_id="sku",
    timestamp="ordered_at",
    basket_id="order_number",  # Optional
)
items = pl.read_parquet("products.parquet").select(item_id="sku", category="department")
dataset = Dataset(events, items)  # items is optional

# 2. Compare a few models on held-out data, against the baselines.
models = {
    "gensim": GensimItem2Vec(sequences="baskets"),
    "two tower": TwoTower(),
}
run_study("My orders", dataset, models, seeds=[0], detailed=True)

# 3. Train the one you pick on all the data, and use the vectors.
train = filter_rare_items(events, 5)
embeddings = TwoTower().fit(train)  # item_id, embedding, bias

some_item = embeddings["item_id"][0]
print(nearest_neighbors(embeddings, some_item, k=5))  # "more like this"

# A user's vector is the mean of their items' unit vectors. Add the bias to favor
# popular items, or scale it down for discovery.
vectors = normalized_vectors(embeddings)
row = {item: i for i, item in enumerate(embeddings["item_id"])}
history = train.filter(pl.col("user_id") == train["user_id"][0])["item_id"]
user = vectors[[row[i] for i in history]].mean(axis=0)
scores = vectors @ user + 0.5 * embeddings["bias"].to_numpy()
scores[[row[i] for i in history]] = -np.inf  # Only items new to the user
print(embeddings["item_id"][np.argsort(-scores)[:10]].to_list())

embeddings.write_parquet("item_embeddings.parquet")  # For a vector store, features, ...
```

`run_study` prints the comparison tables and saves them to `output/`.
[studies/README.md](studies/README.md) explains how to read them.

- IDs can be integers or strings.
- `basket_id` is optional. It groups items that occurred together: an order, a session,
  a playlist. Leave it out for data such as ratings, views, or listens.
- Events should be positive interactions. Filter out anything that isn't, such as low ratings.
- Categories are optional. Pass `items=`, a frame with `item_id` and `category`, to
  also measure whether neighbors share a category. Any meaningful label works.

Item2Vec can learn from two kinds of context, and you choose one:

|                                             | Context of an item                                    | Use when                               |
| ------------------------------------------- | ----------------------------------------------------- | -------------------------------------- |
| `Item2Vec(sequences="baskets")`             | All other items in its basket                         | You have baskets of two or more items  |
| `Item2Vec(sequences="histories", window=5)` | The 5 items before and after it in the user's history | You have no baskets, or they are small |

The other models take the same `sequences` option but have no window:

| Model | What it is |
| --- | --- |
| [`Item2Vec`](src/item_embeddings/models/item2vec.py) | Skip-gram with negative sampling, the canonical version |
| [`GensimItem2Vec`](src/item_embeddings/models/item2vec_gensim.py) | Gensim's Item2Vec, as a benchmark |
| [`EnhancedItem2Vec`](src/item_embeddings/models/item2vec_enhanced.py) | Item2Vec with one shared matrix, a bias and better sampling |
| [`TwoTower`](src/item_embeddings/models/two_tower.py) | Predicts a user's items from their other items, with a separate popularity bias |
| [`RecentTwoTower`](src/item_embeddings/models/recent_two_tower.py) | Two-tower with a recency-weighted user, trained to predict the next item |
| [`FeatureTwoTower`](src/item_embeddings/models/feature_two_tower.py) | Two-tower whose items also use features, so new items get vectors |
| [`RecentFeatureTwoTower`](src/item_embeddings/models/recent_feature_two_tower.py) | The two above combined |
| [`ComplementTwoTower`](src/item_embeddings/models/complement_two_tower.py) | Two-tower with separate cart and "goes with" vectors |
| [`SASRec`](src/item_embeddings/models/sasrec.py) | A small transformer over the user's recent items |
| [`LightGCN`](src/item_embeddings/models/lightgcn.py) | Smooths vectors over the user-item graph |
| [`PureSVD`](src/item_embeddings/models/pure_svd.py) | Truncated SVD of the user-item matrix |
| [`IALS`](src/item_embeddings/models/ials.py) | Implicit alternating least squares |

Then copy the study closest to your data, [online_retail.py](studies/online_retail.py)
(with baskets) or [movielens.py](studies/movielens.py) (without), and replace its
`load_data`. Metrics that need information you don't have are left out. Expect to revisit
`window`, `min_item_count`, `embedding_dim`, `epochs`, and `batch_size` for your data.

## Add a model

1. Copy [models/item2vec.py](src/item_embeddings/models/item2vec.py) to a new file in the
   same folder and rename the `Item2Vec` class. The file is self-contained, so you can
   change anything in it.
2. Add it to the `models` in a study, next to `Item2Vec`.
3. Add it to the list in [tests/test_models.py](tests/test_models.py) to check that it
   follows the interface.

The interface is small: a frozen dataclass holding the settings, including `seed`, with a
`fit(events)` method that returns one embedding per item. A model with its own user encoder,
like SASRec, returns user vectors too, in `UserAndItemEmbeddings`. It is defined in
[models/\_\_init\_\_.py](src/item_embeddings/models/__init__.py). You can also use a model
directly:

```python
from item_embeddings.data import filter_rare_items
from item_embeddings.embeddings import nearest_neighbors
from item_embeddings.models.item2vec import Item2Vec

embeddings = Item2Vec(sequences="histories").fit(filter_rare_items(dataset.events, 5))
nearest_neighbors(embeddings, item_id="A-1042", k=10)
```

## Layout

- `src/item_embeddings/`
  - `data.py`: the dataset format, splitting, filtering, and training sequences
  - `models/`: one file per model
  - `embeddings.py`: the output format and nearest neighbors
  - `evaluation.py`: metrics and baselines
  - `study.py`: trains and compares models, and prints the results
  - `synthetic.py`: generates data with known structure
- `studies/`: scripts that compare models
- `examples/`: summary statistics of the synthetic data, and a PCA plot of embeddings
- `tests/`

Git ignores `data/` and `output/` at the repository root, along with common data and
model file formats.

## Development

```sh
uv run pytest
uv run ruff check --fix
uv run ruff format
```

Note: Python is pinned to 3.13 because Gensim 4.4 does not build on 3.14. If you remove the
Gensim model, you can lift that limit.
