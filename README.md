# item-embeddings

A starting point for learning item embeddings from user behavior: vectors that place
items close together when the same users interact with them. Fork it, point it at your own
data, and try your own variations.

It includes a readable PyTorch implementation of Item2Vec, Gensim's version as a
benchmark, a synthetic dataset, and a way to compare models. It is **not production
code**: it favors clarity over speed and scale, and runs in memory on one machine.

## Quick start

Requires [uv](https://docs.astral.sh/uv/), which installs the right Python version if
needed.

```sh
uv sync
uv run python studies/item2vec_baseline.py
```

This trains the models on synthetic data and prints a comparison.
[studies/README.md](studies/README.md) explains how to read it.

## Use your own data

Load it with Polars, rename the columns, and wrap it in a `Dataset`:

```python
import polars as pl
from item_embeddings.data import Dataset

events = pl.read_parquet("data/orders.parquet").select(
    user_id="account",
    item_id="sku",
    basket_id="order_number",
    timestamp="ordered_at",
)
dataset = Dataset(events)
```

- **IDs** can be integers or strings.
- **`basket_id`** groups items that occurred together: an order, a session, a playlist. If
  you have no such grouping, use `events.with_row_index("basket_id")` and train on
  histories with `Item2Vec(sequences="histories", window=5)`.
- **Categories** are optional. Pass `items=`, a frame with `item_id` and `category`, to
  also measure whether neighbors share a category. Any meaningful label works.

Then copy [studies/item2vec_baseline.py](studies/item2vec_baseline.py) and replace its
`load_data`. Metrics that need information you don't have are left out. Expect to revisit
`min_item_count`, `embedding_dim`, `epochs`, and `batch_size` for your data.

## Add a model

1. Copy [models/item2vec.py](src/item_embeddings/models/item2vec.py) to a new file in the
   same folder and rename the `Item2Vec` class. The file is self-contained, so you can
   change anything in it.
2. Add it to the `models` in a study, next to `Item2Vec()`.
3. Add it to the list in [tests/test_models.py](tests/test_models.py) to check that it
   follows the interface.

The interface is small: a frozen dataclass holding the settings, including `seed`, with a
`fit(events)` method that returns one embedding per item. It is defined in
[models/\_\_init\_\_.py](src/item_embeddings/models/__init__.py). You can also use a model
directly:

```python
from item_embeddings.data import filter_rare_items
from item_embeddings.embeddings import nearest_neighbors
from item_embeddings.models.item2vec import Item2Vec

embeddings = Item2Vec(embedding_dim=64).fit(filter_rare_items(dataset.events, 5))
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

Git ignores `data/` and `outputs/` at the repository root, along with common data and
model file formats.

## Development

```sh
uv run pytest
uv run ruff check --fix
uv run ruff format
```

Python is pinned to 3.13 because Gensim 4.4 does not build on 3.14. If you remove the
Gensim model, you can lift that limit.
