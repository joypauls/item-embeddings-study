# item-embeddings

Exploring and benchmarking behavioral entity embeddings: vector representations
of entities, such as items, learned from how people interact with them.

This is an experimental research project, not a production library or
recommendation service. Expect things to change without notice.

## Setup

Requires [uv](https://docs.astral.sh/uv/), which installs the Python version in
`.python-version` if needed. The project is pinned to Python 3.13 because Gensim
4.4 does not build on 3.14.

```sh
uv sync
```

## Development

```sh
uv run pytest              # run tests
uv run ruff check --fix    # lint
uv run ruff format         # format
```

## Synthetic data

`item_embeddings.synthetic` simulates customers buying items according to hidden
interests and item popularity:

```python
from item_embeddings.synthetic import SyntheticConfig, generate

dataset = generate(SyntheticConfig(n_customers=2_000, noise=0.2, seed=42))
dataset.events  # transaction_id, customer_id, item_id, timestamp
dataset.items  # item_id, category_id
dataset.ground_truth  # latent vectors: for evaluation only, never for training
```

The module docstring describes the generative process. For descriptive statistics
of a sample dataset, run:

```sh
uv run python examples/synthetic_data.py
```

## Item2Vec

Skip-gram with negative sampling, trained on either transaction baskets or customer
purchase histories. There are two implementations, which share the same configuration,
training corpus, and output format: Gensim (the reference) and PyTorch.

```python
from item_embeddings.corpus import split_by_customer
from item_embeddings.item2vec import Item2VecConfig, train_gensim
from item_embeddings.item2vec_torch import TorchTrainingConfig, train_torch

split = split_by_customer(dataset.events, n_validation=1, n_test=1)
config = Item2VecConfig(corpus="baskets", seed=42)

# Both return one row per item: item_id, embedding
gensim_embeddings = train_gensim(split.train, config)
torch_embeddings = train_torch(split.train, config, TorchTrainingConfig(batch_size=256))
```

To train the Gensim model on synthetic data and print nearest neighbors, run:

```sh
uv run python examples/item2vec_gensim.py
```

## Benchmark

Compare the two implementations and simple baselines on item similarity, customer
affinity, held-out retrieval, and training time:

```sh
uv run python benchmarks/run_item2vec.py --seeds 0 1 2
```

Results are written to `outputs/`. See [benchmarks/README.md](benchmarks/README.md)
for what is measured, the assumptions, and the limitations.

To plot the embeddings with PCA and print nearest neighbors side by side, run:

```sh
uv run python examples/explore_embeddings.py
```

## Layout

- `src/item_embeddings/`: the Python package
- `tests/`: pytest tests
- `examples/`: runnable example scripts
- `benchmarks/`: benchmark scripts and their documentation

Git ignores `data/`, `models/`, `checkpoints/`, `outputs/`, and `runs/` at the
repository root, along with common data and model file formats. Keep datasets,
model artifacts, and experiment outputs there.
