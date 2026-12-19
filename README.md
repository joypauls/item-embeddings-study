# item-embeddings

Exploring and benchmarking behavioral entity embeddings: vector representations
of entities, such as items, learned from how people interact with them.

This is an experimental research project, not a production library or
recommendation service. Expect things to change without notice. No models or
datasets are implemented yet.

## Setup

Requires [uv](https://docs.astral.sh/uv/), which installs the Python version in
`.python-version` if needed.

```sh
uv sync
```

## Development

```sh
uv run pytest              # run tests
uv run ruff check --fix    # lint
uv run ruff format         # format
```

## Layout

- `src/item_embeddings/`: the Python package
- `tests/`: pytest tests

Git ignores `data/`, `models/`, `checkpoints/`, `outputs/`, and `runs/` at the
repository root, along with common data and model file formats. Keep datasets,
model artifacts, and experiment outputs there.
