.PHONY: setup test lint format study sparse movielens retail amazon instacart new-items summary

setup:
	uv sync

test:
	uv run pytest

lint:
	uv run ruff check
	uv run ruff format --check

format:
	uv run ruff check --fix
	uv run ruff format

study:
	uv run python studies/all_models.py $(ARGS)

sparse:
	uv run python studies/sparse_synthetic.py $(ARGS)

movielens:
	uv run python studies/movielens.py $(ARGS)

retail:
	uv run python studies/online_retail.py $(ARGS)

amazon:
	uv run python studies/amazon.py $(ARGS)

instacart:
	uv run python studies/instacart.py $(ARGS)

new-items:
	uv run python studies/new_items.py $(ARGS)

summary:
	uv run python studies/summary.py $(ARGS)
