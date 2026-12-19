.PHONY: setup test lint format study movielens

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
	uv run python studies/all_models.py

movielens:
	uv run python studies/movielens.py
