.PHONY: setup test lint format study movielens retail amazon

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

movielens:
	uv run python studies/movielens.py $(ARGS)

retail:
	uv run python studies/online_retail.py $(ARGS)

amazon:
	uv run python studies/amazon_video_games.py $(ARGS)
