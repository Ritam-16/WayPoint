.PHONY: install dev test lint typecheck clean

install:
	uv sync --extra retrieval --extra eval --extra dev

dev:
	uv run uvicorn waypoint.gateway.app:app --reload --port 8000

test:
	uv run pytest -v

lint:
	uv run ruff check src tests scripts

typecheck:
	uv run mypy src

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache
	find . -type d -name __pycache__ -exec rm -rf {} +