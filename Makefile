.PHONY: install index eval test lint

install:
	pip install -e ".[dev]"

index:
	python scripts/build_index.py

eval:
	python scripts/run_eval.py

test:
	pytest -q

lint:
	ruff check . && ruff format --check .
