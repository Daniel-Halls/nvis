.PHONY: all install sync cli test lint format clean help

all: install

install:
	uv sync --all-extras
	uv tool install --editable . --force
	@mkdir -p "$${HOME}/.nvis/data"
	@if [ -f data/fsl_atlases.db ] && [ ! -f "$${HOME}/.nvis/data/fsl_atlases.db" ]; then \
		cp data/fsl_atlases.db "$${HOME}/.nvis/data/fsl_atlases.db"; \
	fi
	@echo "nVIS installed! Run 'nvis' to launch the visualizer or 'nvis --help'."

sync:
	uv sync --all-extras

cli:
	uv tool install --editable . --force

test:
	uv run pytest -v

lint:
	uv run ruff check
	uv run mypy src

format:
	uv run ruff format
	uv run ruff check --fix

clean:
	-rm -rf .pytest_cache .ruff_cache .mypy_cache build dist *.egg-info 2>/dev/null || true

help:
	@echo "nVIS Makefile targets:"
	@echo "  make install  - Sync dependencies, install editable nvis CLI, and seed atlas DB"
	@echo "  make sync     - Synchronize dependencies with uv"
	@echo "  make cli      - Install nvis CLI tool into ~/.local/bin"
	@echo "  make test     - Run full pytest test suite"
	@echo "  make lint     - Run ruff and strict mypy checks"
	@echo "  make format   - Format and auto-fix code with ruff"
	@echo "  make clean    - Remove caches and build artifacts"
