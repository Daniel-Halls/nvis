.PHONY: all install sync tool desktop desktop-dev test lint format clean help

all: install

install:
	uv sync --all-extras
	uv tool install --editable . --force
	cargo build --release --manifest-path src-tauri/Cargo.toml
	@mkdir -p "$${HOME}/.local/bin" "$${HOME}/.nvis/data"
	@cp src-tauri/target/release/nvis-desktop "$${HOME}/.local/bin/nvis-desktop"
	@if [ -f data/fsl_atlases.db ] && [ ! -f "$${HOME}/.nvis/data/fsl_atlases.db" ]; then \
		cp data/fsl_atlases.db "$${HOME}/.nvis/data/fsl_atlases.db"; \
	fi
	@echo "nVIS standalone desktop app installed! Run 'nvis' to open it."

sync:
	uv sync --all-extras

tool:
	uv tool install --editable . --force

desktop:
	cargo build --release --manifest-path src-tauri/Cargo.toml
	@mkdir -p "$${HOME}/.local/bin"
	@cp src-tauri/target/release/nvis-desktop "$${HOME}/.local/bin/nvis-desktop"

desktop-dev:
	cargo build --manifest-path src-tauri/Cargo.toml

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
	@echo "  make install      - Sync deps, build and install the app, seed atlas DB"
	@echo "  make desktop      - Build release Rust/Tauri nvis-desktop binary"
	@echo "  make desktop-dev  - Build debug Rust/Tauri nvis-desktop binary"
	@echo "  make sync         - Synchronize Python dependencies with uv"
	@echo "  make tool         - Install the nvis launcher and engine into ~/.local/bin"
	@echo "  make test         - Run full pytest test suite"
	@echo "  make lint         - Run ruff and strict mypy checks"
	@echo "  make format       - Format and auto-fix code with ruff"
	@echo "  make clean        - Remove caches and build artifacts"
