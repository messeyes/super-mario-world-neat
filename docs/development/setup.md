# Setup and commands

## Technologies

- Python 3.10+ (`.python-version` pins 3.13, the newest version with prebuilt
  Pygame wheels)
- [uv](https://docs.astral.sh/uv/) for the Python version, virtual environment, and
  locked dependencies
- Pygame for rendering, input, and optional audio playback
- Pytest for automated tests and Ruff for linting
- Make as the entry point for every project command
- Pure standard library asset generators (`zlib`, `struct`, `wave`, `math`)

Python dependencies are intentionally minimal: only Pygame at runtime, and Pytest and
Ruff for development (see `pyproject.toml`; exact versions are locked in `uv.lock`).
If Pygame's `mixer` module is unavailable (for example in some Python 3.14
builds), `AudioManager` automatically falls back to `ffplay`/`paplay` when
present on the system, and remains silent and safe when no audio backend is
available.

## Installation

[Install uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
make install
```

This creates `.venv/` with the pinned Python version (downloaded if missing) and
the exact versions from `uv.lock`. There is no environment to activate: `uv run`
uses it automatically.

To add a dependency, use `uv add <package>` (or `uv add --dev <package>` for
development tools) and commit both `pyproject.toml` and `uv.lock`.

## Commands

Run `make help` to list everything. The `Makefile` wraps `uv run`, so the same
commands work without Make (for example on Windows: `uv run src/main.py`).

| Command | What it does |
| --- | --- |
| `make install` | Install the pinned Python and locked dependencies |
| `make run` | Run the game |
| `make lint` / `make fix` | Check with Ruff / apply its safe fixes |
| `make test` | Run the tests (`make test ARGS="-k enemies"` for a subset) |
| `make check` | Everything CI runs: locked install, lint, and tests |
| `make assets` | Regenerate art and audio |
| `make screenshots` | Regenerate `docs/screenshots/` |
| `make clean` | Remove caches |

GitHub Actions runs `make check` on every pull request with Python 3.10 and 3.13.
