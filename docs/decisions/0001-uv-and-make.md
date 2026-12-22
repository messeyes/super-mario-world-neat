# 0001: uv and Make

Date: 2026-12-22. Status: proposed.

## Context

The project used `venv` and an unlocked `requirements.txt`, which mixed runtime and
test dependencies. Pygame 2.6.1 has prebuilt wheels up to Python 3.13; on 3.14 it is
compiled from source, which is slow and can leave out modules such as `mixer`.

## Decisions

1. **uv manages Python and dependencies.** `uv.lock` records exact versions and
   `pyproject.toml` separates Pygame from the development tools.
2. **Python is pinned to 3.13** in `.python-version`. 3.10 stays the minimum and is
   tested in CI.
3. **The code is not packaged** (`package = false`). The game runs from `src/`.
4. **The Makefile is the entry point**, and CI runs the same `make check` as
   contributors.

## Consequences

- Contributors need uv. Make is optional, since each target wraps one `uv run`.
- Move the pin to 3.14 or later once Pygame publishes wheels for it.
