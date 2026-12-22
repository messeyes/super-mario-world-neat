SHELL := /bin/bash

# --locked fails instead of silently updating uv.lock when pyproject.toml changed.
RUN := uv run --locked

# Output styling
GREEN  := $(shell tput -Txterm setaf 2 2>/dev/null || true)
YELLOW := $(shell tput -Txterm setaf 3 2>/dev/null || true)
CYAN   := $(shell tput -Txterm setaf 6 2>/dev/null || true)
RESET  := $(shell tput -Txterm sgr0 2>/dev/null || true)

.DEFAULT_GOAL := help

.PHONY: help
## Help
help: ## Show available targets
	@echo ''
	@echo 'Usage: ${YELLOW}make${RESET} ${GREEN}<target>${RESET}'
	@awk 'BEGIN {FS = ":.*?## "} { \
		if (/^[a-zA-Z_-]+:.*?##.*$$/) {printf "    ${YELLOW}%-14s${GREEN}%s${RESET}\n", $$1, $$2} \
		else if (/^## .*$$/) {printf "\n  ${CYAN}%s${RESET}\n", substr($$0,4)} \
		}' $(MAKEFILE_LIST)
	@echo ''

## Development
.PHONY: install
install: ## Install the pinned Python and locked dependencies into .venv
	uv sync --locked

.PHONY: run
run: ## Run the game
	$(RUN) src/main.py

## Checks
.PHONY: lint
lint: ## Check the code with Ruff
	$(RUN) ruff check

.PHONY: fix
fix: ## Apply Ruff's safe automatic fixes
	$(RUN) ruff check --fix

.PHONY: test
test: ## Run the tests; pass options with ARGS="-k enemies"
	$(RUN) pytest $(ARGS)

.PHONY: check
check: install ## Everything CI runs: locked install, lint and tests
	$(MAKE) lint
	$(MAKE) test

## Generated files
.PHONY: assets
assets: ## Regenerate the art and audio in assets/
	$(RUN) tools/generate_art.py
	$(RUN) tools/generate_audio.py

.PHONY: screenshots
screenshots: ## Regenerate docs/screenshots/ from the current game
	$(RUN) tools/capture_screenshots.py

## Cleanup
.PHONY: clean
clean: ## Remove caches (keeps .venv)
	rm -rf .pytest_cache .ruff_cache
	find src tests tools -type d -name __pycache__ -prune -exec rm -rf {} +
