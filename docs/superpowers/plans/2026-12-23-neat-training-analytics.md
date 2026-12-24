# Training Analytics & Experiment Management Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:test-driven-development for each task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make NEAT training measurable, comparable, and reproducible without changing evolution or fitness.

**Architecture:** Pure-stdlib `ai.analytics` collects deterministic generation, species, complexity, diversity, and stagnation metrics from completed NEAT generations. Existing `training.json` gains additive, schema-versioned analytics records; `ai.experiments` manages independent experiment directories via atomic `experiment.json` records and comparison. `TrainingViewer` gains paged analytics panels over collected data, and `ai.train` adds experiment flags while preserving existing commands.

**Tech Stack:** Python 3.14 standard library, existing `neat-python==2.0.0`, pytest, optional Pygame visualizer.

**Spec:** Milestone 2.6 request (training analytics and experiment management).

## Global Constraints

- Do not change fitness calculation, 14 observations, 4 actions, or NEAT selection/crossover/mutation/reproduction/stagnation behavior.
- No database, new dependencies, web frontend, distributed/parallel evaluation, multi-stage training, or SNES.
- Pygame remains optional and lazily imported in headless mode.
- Existing checkpoint/resume format and Milestone 2.5 `training.json` files remain readable.
- Analytics collection must not call random APIs or mutate genomes/species.
- All metadata/custom persistence writes are atomic; no duplicate generation records after resume.

## Review Focus

- Analytics collection before/after must leave `random.getstate()` unchanged and preserve deterministic evolution.
- Older `training.json` without analytics must resume successfully; newer unsupported analytics schemas and corrupt records must fail clearly.
- Interrupted+resumed runs must trim analytics/best/experiment state consistently, without duplicate generations.
- Experiment creation must never reuse/overwrite another named experiment; resume must retain original identity.
- Missing episode/species/analytics data must stay unavailable (`None`/empty), never be invented.

## File Structure

- Create `src/ai/analytics.py`: analytics dataclasses, collector, stagnation heuristics, serialization/validation.
- Create `src/ai/experiments.py`: experiment IDs, atomic records, listing, resolution, comparison, export helpers.
- Modify `src/ai/persistence.py`: additive analytics schema/history persistence, trim/restore, experiment callback hook.
- Modify `src/ai/evolution.py`: collect analytics in `TrainingReporter`, extend `GenerationStats`, wire experiment lifecycle and restored history.
- Modify `src/ai/train.py`: experiment CLI options, list/compare, experiment directory selection, import/export helpers preserved.
- Modify `src/ai/visualizer/training_viewer.py` and `window.py`: paged analytics views and key handling, optional data only.
- Create tests: `test_analytics.py`, `test_species_analytics.py`, `test_experiments.py`, `test_analytics_persistence.py`, `test_analytics_dashboard.py`; extend integration recovery coverage.
- Update `README.md`, `.gitignore` if needed.

## Task 1: Analytics collection and species metrics

- [ ] Write failing tests for population/episode/complexity metrics, missing results, species stats/age/stagnation/appearance/disappearance, empty species, diversity and configurable stagnation warnings, plus `random.getstate()` invariance.
- [ ] Implement `src/ai/analytics.py` with `collect_generation_analytics`, frozen dataclasses, thresholds, deterministic JSON conversion.
- [ ] Run targeted tests and full suite.

## Task 2: Persist analytics backward-compatibly

- [ ] Write failing tests for metadata schema fields, atomic serialization, old M2.5 metadata fallback, unsupported schema rejection, dedupe, restore trimming and deterministic interrupted/resumed analytics equality.
- [ ] Extend persistence and evolution reporting; keep legacy `history` records unchanged and store enriched metrics in `analytics_history`.
- [ ] Run targeted tests and full suite.

## Task 3: Experiment management and lifecycle

- [ ] Write failing tests for unique IDs, named/explicit directories, atomic creation, statuses, summary updates, listing including malformed entries, identity preservation on resume, and adoption of legacy directories.
- [ ] Implement `src/ai/experiments.py` and wire lifecycle hooks through persistence/trainer; preserve direct `--checkpoint-dir` behavior.
- [ ] Run targeted tests and full suite.

## Task 4: Experiment comparison and CLI

- [ ] Write failing tests for comparison fields, configuration/seed mismatch warnings, missing metrics, JSON/CSV export, CLI list/compare with no Pygame import, and experiment CLI creation/resume.
- [ ] Implement comparison/resolution and CLI flags `--experiment-name`, `--experiment-dir`, `--list-experiments`, `--compare-experiments`, `--comparison-output`.
- [ ] Verify real subprocess workflows for create, list, compare, resume, and headless `sys.modules` check.
- [ ] Run full suite.

## Task 5: Analytics dashboard

- [ ] Write failing dummy-SDL tests for views (`overview`, `fitness`, `species`, `diversity`, `experiments`), switching/paging, missing analytics/history, game renderer integration, and unchanged simulation step counts.
- [ ] Extend `TrainingViewer` and `VisualWindow` minimally; preserve existing panel/controls and headless import boundaries.
- [ ] Run visual and full suite tests.

## Task 6: Documentation and final verification

- [ ] Update README with metric definitions, species/diversity/stagnation definitions, experiment layout/statuses, CLI examples, comparisons, schema compatibility, and limitations.
- [ ] Run fresh full pytest, real CLI create/list/compare/resume/headless checks, and git status/diff review.
- [ ] Commit logical Conventional Commits, push feature branch, open PR targeting `develop` without merging, and report evidence.
