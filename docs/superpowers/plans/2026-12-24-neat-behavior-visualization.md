# Milestone 2.7 Phase 2 — Behavioral Dashboard & Episode Replay Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:test-driven-development for each task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Explore Phase 1 behavior artifacts through the existing optional Pygame dashboard and deterministic event-driven episode replay without changing training, artifact compatibility, or headless imports.

**Architecture:** `ai.behavior.reader` is a pure-stdlib, lazy, read-only artifact reader over Phase 1 `training.json` metadata summaries and individual `behavior/*.json` artifacts. `ai.behavior.replay` derives immutable trajectory/timeline data and deterministic controls from one loaded episode. `ai.behavior.comparison` compares loaded episodes plus optional external fitness/progress metadata while preserving unavailable values and compatibility warnings. `TrainingViewer` keeps the five existing analytics views and adds indexed pages for movement, jumps, obstacles, enemies, behavior patterns, comparison, and replay, with `VisualWindow` key dispatch unchanged for gameplay controls.

**Tech Stack:** Python standard library, existing `neat-python==2.0.0`, existing optional Pygame viewer, pytest with dummy SDL.

**Spec:** Milestone 2.7 Phase 2 request.

## Global Constraints

- Do not change fitness, observations, actions, NEAT behavior, checkpoint/resume semantics, or Phase 1 artifact schema.
- Only `ai.visualizer` imports Pygame; readers/analysis/replay/comparison remain headless.
- Never modify original artifacts or invent missing actions/world/enemy/player state.
- Replay is explicitly an event-driven recording visualization, not full world reconstruction.
- Preserve existing five dashboard views, navigation keys, gameplay controls, and tests.
- Missing optional values render as unavailable (`-`), never zero.

## Review Focus

- Event ordering validation must reject shuffled artifacts while preserving canonical same-step priority order.
- Replay step/seek/restart/play state must never consume randomness, mutate artifacts, or change recorded coordinates.
- Artifact selection must load only one raw timeline at a time; metadata summaries may be cached.
- Empty, incomplete, missing-movement, and corrupt artifacts must fail or display clearly without fabricated data.
- Existing dashboard tests and headless no-Pygame subprocess tests must remain unchanged and green.

## Task 1: Artifact reader and episode comparison

- [ ] Write failing tests for valid/shuffled/corrupt/missing artifacts, metadata selection, incomplete/empty episodes, comparison missing values, compatibility warnings, and pattern/jump/obstacle/enemy summaries.
- [ ] Implement `src/ai/behavior/reader.py` and `src/ai/behavior/comparison.py` using existing persistence APIs/models.
- [ ] Run targeted tests.

## Task 2: Deterministic replay model

- [ ] Write failing tests for initial frame, play/pause, restart, forward/backward/seek, speed, event markers, timeline event selection, end behavior, long-step traversal, and determinism.
- [ ] Implement `src/ai/behavior/replay.py` with immutable precomputed trajectory/marker data and bounded search.
- [ ] Run targeted tests.

## Task 3: Dashboard pages, replay, navigation, and comparison

- [ ] Write failing dummy-SDL tests for movement/jump/obstacle/enemy/behavior/comparison/replay pages, missing metrics, selection controls, extended keys, long timelines, and preserved legacy behavior.
- [ ] Extend `TrainingViewer` and minimally `VisualWindow` if required; keep rendering separate from analysis and avoid per-frame recomputation.
- [ ] Run visual dashboard tests.

## Task 4: Documentation, compatibility, and final verification

- [ ] Update README with views, navigation, artifact selection, replay controls/fidelity, comparison, compatibility, performance, and limitations.
- [ ] Run full pytest suite plus headless subprocess import checks and real CLI behavior-artifact smoke.
- [ ] Commit logical Conventional Commits; do not merge or open a pull request.

## Phase 3 — Dashboard Typography & Readability

**Goal:** Make every dashboard page and replay panel significantly more legible while keeping the existing pixel-art palette, hierarchy, functionality, and keyboard controls.

- Centralized `DashboardTypography` constants in `src/ai/visualizer/typography.py`: title scale `3` (21 px glyph height, previously `2`/14 px), headings/labels/values/annotations/legends/footer scale `2` (14 px, previously mostly `1`/7 px).
- Expanded the TrainingViewer panel from `320` to `640` logical pixels (default visual-training window `1600×540`; game viewport remains `960×540`). `VisualWindow` keeps its legacy `320` default for direct callers and accepts explicit `panel_width`.
- Added value-colored metric rows (labels cream, values gold/cyan/green/red) while preserving existing captured text and API behavior.
- Rewrote all eleven panel layouts plus replay to use dynamic panel bounds, a shared row/line grid, pixel-width wrapping, pixel-fit truncation, larger graph legends/annotations, and footer anchoring. The comparison view displays full readable labels, up to two episode columns, unavailable values as `-`, and compatibility warnings.
- Added `tests/test_dashboard_typography.py` covering all eleven views, replay metadata placement, missing-data views, bounded typography, contained/non-overlapping text, and larger `1280×720` game resolution.
- Added `|`, `[`, and `]` pixel glyphs for keyboard/navigation hints.
- Added `tools/capture_dashboard_screenshots.py` and refreshed `docs/screenshots/behavior_dashboard.png` and `behavior_replay.png` using dummy SDL drivers.
- No training, evaluation, fitness, behavior collection, artifact schema, replay state, comparison, experiment, checkpoint, or headless import behavior changed.

## Phase 4 — UI Organization: Gameplay, Cards, and Chart Axes

- Preserved the 960×540 gameplay viewport and 640-pixel information panel with separation margin; added title-row view badge and two-line navigation hint footer.
- Added reusable card/metric/chart helpers in `TrainingViewer`: grouped metric cards, value-colored metrics, titled chart cards, x/y axis lines, tick marks, adaptive tick labels, legends, empty states, and pixel-fit text.
- Reorganized all five original and six behavioral views into labeled cards: Training/Current Agent/Episode Status/Generation Statistics, Fitness summary/trends, Species summary/history/latest, Complexity/Structural Diversity/Stagnation, Experiment identity/results/storage, Movement metrics/charts, Jump metrics/timeline/distributions, Obstacle/Enemy metrics/timeline/distribution, Behavior patterns, and Comparison table/warnings.
- Total generations is supplied through an optional observer `set_total_generations` hook (existing reporter callbacks unchanged) with stored-metadata fallback.
- Replay keeps all controls and separates event/position/metadata lines with consistent spacing before the recorded-position schematic.
- Added grouping/axis/footer/replay tests and regenerated dummy-SDL screenshots: `visual_training.png`, `behavior_overview.png`, `behavior_dashboard.png`, `behavior_replay.png`.
- No training, fitness, evolution, behavior collection/persistence, replay semantics, comparison, checkpoint, experiment, or headless import behavior changed.
