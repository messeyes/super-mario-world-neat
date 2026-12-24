# NEAT Agent Behavior Analysis (Milestone 2.7 Phase 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:test-driven-development for each task. Track steps with `- [ ]`.

**Goal:** Collect deterministic agent behavior events during episodes, derive episode movement/jump/obstacle/enemy metrics and explainable behavioral patterns, and persist versioned summaries/artifacts without changing fitness, actions, physics, evolution, or legacy workflows.

**Architecture:** A pure-stdlib `ai.behavior` package owns immutable event models, a deterministic collector reading public environment state, analyzers, thresholds, pattern detectors, and JSON serialization. `AgentRunner` optionally invokes the collector when explicitly enabled; `EpisodeResult` carries the resulting `EpisodeBehavior` only when enabled. Existing `TrainingPersistence` writes raw event timelines as atomic per-episode JSON artifacts and stores only metrics/pattern summaries in additive `training.json` keys; restored checkpoints trim behavior history alongside analytics. No Pygame imports enter the behavior package or headless path.

**Tech Stack:** Python standard library, existing NEAT-Python/Pytest stack, optional Pygame visualizer untouched.

**Spec:** Milestone 2.7 Phase 1 user request.

## Global Constraints

- Behavior collection defaults to disabled; disabled runs allocate no events and preserve existing results/output/fitness/actions/determinism.
- Collection only reads public environment/player/enemy/level/public `events` data; never mutates actions, physics, genotypes, random state, fitness, NEAT evolution, or environment counters. No wall-clock timing; simulation steps only.
- No Pygame imports from behavior, runner, evaluator, persistence, analytics, experiments, or headless CLI.
- Existing `EpisodeResult` seven-field construction and equality remain valid via an optional defaulted behavior field.
- Existing `training.json`, analytics schema, experiments, checkpoint/resume compatibility remain; behavior data is additive/versioned.
- Do not record unsupported events (e.g., do not claim enemy defeat when environment does not confirm it, do not call every landing obstacle success, do not label every enemy pass an intentional avoidance).
- Do not open a PR or merge branches.

## Review Focus

- Disabled collection must leave `EpisodeResult` exactly as before and produce no behavior metadata/artifacts.
- Collector events must have deterministic step ordering, including late-resolved obstacle/enemy outcomes and episode termination.
- Unavailable values (rates, averages, confirmed avoidances) must stay `None`, distinct from real zero values.
- Resuming an earlier checkpoint must trim behavior history consistently and never duplicate generation records; old M2.5/M2.6 metadata must load.
- Corrupt/unsupported behavior schemas/artifacts must fail clearly and never corrupt existing metadata/checkpoints.

## File Structure

- Create `src/ai/behavior/__init__.py`: public exports.
- Create `src/ai/behavior/models.py`: thresholds, event dataclasses, metrics, patterns, `EpisodeBehavior`, JSON serialization/validation.
- Create `src/ai/behavior/collector.py`: deterministic `BehaviorCollector` polling public environment state.
- Create `src/ai/behavior/analysis.py`: movement, jump, obstacle, enemy analyzers and pattern detectors.
- Modify `src/ai/agent_runner.py`: optional collector integration and defaulted `EpisodeResult.behavior`.
- Modify `src/ai/evaluator.py`: optional collection flag/threshold pass-through.
- Modify `src/ai/persistence.py`: additive behavior metadata schema, atomic episode artifacts, trimming/restore, loader.
- Modify `src/ai/evolution.py` and `src/ai/experiments.py`: trainer option, artifact persistence from evaluator results, experiment behavior summary link.
- Modify `src/ai/train.py`: `--collect-behavior` option.
- Create tests: `test_behavior_events.py`, `test_behavior_metrics.py`, `test_behavior_persistence.py`.
- Update `README.md` with behavior analysis documentation and limitations.

## Task 1: Behavior models, collector and AgentRunner integration

- [ ] Write failing tests for event ordering, movement snapshot fields, jump start/release/landing, obstacle/enemy encounter resolution, death/completion/termination, disabled default, action/fitness/random/genome invariance.
- [ ] Implement immutable event models + thresholds + serialization and `BehaviorCollector` reading public environment state.
- [ ] Integrate opt-in collection into `AgentRunner` and `Evaluator`.
- [ ] Run targeted and full regression tests.

## Task 2: Analyzers and behavioral patterns

- [ ] Write failing tests for movement, jumps (including unlanded/death/empty), obstacles (passed/collided/unresolved/pass rate denominator), enemies (confirmed collisions, unavailable avoidances, min distance), and each pattern detector/explainability/threshold configurability.
- [ ] Implement deterministic analyzers and configurable `BehaviorThresholds` pattern detectors.
- [ ] Run targeted tests.

## Task 3: Persistence and experiment compatibility

- [ ] Write failing tests for additive metadata, atomic per-episode artifact JSON, no raw events in `training.json`, experiment linkage, legacy metadata loading, schema validation, earlier-checkpoint trim/resume, corrupt artifact handling, disabled no-artifact behavior.
- [ ] Implement behavior history/artifact persistence/restore and experiment summary integration.
- [ ] Wire collection flag through `EvolutionTrainer` and `ai.train` CLI.
- [ ] Verify resumed/uninterrupted determinism with behavior enabled and no Pygame imports headless.

## Task 4: Documentation and verification

- [ ] Update README with event types, metric definitions, patterns/thresholds/caveats, storage/size implications, enable/disable instructions, legacy compatibility and limitations.
- [ ] Run fresh full `pytest`, targeted headless subprocess verification, and real CLI behavior artifact smoke test.
- [ ] Commit in logical Conventional Commits; report evidence and limitations. Do not open a PR or merge.
