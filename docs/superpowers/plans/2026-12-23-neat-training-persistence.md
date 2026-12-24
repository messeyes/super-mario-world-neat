# NEAT Training Persistence Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:test-driven-development for every code change. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Persist and resume NEAT training using `neat-python==2.0.0` checkpoints, durable best genomes, and readable training history/metadata.

**Architecture:** Add `ai.persistence` as the storage/restoration layer. It wraps the official `neat.Checkpointer` payload format with atomic writes, fingerprints `neat.Config`, saves `training.json`, best-genome snapshots, and restores populations through `neat.Checkpointer.restore_checkpoint`. `PopulationManager` accepts a restored population, `EvolutionTrainer`/`TrainingReporter` rebuild state from metadata, and `ai.train` exposes checkpoint/resume/playback options without importing Pygame in headless paths.

**Tech Stack:** Python standard library (`gzip`, `pickle`, `json`, `hashlib`, `tempfile`, `os.replace`, `difflib`), `neat-python==2.0.0`, Pytest.

**Spec:** User Milestone 2.5 requirements in the current task (checkpointing, metadata/history, best-genome persistence, resume compatibility, recovery, tests, README).

## Global Constraints

- Keep 14 observations, 4 actions, existing fitness formula, and headless/visual equivalence unchanged.
- Do not add dependencies or databases; pickle checkpoint files are trusted local artifacts only.
- Preserve existing CLI options/exit codes (`0`, `130`, `2`) and existing tests.
- `--generations` on resume means additional generations.
- Checkpoint file suffix `N` means next generation to evaluate, matching official `neat.Checkpointer`.
- Metadata/history writes and best-genome writes must be atomic; never replace valid checkpoints with partial files.

## Review Focus

- Resume after an interrupted generation must not count or record an incomplete generation.
- Reusing a checkpoint directory for a new run must not leave metadata/config inconsistent with stale files from a previous run.
- Resuming the same checkpoint twice must not duplicate history records.
- Official `restore_checkpoint` seeds `random` from `config.seed` during `Population(...)`; restoration must preserve the checkpoint's saved random state.
- Corrupt metadata/checkpoint/best-genome files must fail clearly instead of silently starting fresh.

---

### Task 1: Persistence primitives and restored population manager

**Files:**
- Create: `src/ai/persistence.py`
- Modify: `src/ai/population_manager.py`
- Test: `tests/test_persistence.py`

**Interfaces:**
- `PersistenceError(RuntimeError)`, `CheckpointError(PersistenceError)`, `ConfigurationMismatchError(CheckpointError)`
- `neat_config_fingerprint(config: neat.Config) -> str`
- `config_differences(saved: neat.Config, current: neat.Config) -> str`
- `AtomicCheckpointer(neat.Checkpointer)` accepting `preserve_existing: bool`, `last_generation: int`, `on_checkpoint` callback.
- `restore_population(checkpoint_path, new_config=None) -> tuple[neat.Population, neat.Config]` using official restoration with saved random state preserved.
- `load_metadata(directory) -> dict`, `load_best_genome(path) -> neat.DefaultGenome | None`.
- `TrainingPersistence` writing `training.json`, `best_genome.pkl`, and `best-genome-g{gen}-k{key}.pkl`.
- `PopulationManager(..., population: neat.Population | None = None)`.

- [ ] Write failing tests for config fingerprint/diff, atomic metadata, official checkpoint creation/restoration (generation, population, species, fitness, best genome, random state), corruption handling, best impetus/preserve behavior, and restored `PopulationManager`.
- [ ] Implement minimal persistence helpers + manager support.
- [ ] Run new tests, then full suite; commit (`feat: add NEAT checkpoint persistence and best genome storage`).

### Task 2: Resume-aware trainer and history preservation

**Files:**
- Modify: `src/ai/evolution.py`
- Test: `tests/test_persistence.py` / `tests/test_evolution.py`

**Interfaces:**
- `EvolutionTrainer(..., checkpoint_dir=None, checkpoint_every=1, resume=None)`
- `TrainingResult` gains optional `checkpoint_dir` / `latest_checkpoint` defaults.
- `TrainingReporter(..., history=None, best_genome=None, best_generation=None, best_fitness=None, best_episode=None, persistence=None)`.

- [ ] Write failing tests: checkpoints at intervals, fatal missing/corrupt resume, metadata/config/seed/env-seed/max-steps mismatch errors, restoring exact population/species/generation, preserved history without duplicates, preserved best when later generations are worse, additional-generations semantics, interrupted partial results, deterministic uninterrupted vs interrupted+resumed.
- [ ] Implement resume resolution using sentinel defaults so existing invalid-argument tests still raise, restore state, trim future metadata on rollback, attach checkpointer, count only newly executed generations.
- [ ] Run tests; commit (`feat: support resuming NEAT training`).

### Task 3: CLI checkpoint/resume/playback integration

**Files:**
- Modify: `src/ai/train.py`
- Test: `tests/test_train.py` or `tests/test_train_persistence.py`

**Interfaces:**
- `--checkpoint-dir`, `--checkpoint-every`, `--resume`, `--play-best`.
- Default new-session directory `checkpoints`; default interval 1.
- Resume inherits omitted `--config`/seeds/max-steps/checkpoint-every from checkpoint metadata; explicit mismatches fail with exit 2 and clear diff.
- Interrupted runs print latest checkpoint location; exit 130; visual resources always close.

- [ ] Write failing CLI tests for new explicit directory, interval, resume additional generations, omitted settings inheritance, explicit mismatch errors, corrupt/missing resume exit 2, interrupted output/location, headless no-Pygame path, visual resume equivalence, saved-best playback path.
- [ ] Implement parser and main flow while preserving existing behavior.
- [ ] Run tests; commit (`feat: add training checkpoint CLI and saved-best playback`).

### Task 4: Recovery integration tests and user documentation

**Files:**
- Test: `tests/test_train_persistence.py`
- Modify: `README.md`, `.gitignore`

- [ ] Add real interrupted subprocess/resume recovery test (SIGINT or controlled interruption) and deterministic comparison; ensure no incomplete generation claimed and prior checkpoints remain valid.
- [ ] Document checkpoint layout, metadata schema, new/resume/playback examples, `--generations` resume semantics, compatibility rules, and pickle trust warning; ignore `checkpoints/`.
- [ ] Run full test suite and manual CLI smoke checks.
- [ ] Commit tests/docs (`test: cover training persistence and recovery`, `docs: document checkpoint and resume workflow`), push branch, open PR to `develop`, report evidence.
