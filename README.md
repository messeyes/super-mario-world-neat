# Super Mario World NEAT

A small retro 16-bit style 2D platformer environment written in Python with
Pygame, inspired by classic Super Mario World games and built as the foundation
for a future NEAT (NeuroEvolution of Augmenting Topologies) experiment.

**NEAT training supports headless and live visual modes.** Milestones 2.5–2.6
add versioned checkpoints, durable history, deterministic resume, saved-best
playback, generation/species analytics, managed experiments with comparison,
and a paged optional visual dashboard. Milestone 2.7 Phase 1 adds opt-in
deterministic episode behavior events, movement/jump/obstacle/enemy metrics,
explainable behavior pattern heuristics, and atomic behavior artifacts.
Phase 2 extends the optional Pygame dashboard with behavioral analytics pages,
event-driven episode replay, and episode comparison without changing artifact
formats or headless training. Milestone 2.7 also includes a typography and
readability pass across all eleven dashboard pages and replay using larger
pixel-font scales, wider panel layout, bounded wrapping, and the same palette.
Milestone 2.8 localizes the complete Visual Training interface and Episode
Replay into Brazilian Portuguese while leaving code, schemas, CLI, logs,
identifiers, and documentation in English.

Distributed training, a web frontend, and SNES emulation are not implemented.

## Screenshots

All visuals and audio are original assets generated procedurally by scripts in
`tools/` — no copyrighted sprites, music, or textures are used.

### Main menu and instructions

![Main menu](docs/screenshots/menu.png)

![Instructions](docs/screenshots/instructions.png)

### Three stages with distinct themes

![Stage 1 - Sunny Meadows](docs/screenshots/stage1.png)

![Stage 2 - Sunset Ridge](docs/screenshots/stage2.png)

![Stage 3 - Moonlit Citadel](docs/screenshots/stage3.png)

### Pause, Game Over and Game Complete

![Pause screen](docs/screenshots/pause.png)

![Game Over screen](docs/screenshots/game_over.png)

![Game Complete screen](docs/screenshots/game_complete.png)

### Visual training and best-agent playback

![Visual training viewer](docs/screenshots/visual_training.png)

![Best agent playback](docs/screenshots/best_agent.png)

![Behavioral dashboard overview](docs/screenshots/behavior_overview.png)

![Behavioral dashboard movement view](docs/screenshots/behavior_dashboard.png)

![Episode replay schematic](docs/screenshots/behavior_replay.png)

Brazilian Portuguese (`pt-BR`) dashboard captures:

![Visual training dashboard in Brazilian Portuguese](docs/screenshots/visual_training_pt_br.png)

![Behavioral overview in Brazilian Portuguese](docs/screenshots/behavior_overview_pt_br.png)

![Movement dashboard in Brazilian Portuguese](docs/screenshots/behavior_dashboard_pt_br.png)

![Episode replay in Brazilian Portuguese](docs/screenshots/behavior_replay_pt_br.png)

## Current Status — Milestone 2.8

Stage 1 (core simulation), Stage 1.5 (retro polish and gameplay expansion),
Milestone 2.1 (observation and action interfaces), Milestone 2.2
(NEAT-Python integration), Milestone 2.3 (fitness and evolution),
Milestone 2.4 (visual training and live agent viewer), Milestone 2.5
(training persistence and resume), Milestone 2.6 (training analytics and
experiment management), Milestone 2.7 Phase 1 (agent behavior collection and
analysis foundation), Milestone 2.7 Phase 2 (behavioral dashboard and episode
replay), and Milestone 2.8 (Brazilian Portuguese dashboard localization) are
complete:

- Original pixel art player sprites with idle, walk, run, jump, fall, hurt,
  death, and victory animations; small, big, and fire forms.
- Original 16-bit style tileset, parallax backgrounds, themed stages, coins,
  power-ups, blocks, goal flag, enemies, sparkle/poof effects, and score
  popups.
- Custom pixel bitmap font and a retro HUD with score, coins, lives, active
  form, stage name, and a flag progress ribbon.
- Main menu, instructions screen, pause overlay, stage clear overlay, Game Over
  screen, and Game Complete screen.
- Two enemy types (ground walker and flying patrol), two functional power-ups
  (mushroom and fire flower), fireball projectiles, coins, score, lives,
  temporary invulnerability, respawn, and Game Over.
- Solid, question, used, and breakable brick blocks.
- Three tile-map-based stages with increasing difficulty and campaign
  progression.
- Original chiptune background music per theme and original sound effects.
- Headless simulation with fixed timestep, independent observation API, and
  optional rendering.
- Normalized 14-entry observation vector and a four-action threshold
  controller with jump press/hold/release handling.
- NEAT-Python 2.0.0 configuration, feed-forward network factory, initial
  population manager, NEAT agent, and headless single-genome runner.
- Progress-oriented fitness evaluation, fair per-genome evaluator, official
  `Population.run()` evolution loop with per-generation statistics, and a
  headless training CLI with reproducibility controls.
- Optional live visual training viewer showing the actual NEAT-controlled
  Mario episode, episode/generation panels, and best/mean/progress history
  graph, plus visual playback of the best genome.
- Official NEAT-Python population checkpoints at configurable generation
  intervals, atomic JSON metadata and generation history, independently saved
  best-genome snapshots, deterministic `--resume` with additional-generation
  support, clear compatibility errors, and saved-best playback via
  `--play-best` or `--show-best`.
- Deterministic generation analytics (fitness distribution, episode
  completion/death rates, genome node/connection complexity), NEAT species
  snapshots (size, fitness, age, official stagnation, appearance/disappearance),
  structural diversity indicators, and documented stagnation observations.
- Managed independent experiment directories with unique IDs, atomic status and
  summary metadata, listing by ID/name, comparison with configuration/seed
  mismatch warnings, and JSON/CSV comparison export.
- Optional paged visual analytics dashboard (Overview, Fitness, Species,
  Diversity, Experiments) over only the metrics actually collected.
- Opt-in deterministic episode behavior collection: movement snapshots, jump
  start/release/landing, obstacle/gap encounters with outcomes, enemy encounters
  with confirmed interactions, and episode termination events; movement, jump,
  obstacle, and enemy metrics; explainable `IDLE`, `BACKTRACKING`,
  `REPETITIVE_JUMPING`, `UNNECESSARY_JUMPING`, and `PROGRESSIVE_MOVEMENT`
  heuristic patterns; versioned summaries in `training.json` and atomic
  per-episode JSON timeline artifacts under `behavior/`.
- Read-only behavior artifact reader, deterministic event-driven episode replay
  with timeline navigation and playback controls, multiple-episode comparison
  with compatibility warnings, and six new dashboard pages (Movement, Jumps,
  Obstacles, Enemies, Behavior, Comparison) preserving the original five pages.
- Larger, consistently configured pixel-font dashboard typography across all
  eleven analysis pages and replay, with a wider 640-pixel panel, dynamic
  graph sizing, pixel-width wrapping/fitting, value-colored metrics, and updated
  behavior dashboard/replay screenshots.
- Grouped card-based dashboard information architecture with clear gameplay/
  panel separation, current-view badges, two-line navigation hints, priority
  metric groups, titled chart axes/ticks, and visible total-generation context.
- Complete Brazilian Portuguese (`pt-BR`) Visual Training and Episode Replay
  localization via a centralized translation catalog, with Portuguese pixel
  glyphs, localized pattern explanations/warnings/statuses/navigation, and
  layout adjustments for longer labels; training logic, schemas, internal
  identifiers, CLI flags, and documentation remain English.
- 332 automated tests that run with dummy SDL drivers when rendering is
  exercised; ordinary headless tests never open a window or initialize Pygame.

## Technologies

- Python 3.10+ (developed and tested with Python 3.14)
- NEAT-Python 2.0.0 for neuroevolution genomes, populations, and networks
- Pygame for rendering, input, and optional audio playback
- Pytest for automated tests
- Pure standard library asset generators (`zlib`, `struct`, `wave`, `math`)

Python runtime dependencies are minimal: `neat-python==2.0.0`, Pygame, and
Pytest (see `requirements.txt`). If Pygame's `mixer` module is unavailable (for
example in some Python 3.14 builds), `AudioManager` automatically falls back to
`ffplay`/`paplay` when present on the system, and remains silent and safe when
no audio backend is available.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Verify the pinned NEAT-Python installation:

```bash
python -c "import neat; print(neat.__version__)"
# 2.0.0
```

## Running the Game

With the virtual environment activated:

```bash
python src/main.py
```

The window opens at 960x540 (16:9). The simulation runs at a fixed timestep
independent of rendering speed.

## Controls

### Gameplay

| Key | Action |
| --- | --- |
| Left / Right or A / D | Move |
| Space, Up, or W | Jump |
| Shift | Run |
| F or X | Fireball (fire form only) |
| R | Restart current stage |
| Esc or P | Pause |
| Enter | Next stage after clear; retry after Game Over |

Holding jump does not trigger repeated jumps. Release and press again after
landing. Stomping an enemy requires falling on it from above.

### Menus and overlays

| Screen | Controls |
| --- | --- |
| Main menu | Up/Down or W/S select; Enter/Space confirm; Left/Right adjust toggles and volume; Esc quit |
| Instructions | Enter, Esc, or Backspace returns to menu |
| Pause | Enter/Esc/P resume; R restart stage; M toggle music; S toggle SFX; Left/Right volume; Q return to menu |
| Stage Clear | Enter advances to the next stage |
| Game Over | Enter starts a new adventure; Esc returns to menu |
| Game Complete | Enter plays again from Stage 1; Esc returns to menu |

The main menu includes Start Adventure, Instructions, Music toggle, SFX toggle,
Volume adjustment, and Quit.

## Game Mechanics

### Player and lives

- The player starts with 3 lives (`rules.starting_lives`).
- Small form dies in one hit; big and fire forms shrink to small form and
  receive temporary invulnerability instead of dying.
- After taking damage the player blinks for 1.5 seconds and cannot be hurt
  repeatedly by the same or overlapping contacts.
- Dying reduces lives by one. If lives remain, the player respawns at the
  current stage spawn point after a short delay as small form with temporary
  invulnerability. At zero lives the game enters `GAME_OVER`.

### Power-ups

- **Mushroom**: turns small player into big form, allowing one damage hit.
  Walking into a mushroom marker or hitting a power block while small spawns
  one.
- **Fire Flower**: grants fire form. Press F/X to shoot a bouncing fireball
  (up to two active projectiles, with a short cooldown). Fireballs defeat
  walkers and flyers.
- Hitting a power block while already big/fire releases a Fire Flower.
- Collecting a power-up awards 500 points.

### Enemies

- **Walker**: patrols horizontally on the ground, is affected by gravity, turns
  around at solid obstacles and ledges, can be stomped from above, and hurts
  the player on side contact.
- **Flyer**: patrols horizontally around its spawn area with a vertical sine
  wave, can be stomped or hit by a fireball, and hurts the player on contact.
- Stomping an enemy bounces the player upward. Defeating an enemy awards 200
  points.

### Coins, blocks and scoring

| Event | Points |
| --- | ---: |
| Collect coin | 100 |
| Collect power-up | 500 |
| Defeat enemy (stomp or fireball) | 200 |
| Break brick as big/fire | 50 |
| Complete stage | Stage bonus (1000 / 2000 / 3000) + 100 per remaining life |

Coins are collectible ground/pickup markers and can also be released from
question blocks. Collecting a coin increments the coin counter.

Interactive blocks:

- Solid ground, dirt, stone obstacles, platforms, and pipes.
- Metal/stone blocks stop movement.
- `B` bricks are solid; big or fire form breaks them on a head bump for 50
  points, small form only bumps them.
- `?` question blocks release a coin on head bump, become used blocks, and
  award coin score.
- `!` power blocks release a mushroom when small or a fire flower when big/fire.

### Stages and progression

Stages are defined entirely by JSON tile maps in `config/levels/` and loaded by
`src/game/level.py`. Mechanics and `Environment` do not hard-code stage layouts,
so new stages can be added by creating another `levelN.json` file.

1. **Stage 1 — Sunny Meadows** (`day`): introductory stage with 2 holes,
   platforms, 4 enemies, 5 interactive blocks, 14 coins, and 2 power-ups
   (mushroom and flower).
2. **Stage 2 — Sunset Ridge** (`sunset`): wider stage with 4 holes, 18
   platforms, 6 obstacles, 11 blocks, 10 enemies, 20 coins, and 3 power-ups.
3. **Stage 3 — Moonlit Citadel** (`night_moon`): precision-focused finale with
   6 holes, 29 platforms, 15 obstacles, 12 blocks, 14 enemies, 21 coins, and 4
   power-ups.

Finishing a stage sets `COMPLETED` and awards the completion bonus. Pressing
Enter advances to the next stage while preserving score, coins, lives, and
current form. Clearing the final stage enters `GAME_COMPLETE`.

## Audio

Original chiptune WAV assets were generated by `tools/generate_audio.py` and
live in `assets/audio/`:

- Three looping background music themes: day, sunset, and night moon.
- Sound effects: jump, coin, powerup, hurt, stomp, death, level complete, game
  complete, break, fireball, block bump, and menu move/confirm/back.

`src/audio/audio_manager.py` is independent of game logic and supports music
and SFX toggles plus volume control. Game events feed sound effects through
`env.drain_events()`.

## Project Structure

```text
super-mario-world-neat/
├── assets/
│   ├── audio/                 # Original music and SFX WAV files
│   ├── backgrounds/           # Sky + parallax layers for each theme
│   ├── sprites/               # Player, enemy, item, and goal sheets
│   └── tiles/                 # Reusable 16-tile tileset
├── config/
│   ├── game.json              # Window, physics, rules, player, audio settings
│   ├── neat.ini               # NEAT-Python genome, population, and evolution settings
│   └── levels/                # level1.json / level2.json / level3.json tile maps
├── docs/screenshots/          # Real captures rendered by the game
├── src/
│   ├── ai/                    # NEAT-Python integration and evolution
│   │   ├── __init__.py
│   │   ├── agent_runner.py    # Headless single-genome episode runner
│   │   ├── config_loader.py   # NEAT config loading and schema validation
│   │   ├── evaluator.py       # Fair per-genome fitness evaluation
│   │   ├── evolution.py       # Population.run() loop, reporter, results
│   │   ├── fitness.py         # Deterministic progress-oriented fitness
│   │   ├── analytics.py       # Generation, species, diversity, stagnation metrics
│   │   ├── behavior/          # Optional deterministic behavior events and analysis
│   │   │   ├── __init__.py    # Public behavior API exports
│   │   │   ├── reader.py      # Read-only artifact reader and order validation
│   │   │   ├── replay.py      # Deterministic event-driven replay model
│   │   │   ├── comparison.py  # Episode comparison with compatibility warnings
│   │   │   ├── models.py      # Thresholds, events, metrics, patterns, JSON schema
│   │   │   ├── collector.py   # Public-state episode event collector
│   │   │   └── analysis.py    # Metrics, serialization, pattern heuristics
│   │   ├── experiments.py     # Experiment IDs, lifecycle, listing, comparison
│   │   ├── neat_agent.py      # Observations -> network -> ActionController -> Action
│   │   ├── network_factory.py # Official FeedForwardNetwork construction
│   │   ├── persistence.py     # Checkpoints, metadata, history, best genomes
│   │   ├── population_manager.py # Initial/restored population, genomes, networks
│   │   ├── train.py           # Headless/visual training CLI entry point
│   │   └── visualizer/        # Optional Pygame viewer (not imported headless)
│   │       ├── window.py      # Shared window, controls, speed, and cleanup
│   │       ├── typography.py  # Centralized dashboard type scales and panel size
│   │       ├── training_viewer.py # Localized 11-view dashboard and replay panel
│   │       ├── translations/  # Display-only localization catalogs
│   │       │   ├── __init__.py # Locale normalization/catalog loader
│   │       │   └── pt_br.py   # Brazilian Portuguese UI catalog
│   │       └── best_agent_viewer.py # In-memory best-genome playback
│   ├── audio/
│   │   └── audio_manager.py   # Music/SFX playback, toggles, volume, fallback
│   ├── game/                  # Pygame-independent simulation
│   │   ├── action_controller.py # Agent outputs to actions with jump edge state
│   │   ├── blocks.py          # Question, used, and breakable brick blocks
│   │   ├── camera.py          # Horizontal camera with viewport clamping
│   │   ├── config.py          # Configuration dataclasses and loaders
│   │   ├── enemy.py           # Walker/flyer update and spawning
│   │   ├── environment.py     # State machine, rules, observations, events
│   │   ├── items.py           # Coins, power-ups, projectiles
│   │   ├── level.py           # Tile-map loader and collision geometry
│   │   ├── mario.py           # Player entity and forms
│   │   ├── observation.py     # Feature extraction and normalization
│   │   ├── physics.py         # Fixed-timestep physics and AABB resolution
│   │   └── platform.py        # Solid platforms and obstacles
│   ├── visualization/
│   │   ├── pixel_font.py      # Original 5x7 bitmap font
│   │   ├── renderer.py        # Parallax world, sprites, HUD, and screens
│   │   └── sprites.py         # Sprite sheet loading and animation helpers
│   └── main.py                # Menu/session flow and fixed-timestep loop
├── tests/                     # 332 automated tests
├── tools/
│   ├── capture_screenshots.py # Renders real screenshots with dummy SDL video
│   ├── capture_dashboard_screenshots.py # Renders pt-BR dashboard/replay PNGs
│   ├── generate_art.py        # Original pixel art generator
│   └── generate_audio.py      # Original chiptune audio generator
├── requirements.txt
└── README.md
```

Game logic in `src/game/` does not import Pygame. Rendering and audio are
separate layers, so the environment can run without a window, display, or audio
device for fast simulation and future training.

## Environment API (NEAT-ready)

`Environment` exposes a render-independent episode interface in
`src/game/environment.py`:

| Operation | Method / property |
| --- | --- |
| Start / restart a match | `reset(seed=None)` returns the raw observation dict |
| Advance one timestep | `step(action=None, dt=None)` uses the fixed timestep by default |
| Raw observation dict | `get_observation()` |
| Normalized 14-entry vector | `get_observation_vector()` returns `tuple[float, ...]` |
| Player state | `get_player_state()` |
| Enemy states | `get_enemy_states()` (includes dead enemies with `alive=False`) |
| Progress | `get_progress()` or `progress` (0.0 to 1.0) |
| Death | `is_dead` (`DEAD` or `GAME_OVER`) |
| Completion | `is_completed` / `completed` (`COMPLETED` or `GAME_COMPLETE`) |
| Episode finished | `done` (stage or campaign completed, or game over) |
| Full status snapshot | `get_status()` |
| Restart current stage | `restart_level()` |
| Advance after clearing a stage | `advance_level()` |

- States: `PLAYING`, `DEAD`, `COMPLETED`, `GAME_OVER`, `GAME_COMPLETE`.
- `Environment(config, level=None, seed=None)` accepts an optional integer
  seed; `reset(seed=...)` can change it between episodes. The simulation is
  deterministic and currently uses no random numbers, so the seed is retained
  as part of the reproducible episode interface.
- `env.time` tracks deterministic simulation time.
- `Renderer` and `AudioManager` are separate layers; the environment never
  imports Pygame and works entirely headless.

```python
from game.action_controller import ActionController
from game.environment import Environment

env = Environment(seed=42)
controller = ActionController(threshold=0.5)

while not env.done:
    outputs = [1.0, 0.0, 0.0, 1.0]  # right, left, jump, run
    action = controller.to_action(outputs)
    env.step(action)
    observations = env.get_observation_vector()
```

Commands `env.step(...)` advance one fixed physics step (`1/60` s by default)
or a caller-provided `dt`. Stage transitions are explicit: when a stage is
`COMPLETED`, call `env.advance_level()` to continue the campaign. `env.reset()`
starts a fresh episode.

## Observation System

`src/game/observation.py` turns game state into a fixed-order numeric vector of
14 values. Feature extraction (`extract_features(env)`) and normalization
(`normalize_features(features, config, level_width=..., level_height=...)`) are
separate steps; `observe(env)` combines both. Extraction reads environment,
level, and entity state only, never rendering data.

| Index | Name | Observation | Normalization |
| ---: | --- | --- | --- |
| 1 | `player_x` | Player left position | `x / level.width`, clamped `[0, 1]` |
| 2 | `player_y` | Player top position | `y / level.height`, clamped `[0, 1]` |
| 3 | `velocity_x` | Horizontal velocity | `vx / run_max_speed`, clamped `[-1, 1]` |
| 4 | `velocity_y` | Vertical velocity | `vy / max_fall_speed`, clamped `[-1, 1]` |
| 5 | `grounded` | Contact with ground | `1.0` true, `0.0` false |
| 6 | `running` | Running above walk speed | `1.0` if `abs(vx) > walk_max_speed`, else `0.0` |
| 7 | `next_gap_distance` | Distance to next hole ahead | `distance / lookahead`, clamped `[0, 1]`; `-1.0` if absent |
| 8 | `next_gap_width` | Width of next hole ahead | `width / lookahead`, clamped `[0, 1]`; `-1.0` if absent |
| 9 | `next_enemy_distance` | Distance to next alive enemy ahead | `distance / lookahead`, clamped `[0, 1]`; `-1.0` if absent |
| 10 | `enemy_vertical_difference` | Enemy center Y minus player center Y | difference `/ level.height`, clamped `[-1, 1]`; `0.0` if absent |
| 11 | `next_obstacle_distance` | Distance to next pipe/obstacle ahead | `distance / lookahead`, clamped `[0, 1]`; `-1.0` if absent |
| 12 | `next_platform_distance` | Distance to next platform ahead | `distance / lookahead`, clamped `[0, 1]`; `-1.0` if absent |
| 13 | `goal_distance` | Horizontal distance to stage finish | `distance / level.width`, clamped `[0, 1]` |
| 14 | `player_state` | Dead, small, big, or fire state | `dead=0.0`, `small=1/3`, `big=2/3`, `fire=1.0` |

`lookahead` comes from `config.observation.lookahead` (320 units by default).
Distances are measured from the player's right edge to the object's left edge
and only objects ahead within the lookahead window are reported. Absence is
explicit: `-1.0` for distance/width slots; `0.0` for the vertical difference
(when enemy distance is `-1.0`). Boolean slots use `1.0`/`0.0`. The vector and
the absence values are deterministic for the same environment state.

## Action Controller

`src/game/action_controller.py` maps numeric agent outputs to game
`Action` commands without reading keyboard events:

| Output index | Action |
| ---: | --- |
| 1 | Right |
| 2 | Left |
| 3 | Jump |
| 4 | Run |

- An output activates its action when `value >= threshold` (default `0.5`,
  configurable via `ActionController(threshold=...)`).
- Right and left are mutually exclusive: if both are active, both are turned
  off for that frame.
- Other actions combine freely (for example right + jump + run).
- Jump tracks `JumpState.RELEASED`, `PRESSED`, and `HELD`. A jump occurs on the
  press edge; holding does not produce repeated jumps. The player must release
  jump and be on the ground (or land) before a new press can jump again.
- Outputs must be four finite numbers; invalid input raises `ValueError`.
- `controller.jump_state`, `jump_pressed`, and `jump_held` expose the current
  jump phase, and `controller.reset()` clears it between episodes.

The controller is independent of Pygame and can drive the same `Environment`
used by the manual keyboard loop in `src/main.py`; manual input and agent
input are not mixed inside the controller.

## NEAT Integration

[NEAT-Python](https://neat-python.readthedocs.io/en/latest/) (NeuroEvolution of
Augmenting Topologies) is used because it provides genome representation,
speciation, population initialization, and network construction directly, while
the game keeps its own deterministic observation and action interfaces. NEAT is
a good fit for this platformer experiment: it can start with small networks and
gradually grow topology, and population diversity is maintained through
speciation. Milestones 2.2 through 2.5 integrate NEAT-Python 2.0.0 from initial
population creation through deterministic episode evaluation, fitness
assignment, multi-generation evolution using the official `Population.run()`
API, optional live visual training and best-agent playback, and official
checkpoint persistence/resume with durable JSON metadata and best-genome
snapshots. Training dashboards, distributed training, and SNES emulation are
not part of this milestone.

### Installing and verifying NEAT-Python

The dependency is pinned in `requirements.txt` as `neat-python==2.0.0`.
Install all dependencies and verify the imported version as shown in
[Installation](#installation). `neat.Config` is used to read `config/neat.ini`;
network creation uses the official
`neat.nn.FeedForwardNetwork.create(genome, config)` API rather than manual
neural-network math.

### Configuration (`config/neat.ini`)

The INI file contains `[NEAT]`, `[DefaultGenome]`, `[DefaultSpeciesSet]`,
`[DefaultStagnation]`, and `[DefaultReproduction]` sections required by
NEAT-Python 2.0.0. Initial values:

| Setting | Initial value |
| --- | --- |
| `pop_size` | `100` |
| `num_inputs` / `num_outputs` / `num_hidden` | `14` / `4` / `0` |
| `feed_forward` | `True` |
| `initial_connection` | `full_direct` |
| `activation_default` / `activation_options` | `sigmoid` / `sigmoid` |
| `aggregation_default` / `aggregation_options` | `sum` / `sum` |
| `fitness_criterion` | `max` |
| `seed` | `0` |

These are starting points, not permanent constants; edit `config/neat.ini` to
tune population, genome, and seed values. The 14-input/4-output contract is
intentionally tied to `OBSERVATION_SIZE` and `ACTION_COUNT` from the game
package, so the observation and action contracts have a single source of truth.
`config_loader.py` validates file existence, parses the NEAT configuration,
checks input/output counts, population size, hidden-node count, and
feed-forward compatibility, and raises `FileNotFoundError` or
`NeatConfigurationError` (a `ValueError`) with a clear message on invalid
configuration.

### Neural network factory

`NetworkFactory(config)` validates the configuration and exposes
`num_inputs`/`num_outputs`. `create_network(genome)` calls
`neat.nn.FeedForwardNetwork.create` and verifies the resulting network has
exactly 14 inputs and 4 outputs. Invalid dimensions raise `ValueError`; calling
`network.activate(...)` with the wrong input count is also rejected by
NEAT-Python.

### Population manager

`PopulationManager` loads or accepts a NEAT configuration, initializes an
initial population with `neat.Population`, exposes the genomes/individuals, and
creates networks through the factory:

```python
from ai.config_loader import load_neat_config
from ai.network_factory import NetworkFactory
from ai.population_manager import PopulationManager

config = load_neat_config()  # config/neat.ini by default
manager = PopulationManager(config, seed=42)
print(manager.info())
genome = manager.get_genome(manager.genome_ids[0])
network = manager.create_network(genome)
```

`manager.genomes` maps genome IDs to `neat.DefaultGenome` objects,
`genome_ids` lists them, and `create_networks()` builds one network per genome.
Fitness is left unset (`genome.fitness is None`). The manager does **not** call
`Population.run()`, perform selection, mutate, or evaluate any artificial
fitness.

### Observation inputs and action outputs

The NEAT agent reuses the existing 14-entry observation vector in its fixed
order, without defining a second observation system:

| Input | Observation |
| ---: | --- |
| 1 | `player_x` |
| 2 | `player_y` |
| 3 | `velocity_x` |
| 4 | `velocity_y` |
| 5 | `grounded` |
| 6 | `running` |
| 7 | `next_gap_distance` |
| 8 | `next_gap_width` |
| 9 | `next_enemy_distance` |
| 10 | `enemy_vertical_difference` |
| 11 | `next_obstacle_distance` |
| 12 | `next_platform_distance` |
| 13 | `goal_distance` |
| 14 | `player_state` |

Network outputs use the existing four-action contract through
`ActionController`: index 1 `right`, index 2 `left`, index 3 `jump`, index 4
`run`. `NeatAgent.activate(observations)` returns the network's four finite
outputs; `choose_action(observations)` passes those outputs through
`ActionController.to_action`, preserving threshold activation, right/left
cancellation, and jump press/hold/release behavior; `act(env)` obtains the
environment observation vector and performs both steps. `agent.reset()` clears
controller jump state between episodes.

```python
from ai.neat_agent import NeatAgent
from game.environment import Environment

env = Environment(seed=7)
agent = NeatAgent(network)
while not env.done and not env.is_dead:
    env.step(agent.act(env))
```

### Running an individual genome

`AgentRunner` runs one genome for a headless episode: it creates a network,
resets a fresh environment, repeatedly collects observations, activates the
network, converts outputs through `ActionController`, and steps the environment
until stage completion, death, or the configurable `max_steps` limit:

```python
from ai.agent_runner import AgentRunner

runner = AgentRunner(config, max_steps=500, seed=7)
result = runner.run_genome(genome)
print(result.timesteps, result.distance_traveled, result.final_state)
print(result.stage, result.died, result.completed)
```

`EpisodeResult` reports `timesteps`, `distance_traveled` (signed horizontal
displacement from episode start), `final_state`, `stage` (current level index),
`died` (`DEAD` or `GAME_OVER`), `completed` (`COMPLETED` or `GAME_COMPLETE`),
and `max_progress` (maximum 0.0–1.0 `env.get_progress()` observed during the
episode). `AgentRunner` also accepts an existing `Environment` for custom
levels/tests, calls `env.reset(seed=...)` for every genome, accepts an optional
per-run seed, and never imports Pygame. `AgentRunner` reports the episode only;
fitness assignment and generation tracking belong to the evaluator and
evolution layers below.

`distance_traveled` is informational and is not used as a reward. Backward
movement produces a negative value: with the default `config/neat.ini`
(`seed=0`) and an early seed, a genome can move the player from `spawn_x=60`
back to `x=0`, yielding `distance_traveled=-60.0` and `max_progress=0.0`.
That is expected signed displacement, not a physics or progress bug.

### Fitness evaluation

`src/ai/fitness.py` defines `compute_fitness(episode, max_steps)`:

```text
fitness = 100 * progress
        + (100 if episode.completed else 0)
        + 10 * (timesteps / max_steps) * progress
```

- `progress` is `episode.max_progress`, the maximum normalized
  `env.get_progress()` reached during the episode, clamped to `[0, 1]`.
- `timesteps` is clamped to non-negative and capped at `max_steps` in the
  survival ratio.
- Forward progress is primary. Stage completion adds a fixed 100-point bonus,
  which is larger than any non-completion survival bonus.
- Survival is secondary and multiplies `progress`, so an agent that stands
  still or backtracks receives `0.0` no matter how long it survives.
- Progress is preserved after death: dying does not erase the best progress
  reached earlier in the episode.
- `distance_traveled` is ignored. Examples: stationary = `0.0`; backward
  `-60.0` with zero progress = `0.0`; 50% progress at 250/1000 steps =
  `51.25`; death after 40% progress at 200/1000 steps = `40.8`; completing with
  full progress at 100/1000 steps = `201.0`.

Fitness is deterministic for the same episode and `max_steps`; invalid
`max_steps` values raise `TypeError` or `ValueError`.

### Evaluator

`Evaluator(config, env_seed=0, max_steps=1000)` reuses `AgentRunner`,
`NetworkFactory`, `NeatAgent`, `ActionController`, and `Environment`:

```python
from ai.evaluator import Evaluator

evaluator = Evaluator(config, env_seed=7, max_steps=500)
evaluation = evaluator.evaluate_genome(genome)
print(evaluation.genome_key, evaluation.fitness, evaluation.episode.max_progress)
```

- `evaluate_genome(genome)` runs one episode, computes fitness, assigns
  `genome.fitness`, and returns `GenomeEvaluation(genome_key, fitness, episode)`.
- `evaluate_population([(key, genome), ...])` evaluates each genome, assigns
  each genome's own fitness, stores `last_results` keyed by `genome.key`, and
  returns the same dictionary.
- Every genome uses the same configured environment seed, independent of the
  NEAT seed. Each episode creates a fresh network/controller and calls
  `env.reset(seed=env_seed)`, so episode state does not leak between genomes.
- The environment seed is validated as an integer and `max_steps` as a positive
  integer.

### Evolution and training

`EvolutionTrainer` uses `PopulationManager` and calls the official
`Population.run(fitness_function, n=generations)` without manual selection,
crossover, or mutation:

```python
from ai.evolution import EvolutionTrainer

trainer = EvolutionTrainer(
    "config/neat.ini",
    generations=2,
    neat_seed=42,
    env_seed=7,
    max_steps=200,
)
result = trainer.run()
print(result.generations_run, result.best_fitness)
print(result.best_generation, result.best_episode)
```

`TrainingReporter` subclasses `neat.reporting.BaseReporter` and prints one
terminal-readable line per generation:

```text
Generation 0 | best=... | mean=... | min=... | species=... | evaluated=... | best_progress=... | completed=...
```

`GenerationStats` records generation, best/mean/min fitness, species count,
evaluated genomes, best progress among the population, and completed count.
`TrainingResult` reports generations run, all generation stats, the best genome
selected by NEAT, the generation where it was found, its fitness, its episode
result (including `completed` and `max_progress`), and whether training was
interrupted. Best-genome metadata is captured per generation and updated only
when NEAT reports a strictly higher fitness, so a late generation cannot attach
its episode to an earlier best genome.

A training episode stops at stage completion, death, or `max_steps`.
Completing a stage ends that genome's episode and earns the completion bonus;
it does not automatically stop the whole training run or advance to another
stage. Training stops after `generations`, or earlier through the official NEAT
fitness termination settings (`fitness_criterion` and `fitness_threshold` in
`config/neat.ini`). `KeyboardInterrupt` is caught and returns the completed
generations and best genome found so far.

### Headless training CLI

```bash
PYTHONPATH=src python -m ai.train \
  --config config/neat.ini \
  --generations 2 \
  --seed 42 \
  --env-seed 7 \
  --max-steps 200
```

- `--config` defaults to `config/neat.ini` for new training; when resuming and
  omitted, the saved checkpoint configuration is used.
- `--generations` (positive int) defaults to `10`. With `--resume`, it is the
  number of **additional** generations to execute after the restored
  generation.
- `--seed` overrides the NEAT seed; when omitted, new training uses the
  `[NEAT] seed` from the config and resume inherits the saved seed.
- `--env-seed` (int) defaults to `0` for new training and inherits the saved
  value on resume.
- `--max-steps` (positive int) defaults to `1000` and inherits the saved value
  on resume.
- `--checkpoint-dir` defaults to `checkpoints` for new training and the
  resumed checkpoint's directory on resume (an explicit different directory is
  rejected).
- `--checkpoint-every` (positive int) defaults to `1` generation and inherits
  the saved interval on resume unless explicitly changed.
- `--resume` takes a `neat-checkpoint-N` file and restores generation `N`.
- `--play-best` takes a checkpoint directory and plays its saved best genome
  visually without running training.
- `--experiment-name NAME` creates a new managed experiment under
  `--experiments-dir` (default `checkpoints`) with a unique slug/ID directory.
- `--experiment-dir PATH` uses an explicit new experiment directory;
  `--experiments-dir PATH` sets the base for named experiments, listing, and
  comparison.
- `--list-experiments` lists stored experiments and exits; `--compare-experiments
  ID_OR_NAME ...` compares two or more experiments, optionally exporting with
  `--comparison-output PATH` (`.json` or `.csv`).
- `--collect-behavior` enables deterministic episode behavior collection and
  artifact persistence; it is disabled by default.

The command is headless by default, prints each generation line, then prints a
`Best genome:` line with id, fitness, generation, stage, progress, completed,
died, timesteps, and signed distance. It returns exit code `0` on normal
completion, `130` when interrupted, and `2` for invalid arguments, missing or
invalid configuration, incompatible resume settings, or corrupt checkpoints.
Full graphical rendering is not used unless `--visual`, `--show-best`, or
`--play-best` is requested, and headless runs never import Pygame.

### Training analytics and experiment management

Analytics are collected from completed generations without consuming or
modifying Python's random state, genome structures, selection, crossover,
mutation, fitness, or NEAT stagnation behavior. `GenerationStats` retains its
original eight fields (best/mean/min fitness, species count, evaluated genomes,
best progress, completed count, generation) and adds optional derived fields;
unavailable metrics remain `None` rather than being invented. Full nested
analytics are persisted in `training.json`.

#### Metric definitions

- **Population:** population size, number of genomes with finite fitness,
  best/mean/min fitness, population fitness standard deviation
  (`sqrt(mean((fitness - mean)^2))`), and best-fitness improvement versus the
  previous recorded generation when one exists.
- **Episodes:** based only on per-genome evaluator episode results. Progress is
  clamped to `[0, 1]`. Records include reliable episode count, best and mean
  progress, completed count/rate, death count/rate, and mean timesteps. Missing
  results produce `None` rates/progress/timesteps and zero counts.
- **Genome complexity:** average, minimum, and maximum number of node records
  (`len(genome.nodes)`) and connection records (`len(genome.connections)`) over
  population genomes, plus count distributions. These are structural counts,
  not pairwise genome distance. No genome is modified.
- **Species:** taken after evaluation from `DefaultSpeciesSet`. Each species
  records sorted ID, member count, finite member fitness best/mean, age
  (`generation - created`), official `last_improved` / stagnation age,
  stagnant flag using `config.stagnation_config.max_stagnation` when available,
  representative key, and sorted member keys. Population species metrics include
  largest/smallest/average size, size distribution, newly appearing IDs, and IDs
  that disappeared versus the previous analytics record. First generation
  species count as appearing.
- **Diversity indicators:** average node/connection counts, distinct
  `(node_count, connection_count)` structure count and ratio over population,
  species population-size distribution, and Shannon entropy (base 2) of that
  species-size distribution. Species count alone is **not** treated as genetic
  diversity and no expensive pairwise distance analysis is performed.
- **Stagnation observations:** trailing consecutive generations without a
  strict best-fitness improvement, consecutive species-count declines, and
  consecutive distinct-structure-count declines. Configurable thresholds default
  to best fitness `10`, species decline `5`, and structural diversity decline
  `3` generations (`EvolutionTrainer(stagnation_thresholds=...)` accepts a
  `StagnationThresholds` object or mapping). Exceeded thresholds produce warning
  strings only; they never alter NEAT or the configured stagnation algorithm.

#### Analytics schema and resume compatibility

`training.json` keeps all Milestone 2.5 fields and adds
`analytics_schema_version: 1` and `analytics_history`, a list of nested records
containing `population`, `episodes`, `complexity`, `species`, `diversity`, and
`stagnation` sections. There is no second history file. Writes remain atomic.
Metadata from Milestone 2.5 without these keys is read as schema version `0`
with no prior analytics; subsequent completed generations add version-1
records. Unknown future schema versions, malformed analytics records, duplicate
or out-of-range generations are rejected with checkpoint errors (CLI exit `2`).
Resume filters analytics to generations before the restored checkpoint,
deduplicates generation records, extends history deterministically, and retains
analytics compatibility with older checkpoints. Training results from an
uninterrupted run and an interrupted+resumed run with equal settings remain
identical, including analytics.

#### Managed experiments and directory layout

Named or explicit managed experiments live in independent directories, each
containing its own `experiment.json`, `training.json`, checkpoints, and best
genome snapshots:

```text
checkpoints/baseline/
├── experiment.json             # Identity, status, configuration summary
├── training.json               # History + versioned analytics
├── neat-checkpoint-1
├── best_genome.pkl
└── best-genome-g0-k123.pkl
```

`--experiment-name baseline` creates the first as `checkpoints/baseline`, and
later same-name runs receive unique suffix IDs such as `baseline-2` without
overwriting existing data. Explicit `--experiment-dir` or managed
`--checkpoint-dir` directories reject existing nonempty content. Legacy direct
`--checkpoint-dir` runs without experiment flags remain compatible; resuming a
legacy directory adopts an experiment record using the directory name while
preserving stored training metadata. Resume always preserves the original
experiment ID and name, rejects conflicting `--experiment-name` /
`--experiment-dir` / `--checkpoint-dir`, and updates status to `RUNNING` then
`COMPLETED` or `INTERRUPTED` (`FAILED` on execution errors). Resuming an older
checkpoint trims both training history and the experiment summary to the
restored branch.

Experiment metadata is written atomically and includes schema/project
versions, ID, name, status (`CREATED`, `RUNNING`, `COMPLETED`, `INTERRUPTED`,
`FAILED`), timestamps, training configuration summary/fingerprint, seeds,
maximum steps, generations executed, best fitness/generation/progress, latest
mean fitness, evaluated/completed counts, completion/death metrics, species
count, average complexity, checkpoint directory/latest checkpoint, and error
text if failed. Training history remains in `training.json`, referenced by
`experiment.json`.

#### Listing and comparing experiments

```bash
# Named independent experiments (headless)
PYTHONPATH=src python -m ai.train --generations 100 --experiment-name baseline \
  --seed 42 --env-seed 7 --max-steps 1000

PYTHONPATH=src python -m ai.train --generations 100 --experiment-name treatment \
  --seed 43 --env-seed 7 --max-steps 1000

# Optional explicit experiment directory
PYTHONPATH=src python -m ai.train --generations 100 \
  --experiment-dir checkpoints/custom --experiment-name custom

# List stored experiments (defaults to checkpoints)
PYTHONPATH=src python -m ai.train --list-experiments

# Compare by unique ID, name, or path and export JSON or CSV
PYTHONPATH=src python -m ai.train \
  --compare-experiments baseline treatment \
  --comparison-output comparison.json
```

Comparison output shows ID, name, status, NEAT configuration fingerprint,
training/environment seeds, max steps, generations executed, best fitness,
best generation, last mean fitness, best progress, completed/evaluated episodes,
completion rate, death count/rate, species count, average node/connection
counts, latest checkpoint, and checkpoint directory. Missing fields render as
`unavailable`. Explicit warnings identify differing config fingerprints, seeds,
or max steps as not directly equivalent and flag incomplete experiments.
`.json` and `.csv` exports are written with standard-library modules only;
listing and comparison never import Pygame. Optionally use `--experiments-dir`
to choose a different base directory; `--checkpoint-dir` also acts as the base
for listing/comparison when provided without training.

### Agent behavior analysis (Milestone 2.7 Phase 1)

Behavior analysis is opt-in and purely observational. It does not change agent
actions, environment physics, fitness, selection, crossover, mutation, NEAT
random state, or checkpoint/resume determinism, and it never imports Pygame.
Collection defaults to **disabled**, so normal headless training keeps its
existing allocations, outputs, metadata semantics, and results. Enable it with
`--collect-behavior` or programmatically:

```python
from ai.agent_runner import AgentRunner

runner = AgentRunner("config/neat.ini", max_steps=1000, collect_behavior=True)
result = runner.run_genome(genome, seed=7)
if result.behavior is not None:
    print(result.behavior.movement, result.behavior.patterns)
```

`AgentRunner(..., collect_behavior=True, behavior_thresholds=...)`,
`Evaluator(..., collect_behavior=True)`, and
`EvolutionTrainer(..., collect_behavior=True, behavior_thresholds=...)` accept
the same opt-in. `EpisodeResult.behavior` is `None` when disabled and an
`EpisodeBehavior` when enabled; its original seven fields are unchanged.

#### Collected events

Events are immutable step-indexed records sorted deterministically by
simulation step and event category (no wall-clock timestamps). Collection reads
only public environment state, player/enemy/level attributes, emitted
environment events, and action jump/run flags without mutating them.

- **Movement** (`movement`): every simulation step records step, player `x`/`y`,
  horizontal/vertical velocity `vx`/`vy`, direction (`left`, `right`, `idle`
  using the configured deadzone), grounded state, and running state (speed
  above `walk_max_speed` when physics config is available).
- **Jump** (`jump_start`, `jump_release`, `jump_landing`): jumps are linked by
  jump id. Start records step/position; input release records step, duration,
  displacement and position; landing records duration, end position, and
  horizontal displacement. Release is detected from action reset transitions
  when actions are available. Unlanded jumps remain starts without landings.
- **Obstacle/gap encounter** (`obstacle_encounter`): level `obstacles`
  (kind preserved, e.g. `pipe`/`obstacle`) and holes (`kind="gap"`) are
  encountered when ahead within the configured horizontal distance. Each event
  records encounter step/position/distance and a final outcome: `passed`
  (player moved fully past), `collided` (body contact with obstacle or falling
  into gap), or `unresolved` at episode end. Resolution step/position is kept
  when resolved.
- **Enemy encounter** (`enemy_encounter`): alive enemies ahead within the
  configured horizontal encounter distance record enemy id/kind, horizontal gap
  distance, relative center vertical position, and final outcome. `stomp`
  (environment `stomp` event during player/enemy overlap), `damage`
  (environment `hurt`/`death` during overlap), `no_collision` (passed without
  collision), `other_interaction` (environment confirmed interaction without
  player-enemy proximity), or `unresolved`. A boolean `collision` and optional
  interaction event (`stomp`/`hurt`/`death`) are retained. Defeat is not
  inferred without an environment event.
- **Episode** (`episode_death`, `episode_completion`, `episode_termination`):
  death and completion are recorded on state transitions; termination records
  final step/position and reason (`death`, `completion`, `max_steps`, or
  `terminated`).

#### Derived metrics

All metrics are deterministic functions of the recorded events and episode
context. Unavailable values are `None`; zero is used only for genuine zero
counts/measurements. Empty and incomplete episodes are valid.

- **Movement:** sample count, total horizontal displacement (`end_x - start_x`),
  total horizontal distance traveled (sum of absolute step-to-step `x` changes),
  average sampled horizontal velocity, maximum absolute horizontal velocity,
  time moving (`|vx| > deadzone`), time idle (`<= deadzone`), time moving
  backward (subset with negative velocity/direction), grounded/running steps,
  and movement efficiency (`net displacement / path distance` when path
  distance > 0, otherwise `None`; signed, so backtracking is negative).
- **Jumps:** jumps, landed/unlanded counts, jump releases, average/maximum
  landed jump duration, average horizontal displacement per landed jump,
  jumps ending in death versus non-death episode termination, and jump
  frequency (`jumps / timesteps`, `None` for zero timesteps). Unavailable
  averages/maxima stay `None`.
- **Obstacles:** encounters, passed, collisions, unresolved, pass/collision
  rates only when encounters > 0 (else `None`), and min/average/max encounter
  distance. Passing a gap/obstacle is not itself labeled a successful intended
  maneuver.
- **Enemies:** encounters, confirmed collisions, minimum/average encounter
  distance, stomps, damage collisions, no-collision passes, other confirmed
  interactions, unresolved count, and `confirmed_avoidances`. The runtime has
  no explicit dodge/avoidance event, so `confirmed_avoidances` is always `None`
  rather than inferring intent from passing an enemy.

#### Behavioral pattern heuristics and thresholds

Patterns are observable classifications, not claims about network intention.
Each `BehaviorPattern` contains the uppercase identifier, relevant step
interval (`start_step`/`end_step`), supporting metrics, and a concise
explanation. Defaults live in `BehaviorThresholds` and can be overridden with
a dataclass or mapping (never scattered constants):

| Pattern | Detection heuristic | Default thresholds |
| --- | --- | --- |
| `IDLE` | Longest idle run meets minimum and total idle fraction meets minimum. | `idle_velocity_threshold=0.01`, `idle_min_steps=30`, `idle_min_fraction=0.5` |
| `BACKTRACKING` | Enough backward samples and fraction, with net displacement at or below threshold. | `backtracking_min_backward_steps=10`, `backtracking_min_backward_fraction=0.25`, `backtracking_max_net_displacement=0.0` |
| `REPETITIVE_JUMPING` | At least N jump starts occur within a sliding step window. | `repetitive_jump_min_jumps=4`, `repetitive_jump_window_steps=100` |
| `UNNECESSARY_JUMPING` | Landed jumps with horizontal displacement at/below limit, with no obstacle/enemy encounter interval within a context margin. | `unnecessary_jump_min_jumps=3`, `unnecessary_jump_max_horizontal_displacement=8.0`, `unnecessary_jump_context_steps=30` |
| `PROGRESSIVE_MOVEMENT` | Enough samples, net displacement threshold, and forward-sample fraction threshold. | `progressive_min_steps=20`, `progressive_min_displacement=50.0`, `progressive_min_forward_fraction=0.5` |

Collection encounter distances default to `obstacle_encounter_distance=80.0`
and `enemy_encounter_distance=64.0` pixels. Heuristics can flag normal
exploration or required jumps; they are descriptive observations only and do
not modify NEAT or fitness.

#### Behavior persistence format and compatibility

When collection is enabled and checkpoint persistence is active:

```text
checkpoints/behavior-run/
├── training.json                    # Additive behavior summaries + legacy fields
├── experiment.json                  # Optional behavior summary link
├── neat-checkpoint-1
└── behavior/
    ├── episode-g0-k1.json           # Full raw event timeline for one episode
    └── episode-g0-k2.json
```

`training.json` adds `behavior_schema_version` (`0` when no behavior data,
`1` when present), `behavior_artifacts` (`null` or `"behavior"`), and
`behavior_history`. Each generation entry contains sorted per-episode records:
`genome_key`, safe relative `artifact` path, and a summary containing episode
context, movement/jump/obstacle/enemy metrics, and patterns — **no raw events**.
Full timelines (all events plus summary) are written as pretty-printed
JSON-compatible data to `behavior/episode-g{generation}-k{genome_key}.json`
using atomic temp-file/`fsync`/replace writes. Raw artifacts use only JSON
primitives (no pickled objects). If collection is disabled, no `behavior/`
directory or artifacts are created.

Experiment metadata additively records `behavior_schema_version` and a
`behavior` summary (latest generation, episodes analyzed, aggregate pattern
counts, artifact directory, and reference to `behavior_history` in
`training.json`). Older `training.json` and `experiment.json` files without
behavior keys load as version `0` with empty/`None` behavior data and remain
resumable. Unknown future schemas, malformed summaries, raw events embedded in
metadata, unsafe artifact paths, and corrupt artifacts fail clearly. Resume
trims `behavior_history` to generations before the restored checkpoint,
deduplicates generation entries, deterministically reproduces artifacts, and
updates the experiment summary; unreferenced artifacts from an abandoned
future branch may remain on disk until overwritten/cleaned in a later phase.
Loading artifacts is available through `ai.persistence.load_behavior_artifact`
and `load_episode_behavior`.

**Storage implications:** raw timelines record one movement event per
simulation step plus interaction events. At 1,000 steps, an episode artifact is
typically tens to low hundreds of KB; collecting every genome in a 100-member
population can add megabytes per generation and gigabytes over long runs.
Collection is therefore disabled by default and summaries stay small; future
phases can add retention policies, aggregation, or selective artifact capture.
Phase 1 artifacts are unchanged by Phase 2; no new artifact fields are required
for replay or comparison.

### Behavioral dashboard and episode replay (Milestone 2.7 Phase 2)

#### Data and replay fidelity

The behavioral dashboard is intentionally an **event-driven recording
visualization**, not a full game-world reconstruction. Phase 1 JSON artifacts
contain recorded movement samples (`step`, `x`, `y`, `vx`, `vy`, direction,
grounded, running), jump start/release/landing events, obstacle and enemy
encounter outcomes, and episode termination events. They do not contain level
geometry snapshots, enemy trajectories, player form/lives, per-step actions, or
camera state. Replay therefore never invents world geometry, actions, enemy
positions, or unavailable player state. It displays the recorded trajectory,
recorded event markers, and exact sampled values; positions are shown only when
a movement event exists for the current step (step `0` uses recorded
`start_x`/`start_y` with velocity/direction unavailable). Missing sample steps
display `POSITION: UNAVAILABLE AT STEP N`. The schematic is clearly labelled as
schematic-only, deterministic, and requires no NEAT re-evaluation. The original
artifact is opened read-only and is never rewritten.

`ai.behavior.BehaviorArtifactReader` is the dedicated headless reader. It reads
`training.json` summaries lazily, validates schema/version and metadata records
through existing persistence APIs, loads only the selected artifact at a time,
and reuses `load_episode_behavior`. It additionally validates canonical event
ordering (nondecreasing step and movement/jump/obstacle/enemy/episode priority
within a step) and reports missing, corrupt, unsupported-schema, out-of-range,
or unavailable episodes clearly. Selection flows use metadata summaries to pick
experiment → generation → genome key without loading other raw timelines; a
single selected behavior and replay model are cached.

```python
from ai.behavior import BehaviorArtifactReader, EpisodeReplay
from ai.config_loader import load_neat_config
from ai.visualizer.training_viewer import TrainingViewer

reader = BehaviorArtifactReader("checkpoints/behavior-run")
loaded = reader.load(generation=0, genome_key=1)
replay = EpisodeReplay(loaded.behavior)
replay.step_forward()
replay.select_event(0)

viewer = TrainingViewer(load_neat_config("config/neat.ini"))
viewer.set_behavior_reader(reader)
viewer.set_view("movement")
viewer.open_replay()
# viewer.replay.play()/pause()/step_forward()/step_backward()/seek()/select_event()
# viewer.run_replay_loop(max_frames=None) runs the interactive Pygame loop;
# max_frames is primarily useful for deterministic tests.
```

#### Dashboard pages and navigation

The original pages remain `OVERVIEW`, `FITNESS`, `SPECIES`, `DIVERSITY`, and
`EXPERIMENTS`. Phase 2 adds six pages:

| Page | Key | Contents |
| --- | --- | --- |
| `MOVEMENT` | `6` | Horizontal displacement/distance, average/max horizontal velocity, moving/idle/backward steps, efficiency, position and velocity by step, direction timeline, moving/idle/backward distribution. |
| `JUMPS` | `7` | Jump/landed/unlanded counts, average landed duration, max duration, average landed displacement, frequency, releases, jump timeline, duration/displacement distributions, outcomes. Landing is not reclassified as obstacle success. |
| `OBSTACLES` | `8` | Encounters, passed, collisions, unresolved, pass/collision rates, min/average/max encounter distance, outcome timeline, outcome counts, encounter-distance distribution. Unavailable rates show `-`, never `0`. |
| `ENEMIES` | `9` | Encounters, confirmed collisions, stomps, damage collisions, no-collision encounters, other interactions, unresolved, minimum distance, confirmed avoidances (`UNAVAILABLE`, preserved `None`), outcome timeline and distance distribution. No-collision is explicitly not treated as intentional avoidance. |
| `BEHAVIOR` | `0` | All five pattern identifiers with detected/not-detected state, occurrence counts, first occurrence start/end steps, wrapped explanations, supporting metrics, and timeline/pattern limitations clearly marked. |
| `COMPARISON` | `C` | External/selected episodes side by side for fitness, progress, completion/final state, timesteps, distance, efficiency, idle/backward fractions, jumps/landed fraction, obstacle rates, enemy metrics/confirmed avoidances, detected patterns/counts, seed, max steps, and configuration fingerprint. Missing values show `-`, warnings identify incompatible conditions. |

Navigation preserves the original controls: `TAB`/`RIGHT` and `LEFT` cycle the
five original analytics pages as before, while `PAGEUP`/`PAGEDOWN` cycle all
eleven dashboard pages, and keys `1`-`9`, `0`, `C` jump directly to a page.
Episodes can be selected with `G` (cycle generation), `[`/`]` (cycle genome key),
`A` (add selected episode to comparison and open it), and `ENTER` (open replay).
API equivalents are `select_generation`, `select_episode`,
`cycle_generation`, `cycle_episode`, `add_selected_to_comparison`,
`select_behavior_experiment`, and `compare_behaviors`.

#### Replay controls, comparison, and performance

Replay key controls are `SPACE` play/pause, `LEFT`/`RIGHT` step backward/forward,
`UP`/`DOWN` or `TAB` previous/next event marker, `HOME` restart, `+`/`-` speed
adjustment, and `R` return to analytics. The panel shows current/total steps,
progress, paused/playing state, speed, recorded position or unavailable state,
event markers with selected event kind/step/position/metadata, and the recorded
trajectory schematic. Playing advances steps by elapsed presentation time;
speed changes presentation pacing only and never alters stored samples, model
training, or artifact data. The original `ESC`/window-close interruption and
game pace controls remain intact and keyboard dispatch is handled before window
speed/pause keys.

`compare_episode_behaviors` accepts `EpisodeComparisonEntry` objects, loaded
episodes, bare `EpisodeBehavior` values, or mappings. Fitness and progress are
not stored in Phase 1 behavior artifacts, so they are optional external fields
and are reported unavailable when absent rather than inferred. Comparisons warn
when configuration fingerprints, seeds, step limits, or recorded episode lengths
differ or cannot be confirmed. Required comparison metrics remain available
directly from behavior metrics, and `enemy_confirmed_avoidances` remains `None`.

Consistent with the optional visualizer boundary, artifact reading, replay
state transitions, comparison, CLI listing/comparison, and headless training
never import Pygame. Only `ai.visualizer` imports Pygame. Cached graph data is
downsampled to bounded pixel-width/sample counts (at most 288 points for
overview series, 144 for behavior/replay plots, and 64 timeline samples/markers)
so long episodes remain responsive without loading every artifact or recomputing
analysis each frame. Artifact reader metadata/reference caches hold summaries
and file paths, not raw timelines; unused artifact files and retention/pruning
remain future work. Storage overhead is unchanged from Phase 1 (one JSON event
timeline per selected episode; no duplicate replay artifact).

Known replay limitations: only recorded coordinates/events can be shown; no
level/obstacle/enemy geometry animation, player form/lives, camera motion, or
action reconstruction is claimed. Comparison is limited to available behavior
metrics plus optional external fitness/progress; it is single-process and does
not scan raw timelines for unselected episodes. The comparison dashboard shows
up to two episode columns side by side with a `SHOWING 2 OF N` note when more
episodes are present; the comparison API retains every episode.

#### Typography, layout, and resolution (Milestone 2.7 Phase 3)

Dashboard typography is centralized in `ai.visualizer.typography.DashboardTypography`:

| Element | Before | After |
| --- | --- | --- |
| Dashboard/replay title | scale `2` (14 px glyph height) | scale `3` (21 px) |
| Section headings, metric labels, metric values, annotations, graph legends, footer | mostly scale `1` (7 px) | scale `2` (14 px) |
| Metric labels vs values | same color/line | labels cream, values gold/cyan/green/red per meaning |
| Panel width | `320` (window `1280×540`) | `640` (default training window `1600×540`; game viewport remains `960×540`) |

All eleven views (`OVERVIEW`, `FITNESS`, `SPECIES`, `DIVERSITY`,
`EXPERIMENTS`, `MOVEMENT`, `JUMPS`, `OBSTACLES`, `ENEMIES`, `BEHAVIOR`,
`COMPARISON`) and the replay panel use the larger scales; no page retains the
original scale-1 body text. Layout now uses a shared row grid, dynamic panel
height from the configured game window, anchored navigation footer, wider
graphs, pixel-width text wrapping for long values/warnings/explanations, and
pixel-fit truncation with `..` only when a value cannot fit. Existing color
palette, dark panel, gold titles, graph styling, controls, and navigation
semantics are unchanged. `VisualWindow` still defaults to panel width `320`
for direct legacy callers and accepts explicit `panel_width`; `TrainingViewer`
requests `640`.

Verified at the default game viewport (`960×540` game + `640` panel =
`1600×540`) and at a larger `1280×720` game configuration (`1920×720` window).
Typography tests verify every rendered text scale is at least `2`, titles use
`3`, all text rectangles remain inside the panel, no text rectangles overlap,
missing-data and replay views remain readable, and all views render at the
larger height. `tools/capture_dashboard_screenshots.py` generates dummy-SDL
snapshots `visual_training_pt_br.png`, `behavior_overview_pt_br.png`,
`behavior_dashboard_pt_br.png`, and `behavior_replay_pt_br.png`; the earlier
English snapshots (`visual_training.png`, `behavior_overview.png`,
`behavior_dashboard.png`, `behavior_replay.png`) are retained for history.

#### Brazilian Portuguese localization (Milestone 2.8)

The optional Visual Training interface and Episode Replay default to
Brazilian Portuguese (`pt_BR`) through a display-only translation layer:

```text
src/ai/visualizer/translations/
├── __init__.py   # DEFAULT_LOCALE, locale normalization, get_translations()
└── pt_br.py      # Grouped UI catalog and localized pattern/warning formatters
```

- `TrainingViewer(..., locale="pt_BR")` accepts a locale (default `pt_BR`) and
  routes user-facing labels, titles, axes, legends, warnings, statuses, hints,
  replay messages, and pattern explanations through the catalog. Adding another
  language only requires a sibling catalog module and locale registration; the
  rendering architecture does not need duplicate viewers.
- All 11 views are localized: `VISÃO GERAL`, `DESEMPENHO`, `ESPÉCIES`,
  `DIVERSIDADE`, `EXPERIMENTOS`, `MOVIMENTO`, `SALTOS`, `OBSTÁCULOS`,
  `INIMIGOS`, `COMPORTAMENTO`, and `COMPARAÇÃO`. Navigation shows
  `TELA n/5` or `TELA n/11`; keyboard shortcuts are unchanged.
- Episode Replay is localized (`REPLAY DO EPISÓDIO`, `PASSO`,
  `PROGRESSO`, `PAUSADO`/`REPRODUZINDO`, `VELOCIDADE`, `LINHA DO TEMPO DOS
  EVENTOS`, `POSIÇÃO REGISTRADA (ESQUEMA)`, `ESPAÇO`, `ESQ/DIR`,
  `CIMA/BAIXO/TAB`, `HOME`, `R: VOLTAR À ANÁLISE`). Behavior is unchanged.
- Event descriptions/outcomes, experiment status values (`CRIADO`,
  `EM EXECUÇÃO`, `CONCLUÍDO`, `INTERROMPIDO`, `FALHOU`), player/final state
  display values, stagnation observations, comparison compatibility warnings,
  and stored pattern explanations are presented in Portuguese without altering
  underlying data. Phase 1 artifacts remain byte-for-byte unchanged and valid.
- Explicitly left in English: source identifiers, internal view names and
  pattern IDs (`IDLE`, `BACKTRACKING`, `REPETITIVE_JUMPING`,
  `UNNECESSARY_JUMPING`, `PROGRESSIVE_MOVEMENT`), event kinds, metadata schema
  keys and raw enum values, experiment IDs/names/paths/fingerprints, CLI flags
  and non-visual output, persistence schemas, developer errors/logs, and all
  documentation. Missing comparison/artifact values stay `-` and the
  unavailable avoidance/distance indicators stay `INDISPONÍVEL`.
- Pixel font glyphs added (7×5 uppercase and lowercase variants): `Á á Â â Ã ã
  À à É é Ê ê Í í Ó ó Ô ô Õ õ Ú ú Ç ç`, plus `;`, `{`, `}` for translated text.
- Layout preserves the 960×540 gameplay viewport, 640-pixel panel, central
  typography scales, palette, and graph styling. Longer Portuguese labels use
  full-width metric rows, wider/tuned card splits, wrapped chart/card titles and
  axis hints where needed, and pixel-width value fitting; Overview card widths
  were tuned so player-state and generation-statistics lines fit without
  clipping. Comparison keeps its two-column note (`EXIBINDO 2 DE N`) and
  translated focused fields while API data remains complete.
- Dedicated tests (`tests/test_dashboard_translations.py`) cover catalog
  completeness, all 11 labels, navigation hints, internal identifiers, accented
  glyph rendering, localized explanations/warnings/statuses/replay, unavailable
  values, and layout containment at default and larger resolutions. Existing
  dashboard assertions were updated to Portuguese; headless, training,
  persistence, behavior, and CLI tests remain unchanged and green.
- `tools/capture_dashboard_screenshots.py` now writes
  `visual_training_pt_br.png`, `behavior_overview_pt_br.png`,
  `behavior_dashboard_pt_br.png`, and `behavior_replay_pt_br.png`; existing
  English screenshot files are preserved.

Limitations: only `pt_BR` is implemented; undefined locales raise `ValueError`.
Pattern IDs, metadata keys, experiment identity values/paths, logs/errors, CLI
output, and documentation are intentionally not translated. The replay remains
an event-driven vertical schematic, and comparison displays two episode columns
at a time while retaining all episodes in its data model.

#### Grouped layout, cards, and chart axes (UI organization refinement)

The game viewport remains **960×540** and is never covered by dashboard elements.
The 640-pixel information panel starts to the right of the game renderer, with a
visible border/margin separating gameplay from analysis. Inside the panel, dark
card surfaces with subtle warm borders group related information; gold card
titles establish hierarchy and primary values remain color-coded.

- Header: title on the left and current view badge on the right (for example
  `VIEW 6/11: MOVEMENT`), so the active page is always identifiable.
- Footer: two compact larger-type navigation lines cover page switching
  (`TAB/ARROWS`, `PGUP/PGDN`, `1–9,0,C`), generation/episode selection, replay
  opening, and comparison addition. Replay keeps its own navigation/control
  lines and footer.
- **OVERVIEW** cards: `CURRENT AGENT` (genome, fitness, progress, steps,
  distance, player state), `TRAINING` (generation, total generations,
  population, evaluated), `EPISODE STATUS` (alive/dead, completed, duration),
  `GENERATION STATISTICS` (best/mean fitness, best progress, completion,
  species), and a full-width `FITNESS & PROGRESS HISTORY` chart. Total
  generations comes from the trainer/observer plan without altering reporter
  event signatures, falling back to stored experiment metadata or `-`.
- **FITNESS:** `FITNESS SUMMARY`, secondary `TRENDS & COMPLETION`, then a large
  fitness chart.
- **SPECIES:** summary metrics, `SPECIES COUNT HISTORY` chart, and a dedicated
  `LATEST SPECIES` card; unavailable analytics remain explicit placeholders.
- **DIVERSITY:** side-by-side `COMPLEXITY SUMMARY` and `STRUCTURAL DIVERSITY`
  cards, `COMPLEXITY HISTORY` chart, and `STAGNATION OBSERVATIONS` card.
- **EXPERIMENTS:** `EXPERIMENT IDENTITY`, `RUN RESULTS & CONFIGURATION`, and a
  wrapping `CHECKPOINT & STORAGE` card; no training/experiment semantics changed.
- **MOVEMENT:** grouped movement metrics (primary displacement/distance, speed,
  movement counts, efficiency) followed by titled position, velocity, and
  direction-timeline charts with `R/I/L` rows and count summary.
- **JUMPS:** `JUMP METRICS` (including outcomes summary), jump-event timeline,
  and side-by-side duration/displacement distributions with numeric axes.
- **OBSTACLES:** grouped outcome/rate/distance metrics, obstacle timeline,
  encounter-distance distribution, and explicit unavailable-rate note.
- **ENEMIES:** grouped interaction/distance/avoidance metrics, explicit
  no-collision warning, enemy timeline, and distance distribution.
- **BEHAVIOR:** dedicated `BEHAVIOR PATTERNS` card with summary and
  detected/not-detected patterns, occurrence steps/counts, explanations, and
  supporting metrics.
- **COMPARISON:** `EPISODE COMPARISON` table card for core metrics and a
  separate warnings card; existing comparison calculations/API are unchanged.

Charts retain existing data/scales and now include borders, highlighted x/y
axes, tick marks, numeric tick labels, a descriptive title with `(X:... Y:...)`
axis hints, readable legends (placed on a second line when needed), and larger
margins/plot areas. Axis label precision adapts to fit readable width rather
than clipping values. Card layouts use pixel-width fit/wrap helpers; every
rendered text rectangle is tested to stay inside the panel without overlapping.

### Checkpoints, metadata, and saved best genomes

New CLI training persists its session under `--checkpoint-dir` (default
`checkpoints`). Population checkpoints use the official
`neat-python==2.0.0` `Checkpointer` tuple format: `(generation, config,
population, species_set, random.getstate())`. The file suffix `N` always means
the **next generation to evaluate**, so `neat-checkpoint-10` contains the
restored population, genomes, species membership, innovation tracker, and
random state ready for generation `10`. Checkpoints are written atomically and
can be configured every N completed generations with `--checkpoint-every`.

```text
checkpoints/experiment-01/
├── neat-checkpoint-10            # Official population checkpoint (trusted pickle)
├── neat-checkpoint-20
├── training.json                 # Human-readable metadata and full history
├── best_genome.pkl               # Latest best genome snapshot (trusted pickle)
└── best-genome-g3-k42.pkl        # Immutable best snapshot for each improvement
```

`training.json` is rewritten atomically after each completed generation and
contains `format_version`, `project`, the canonical NEAT config fingerprint,
training `seed`, `env_seed`, `max_steps`, `checkpoint_every`,
`current_generation`, full `history` of `GenerationStats` (best/mean/min
fitness, species count, evaluated genomes, best progress, completed count),
`best_genome` (`key`, `fitness`, `generation`, snapshot file, episode),
`best_history` for every strict improvement, `latest_checkpoint`,
`checkpoint_created_at`, and `updated_at`.

The best genome is persisted independently of population checkpoints. It is
updated only when a generation finds a strictly higher fitness, keeps the
previous best when later generations are worse, and is written atomically both
as `best-genome-g{generation}-k{key}.pkl` and `best_genome.pkl`. The fitness
formula is unchanged. Saved best genomes can be loaded directly for playback
with the existing `BestAgentViewer`:

```python
from ai.config_loader import load_neat_config
from ai.persistence import load_best_genome
from ai.visualizer.best_agent_viewer import BestAgentViewer

genome = load_best_genome("checkpoints/experiment-01")
viewer = BestAgentViewer(load_neat_config("config/neat.ini"))
try:
    result = viewer.play(genome, seed=7, max_steps=1000)
finally:
    viewer.close()
```

Or use the CLI after training or resuming:

```bash
PYTHONPATH=src python -m ai.train \
  --config config/neat.ini --play-best checkpoints/experiment-01 --best-seed 7

PYTHONPATH=src python -m ai.train \
  --resume checkpoints/experiment-01/neat-checkpoint-10 --generations 5 \
  --show-best --best-seed 7
```

`--play-best` and `--show-best` play the saved/restored best genome through
`BestAgentViewer`; `--play-best` defaults its playback seed and `max_steps` to
the saved metadata unless overridden.

### Resuming training

```bash
PYTHONPATH=src python -m ai.train \
  --generations 50 --seed 42 --env-seed 7 --max-steps 1000

PYTHONPATH=src python -m ai.train \
  --generations 50 --checkpoint-dir checkpoints/experiment-01

PYTHONPATH=src python -m ai.train \
  --resume checkpoints/experiment-01/neat-checkpoint-10 --generations 50

PYTHONPATH=src python -m ai.train \
  --resume checkpoints/experiment-01/neat-checkpoint-10 --generations 20 --visual
```

Resume restores the population, genomes, species, generation, innovation
tracker, and saved random state, then continues at the checkpoint's saved
generation. For example, resuming `neat-checkpoint-10` with `--generations 50`
evaluates generations `10` through `59`. Restored history and best-genome
records are extended without duplicate generation entries, and an
uninterrupted run with the same config, seeds, steps, and checkpoint directory
produces the same history as an interrupted run followed by the equivalent
resume.

When resuming without explicitly overriding them, `--config`, `--seed`,
`--env-seed`, `--max-steps`, and `--checkpoint-every` come from the saved
checkpoint/metadata. Explicitly supplying a different `--config` (by canonical
file fingerprint), NEAT seed, environment seed, or `max_steps` fails with exit
code `2` and explains the mismatch (including a config diff); training never
silently starts fresh or silently changes training settings. Missing, invalid,
or corrupt metadata/checkpoints/best-genome artifacts also fail clearly with
exit code `2`. Old checkpoint files are not overwritten when resuming; when
resuming from an older checkpoint within a directory, metadata is trimmed to
that generation and newly executed generations advance from it.

On `SIGINT`/visual interruption, only completed generations are recorded and
saved. Incomplete generation evaluation is not claimed as saved, previously
valid checkpoint files remain untouched by atomic replacement, and the CLI
prints the checkpoint directory and latest available checkpoint path before
returning exit code `130`.

Limitations: checkpoints require the same pinned `neat-python==2.0.0`,
compatible 14-input/4-output NEAT config, and generation-boundary recovery;
training is single-process with no concurrent writer locking. Pickle files
(`neat-checkpoint-*`, `*.pkl`) are trusted local artifacts and must only be
loaded from sources you trust; metadata JSON is readable but does not make
pickle loading safe for untrusted files.

### Visual training and live agent viewer

The optional visualizer lives in `src/ai/visualizer/` and is intentionally
isolated from fitness, evaluation, and evolution logic. It reuses the existing
game `Renderer` on an external surface sized for the game view plus the
TrainingViewer's 640-pixel side panel (`VisualWindow` retains a 320-pixel
default for direct legacy callers). It controls Pygame initialization and shutdown, and keeps no
references to finished environments or agents. Headless runs never import
Pygame or the visualizer modules.

| Mode | Command behavior |
| --- | --- |
| Headless (default) | No window, no Pygame import, fastest evaluation. |
| Visual training | `--visual` opens the game window and draws the agent being evaluated. |
| Best-agent playback | `--show-best` replays the in-memory/restored best genome; `--play-best` loads a saved best genome from disk. |

#### Visual training commands

The standard headless command is unchanged:

```bash
PYTHONPATH=src python -m ai.train \
  --config config/neat.ini --generations 50 --seed 42 --env-seed 7 --max-steps 1000
```

Add the live viewer with `--visual`:

```bash
PYTHONPATH=src python -m ai.train \
  --config config/neat.ini --generations 50 --seed 42 --env-seed 7 --max-steps 1000 \
  --visual
```

Tune graphics updates and how often agents are drawn with `--fps` and
`--render-every`, then replay the in-memory best genome with `--show-best`:

```bash
PYTHONPATH=src python -m ai.train \
  --config config/neat.ini --generations 5 --seed 42 --env-seed 7 --max-steps 500 \
  --visual --fps 60 --render-every 4 --show-best --best-seed 7
```

- `--visual` enables live rendering while each genome is evaluated; it is off
  by default.
- `--fps` (positive int, default `60`) caps graphics update rate.
- `--render-every` (positive int, default `1`) renders one out of every N
  evaluated genomes, starting with the first agent. Other agents are still
  evaluated normally and update generation statistics.
- `--show-best` opens a fresh window after training and plays the training
  best genome (loaded from the checkpoint when resuming). `--play-best
  DIRECTORY` loads the saved best genome from disk without running training.
- `--best-seed` (int) chooses the new environment seed for best-agent playback;
  when omitted it uses `--env-seed` or the saved/effective environment seed.

#### Window controls

| Input | Effect |
| --- | --- |
| `ESC` or close window | Safely interrupts training/playback, closes resources, exit code `130`. |
| `SPACE` | Pauses/resumes visualization; simulation steps do not advance while paused. |
| `TAB` / `RIGHT` / `LEFT` or `1`-`5` | Pages analytics dashboard views without advancing simulation. |
| `+` / `=` | Increases visual speed (visual pacing only). |
| `-` | Decreases visual speed (visual pacing only). |

Speed and `--fps`/`--render-every` change only wall-clock pacing and how often
frames are drawn. The fixed-timestep simulation still executes the exact same
number of steps and actions, and the 14-observation/4-action contracts, fitness
formula, evolution logic, `Population.run()` behavior, and seed policy are
unchanged. Visual and headless runs with the same configuration and seeds
produce the same training results.

#### Live panels and history

During visual training the left side shows the actual Mario environment drawn
by the existing renderer (sprites, tiles, enemies, items, HUD, overlays, and
stage progress). The right side shows:

- **Episode panel:** current generation, genome id, fitness (`CALCULATING`
  while the episode is running, then the final value), stage progress, steps
  executed, Mario form/state, distance traveled, died, and completed.
- **Generation panel:** current generation, total genomes, evaluated genomes,
  best/mean fitness of the generation, best progress, completed count, and
  species count.
- **History graph:** simple Pygame plots updated at the end of every
  generation for best fitness, mean fitness, and best progress.
- **Paged analytics dashboard:** press `TAB`/`RIGHT` for the next view,
  `LEFT` for the previous view, or `1`-`5` to select directly. Views are:
  **Overview** (generation, population, evaluated, best/mean fitness, best
  progress, completion rate/count, species, episode details, history graph),
  **Fitness** (best/mean/min/stddev, latest improvement, completion rate,
  fitness graph), **Species** (count, size range/average, appearing/disappeared
  counts, count graph, latest species rows), **Diversity** (average/min-max
  node/connection counts, distinct structures/ratio, species entropy,
  complexity graph, stagnation observations), and **Experiments** (experiment
  ID/name/status, generations, best metrics, seeds, max steps, population size,
  truncated configuration fingerprint, latest checkpoint, directory). Views
  display only collected values or `-`/`NO ...` placeholders. On resume the
  viewer loads restored history/analytics and experiment identity.
  View switching only redraws the panel; it does not advance simulation steps
  or affect evaluation/fitness. With behavior collection enabled, pages
  `6`-`9`, `0`, and `C` show Movement, Jumps, Obstacles, Enemies, Behavior, and
  Comparison; `G`/`[`/`]` select generation/episode, `ENTER` opens replay, and
  replay uses `SPACE`, `LEFT`/`RIGHT`, `UP`/`DOWN`/`TAB`, `HOME`, `+`/`-`, and
  `R` to return. See the Behavioral Dashboard section for exact fidelity and
  controls. Other controls (`ESC`, `SPACE`, `+`, `-`) remain unchanged.

#### Best-agent visual playback

`--show-best` uses the best genome returned by the NEAT run (or restored from
a resumed checkpoint), creates a new network and a fresh environment with the
configurable playback seed, and shows the agent playing until death, stage
completion, or `max_steps`. `--play-best` loads the saved best genome and
avoids training altogether. The final frame/panel and console print the final
episode result (state, stage, progress, completed, died, timesteps, distance).
Playback supports the same `ESC`, `SPACE`, `+`, and `-` controls. It does not
implement stage auto-advance. Checkpoint persistence and resuming are
documented in the preceding sections.

### Reproducibility and limitations

- **Environment seed:** pass `seed=` to `Environment` or `AgentRunner`, or
  configure `env_seed`/`--env-seed` for evaluation and training. Every genome in
  a population is evaluated with the same environment seed. The current
  simulation is deterministic and does not use random numbers, so the seed is
  part of the reproducible interface rather than driving random events.
- **NEAT seed:** NEAT-Python's `Population` seeds Python's process-wide
  `random` module from its `seed` argument, falling back to `config.seed` from
  `config/neat.ini`. Initial genome creation and evolution reproduction draw
  from that global stream. The environment seed is separate and does **not**
  control NEAT initialization or evolution.
- Reproducibility requires the same pinned NEAT-Python version, configuration
  file, NEAT seed, environment seed, `max_steps`, and generation count. Tests
  verify identical initial populations for equal NEAT seeds, repeatable
  episodes for equal environment seeds, identical generation stats and best
  genome over repeated short training runs, and equality between an
  uninterrupted run and an interrupted-plus-resumed run. NEAT uses
  process-global randomness; checkpoint restoration preserves the saved random
  state and compatibility checks reject mismatched training settings. Separate
  seeded RNG streams are not implemented.
- Visual mode is a non-intrusive observer over the same evaluator/evolution
  path and uses the same seeds and environment; only wall-clock pacing and
  drawing differ. Tests compare visual and headless training outputs under
  identical settings, including resuming from checkpoints.
- Training remains sequential and in-process (one writer per checkpoint
  directory). Analytics collection is deterministic, uses no random APIs, and
  reads existing genomes/species without mutation; species/diversity metrics are
  inexpensive structural indicators, not pairwise genetic distance or
  definitive stagnation diagnoses. Optional behavior analysis is deterministic,
  step-based, read-only, and disabled by default; patterns are heuristic
  observable classifications rather than intent claims, and confirmed enemy
  avoidance is unavailable from current environment signals. **Not implemented
  yet:** web frontends,
  parallel/distributed evaluation, multi-stage automatic training, intermediate
  validation against unseen seeds, and SNES emulator integration.

## Headless Execution

No display, window, or audio device is needed for simulation. The environment
logic in `src/game/` does not import Pygame; rendering and audio live in
separate packages and are only instantiated by `src/main.py` or the
visualization tools.

```bash
PYTHONPATH=src python -c "
from game.environment import Environment
from game.physics import Action
env = Environment(seed=1)
for _ in range(60):
    env.step(Action(right=True, run=True))
print(env.get_status())
print(env.get_observation_vector())
"
```

The loop can enable only physics steps (`step`), skip `Renderer` and
`AudioManager`, and call `env.reset()` between episodes. No premature
optimizations are applied; behavior stays consistent with rendered play.

Fitness evaluation, evolutionary training, and the default training CLI remain
headless; the optional visual viewer is documented in the NEAT Integration
section and is never imported in headless mode. Persistence, checkpoint/
resume, and saved-best loading are available through the CLI and
`ai.persistence`, `ai.analytics`, `ai.experiments`, and `ai.behavior`.
Training analytics, managed experiments, experiment listing/comparison, and
episode behavior collection/artifacts remain headless; only the optional
visualizer imports Pygame. Not implemented yet: web dashboards, distributed
training, or emulator integration.

## Running Tests

Tests use dummy SDL drivers where rendering is exercised and never open a game
window or require an audio device:

```bash
pytest
```

Or using the virtual environment directly:

```bash
.venv/bin/python -m pytest
```

Coverage includes physics and collisions, player movement/forms/damage/lives,
invulnerability and respawn, tile map loading, campaign progression, enemy
patrols/stomp/damage, coins and scoring, power-ups, projectiles, interactive
blocks, effects, asset dimensions/audio validity, audio manager configuration
and fallback, pixel font, sprite animation helpers, renderer headless smoke,
session restart behavior, observation vector order/normalization/absence/
reproducibility, action threshold/conflict/jump-edge behavior, environment
episode API without Pygame, NEAT config loading/validation, network factory
14-input/4-output contract errors, population initialization/access/network creation,
NEAT seeds, agent observation-action-controller integration, agent runner
reset/death/completion/max-step behavior, headless NEAT execution without
Pygame, progress/survival/completion fitness behavior, backward-movement and
death-progress cases, per-genome fitness assignment and environment-seed
fairness, multi-generation evolution and reporter statistics, best-genome
metadata association, training reproducibility, graceful interruption, CLI
argument/config validation, headless training output, visualizer window/
controls/cleanup, episode and generation panel updates, history graph updates,
best-agent playback, visual/headless result equivalence, headless runs never
importing Pygame, population checkpoint creation/intervals/restoration,
species/membership/random-state recovery, atomic checkpoint and metadata
writes, corrupt/missing artifact handling, best-genome persistence and
playback loading, history preservation without duplicates, compatibility
rejection, additional-generation resume semantics, real `SIGINT`
interrupt/resume recovery, visual resume cleanup, generation/species/diversity
analytics, random-state and evolution invariance checks, analytics schema
backward compatibility and trimming, experiment creation/lifecycle/listing/
comparison/export, legacy adoption, paged dashboard rendering/switching,
behavior event ordering/collection/disabled mode, movement/jump/obstacle/enemy
metrics, pattern heuristics, empty/incomplete episodes, deterministic behavior
artifacts and metadata compatibility, resume trimming, corrupt artifact/schema
handling, and headless behavior collection without Pygame.

Regenerate assets or screenshots when desired:

```bash
python tools/generate_art.py
python tools/generate_audio.py
python tools/capture_screenshots.py
```

## Configuration

`config/game.json` contains:

- `window`: resolution, FPS, title.
- `physics`: fixed timestep, gravity, fall speed, acceleration/deceleration,
  walk/run speed, jump velocity.
- `player`: player dimensions.
- `rules`: starting lives, invulnerability time, death/respawn delay,
  completion life bonus, fireball cooldown and max fireballs.
- `audio`: music/SFX enabled defaults and volume.
- `observation`: lookahead distance used to detect and normalize nearest gaps,
  enemies, obstacles, and platforms.

`config/neat.ini` contains the pinned NEAT-Python 2.0.0 genome, population,
species, stagnation, and reproduction settings described above under NEAT
Integration configuration.

## Roadmap

1. **Stage 1 (complete):** core Python platformer simulation, physics,
   collisions, camera, game states, observation API, and tests.
2. **Stage 1.5 (complete):** original retro pixel art/audio, tileset and
   parallax rendering, HUD/menus, enemies, power-ups, blocks, scoring, lives,
   three stages, and campaign progression.
3. **Milestone 2.1 (complete):** normalized 14-entry observation system,
   four-action controller with jump edge handling, headless environment API,
   and automated tests.
4. **Milestone 2.2 (complete):** NEAT-Python configuration, network factory,
   initial population manager, observation-to-action NEAT agent, headless
   single-genome runner, reproducibility checks, and tests.
5. **Milestone 2.3 (complete):** deterministic progress-oriented fitness,
   fair per-genome evaluator, official `Population.run()` evolution loop with
   terminal-readable generation statistics and best-genome tracking, headless
   training CLI, graceful interruption, reproducibility checks, and tests.
6. **Milestone 2.4 (complete):** optional live visual training viewer reusing
   the existing renderer, episode/generation panels, fitness/progress history
   graph, window controls, visual/headless equivalence tests, and in-memory
   best-genome visual playback.
7. **Milestone 2.5 (complete):** official NEAT population checkpointing,
   configurable intervals/directories, atomic JSON metadata and generation
   history, independent best-genome snapshots and `--play-best` playback,
   deterministic `--resume` with compatibility validation and additional
   generations, interruption recovery, and tests/documentation.
8. **Milestone 2.6 (complete):** deterministic generation/episode/complexity
   analytics, NEAT species/diversity/stagnation indicators, additive versioned
   analytics persistence, managed independent experiment directories with
   unique IDs/statuses/listing/comparison/exports, paged optional visual
   analytics dashboard, and analytics/experiment/dashboard tests and docs.
9. **Milestone 2.7 Phase 1 (complete):** opt-in deterministic behavioral event
   models/collector, movement/jump/obstacle/enemy metrics, explainable pattern
   heuristics, additive summary metadata and atomic per-episode JSON timeline
   artifacts, experiment linkage, legacy compatibility, tests, and docs.
10. **Milestone 2.7 Phase 2 (complete):** read-only behavior artifact reader,
    deterministic event-driven episode replay, movement/jump/obstacle/enemy/
    behavior/comparison dashboard pages, selection/navigation controls,
    compatibility-preserving docs/tests, and bounded visualization caches.
11. **Milestone 2.8 (complete):** Brazilian Portuguese localization of all 11
    Visual Training views and Episode Replay, centralized locale catalog,
    accented pixel-font glyphs, layout adjustments for longer Portuguese labels,
    localized warnings/explanations/statuses/navigation, tests, and pt-BR
    screenshots; technical identifiers/schemas/CLI/docs remain English.
12. **Milestone 2.7 Phase 3 (future):** behavior artifact retention/pruning
    policies and richer aggregate analysis; full-world replay would require
    optional additive state snapshots.
13. **Stage 3:** evolve additional mechanics and level complexity for training.
14. **Stage 4:** move the environment closer to the original game.
15. **Stage 5:** integrate a SNES emulator for memory reading and control.

Web frontends, distributed/parallel training, multi-stage automatic training,
and SNES emulation remain intentionally out of scope for the current milestone.
