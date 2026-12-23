# Super Mario World NEAT

A small retro 16-bit style 2D platformer environment written in Python with
Pygame, inspired by classic Super Mario World games and built as the foundation
for a future NEAT (NeuroEvolution of Augmenting Topologies) experiment.

**NEAT is not implemented in this repository yet.** There are no genomes,
populations, neural networks, fitness functions, or training loops. This stage
is focused on delivering a polished, testable, deterministic game environment
with a clean interface for future agents.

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

## Current Status — Milestone 2.1

Stage 1 (core simulation), Stage 1.5 (retro polish and gameplay expansion),
and Milestone 2.1 (observation and action interfaces) are complete:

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
- 104 automated tests that run without opening a window or audio device.

## Technologies

- Python 3.10+ (developed and tested with Python 3.14)
- Pygame for rendering, input, and optional audio playback
- Pytest for automated tests
- Pure standard library asset generators (`zlib`, `struct`, `wave`, `math`)

Python runtime dependencies are intentionally minimal: only Pygame and Pytest
(see `requirements.txt`). If Pygame's `mixer` module is unavailable (for example
in some Python 3.14 builds), `AudioManager` automatically falls back to
`ffplay`/`paplay` when present on the system, and remains silent and safe when
no audio backend is available.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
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
│   └── levels/                # level1.json / level2.json / level3.json tile maps
├── docs/screenshots/          # Real captures rendered by the game
├── src/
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
├── tests/                     # 104 headless automated tests
├── tools/
│   ├── capture_screenshots.py # Renders real screenshots with dummy SDL video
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

Not implemented yet: neural networks, genomes, populations, fitness
evaluation, NEAT training, or emulator integration.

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
reproducibility, action threshold/conflict/jump-edge behavior, and the
environment episode API without Pygame.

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

## Roadmap

1. **Stage 1 (complete):** core Python platformer simulation, physics,
   collisions, camera, game states, observation API, and tests.
2. **Stage 1.5 (complete):** original retro pixel art/audio, tileset and
   parallax rendering, HUD/menus, enemies, power-ups, blocks, scoring, lives,
   three stages, and campaign progression.
3. **Milestone 2.1 (complete):** normalized 14-entry observation system,
   four-action controller with jump edge handling, headless environment API,
   and automated tests.
4. **Stage 2 (next):** integrate NEAT-Python, define agent observation/action
   mapping and fitness, and build a training loop.
5. **Stage 3:** evolve additional mechanics and level complexity for training.
6. **Stage 4:** move the environment closer to the original game.
7. **Stage 5:** integrate a SNES emulator for memory reading and control.

NEAT and all training-related components remain intentionally out of scope for
the current stage.
