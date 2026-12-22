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

## Current Status — Stage 1.5

Stage 1 (core simulation) and Stage 1.5 (retro polish and gameplay expansion)
are complete:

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
- 74 automated tests that run without opening a window or audio device.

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

## Running the Game

```bash
make run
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
│   │   ├── blocks.py          # Question, used, and breakable brick blocks
│   │   ├── camera.py          # Horizontal camera with viewport clamping
│   │   ├── config.py          # Configuration dataclasses and loaders
│   │   ├── enemy.py           # Walker/flyer update and spawning
│   │   ├── environment.py     # State machine, rules, observations, events
│   │   ├── items.py           # Coins, power-ups, projectiles
│   │   ├── level.py           # Tile-map loader and collision geometry
│   │   ├── mario.py           # Player entity and forms
│   │   ├── physics.py         # Fixed-timestep physics and AABB resolution
│   │   └── platform.py        # Solid platforms and obstacles
│   ├── visualization/
│   │   ├── pixel_font.py      # Original 5x7 bitmap font
│   │   ├── renderer.py        # Parallax world, sprites, HUD, and screens
│   │   └── sprites.py         # Sprite sheet loading and animation helpers
│   └── main.py                # Menu/session flow and fixed-timestep loop
├── tests/                     # 74 headless automated tests
├── tools/
│   ├── capture_screenshots.py # Renders real screenshots with dummy SDL video
│   ├── generate_art.py        # Original pixel art generator
│   └── generate_audio.py      # Original chiptune audio generator
├── .github/workflows/ci.yml   # Runs `make check` on pull requests
├── .python-version            # Python version used by uv
├── Makefile                   # Project commands (`make help`)
├── pyproject.toml             # Project metadata and dependencies
├── uv.lock                    # Exact dependency versions
└── README.md
```

Game logic in `src/game/` does not import Pygame. Rendering and audio are
separate layers, so the environment can run without a window, display, or audio
device for fast simulation and future training.

## Environment Interface (NEAT-ready)

The simulation exposes a render-independent API intended for future agents:

- `env.reset()` resets the campaign and returns an observation.
- `env.step(action)` advances one fixed timestep with `Action(left, right,
  jump, run, fire)`.
- `env.restart_level()` restarts the current stage safely.
- `env.advance_level()` moves from a completed stage to the next stage.
- `env.drain_events()` returns gameplay events for audio/UI feedback.
- `env.get_observation()` provides player position, horizontal/vertical
  velocity, facing, ground contact, form, invulnerability, life state,
  camera, level progress, stage index/name/theme, total stages, score, coins,
  lives, nearby obstacles/enemies/coins/power-ups/blocks/projectiles, and
  completion flags.
- States: `PLAYING`, `DEAD`, `COMPLETED`, `GAME_OVER`, `GAME_COMPLETE`.
- `env.time` tracks deterministic simulation time.
- `Renderer` is optional; the environment logic works entirely headless.

Not implemented yet: neural networks, genomes, populations, fitness
evaluation, NEAT training, or emulator integration.

## Project Commands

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

## Running Tests

Tests use dummy SDL drivers where rendering is exercised and never open a game
window or require an audio device:

```bash
make test
```

Coverage includes physics and collisions, player movement/forms/damage/lives,
invulnerability and respawn, tile map loading, campaign progression, enemy
patrols/stomp/damage, coins and scoring, power-ups, projectiles, interactive
blocks, effects, asset dimensions/audio validity, audio manager configuration
and fallback, pixel font, sprite animation helpers, renderer headless smoke,
and session restart behavior.

Regenerate assets or screenshots when desired:

```bash
make assets
make screenshots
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
- `observation`: lookahead settings.

## Roadmap

1. **Stage 1 (complete):** core Python platformer simulation, physics,
   collisions, camera, game states, observation API, and tests.
2. **Stage 1.5 (complete):** original retro pixel art/audio, tileset and
   parallax rendering, HUD/menus, enemies, power-ups, blocks, scoring, lives,
   three stages, and campaign progression.
3. **Stage 2 (next):** integrate NEAT-Python, define agent observation/action
   mapping and fitness, and build a training loop.
4. **Stage 3:** evolve additional mechanics and level complexity for training.
5. **Stage 4:** move the environment closer to the original game.
6. **Stage 5:** integrate a SNES emulator for memory reading and control.

NEAT and all training-related components remain intentionally out of scope for
the current stage.
