# Super Mario World NEAT

A simplified 2D platformer environment inspired by Super Mario World, written
in Python with Pygame and designed as the foundation for a future
neuroevolution experiment using the NEAT algorithm.

The project does **not** implement NEAT yet. This repository currently contains
Stage 1: a playable, testable simulation environment with physics, collisions,
a level, game states, and an observation interface ready for future agent
training.

## Project Goal

The long-term goal is to train an artificial intelligence with NEAT
(NeuroEvolution of Augmenting Topologies) to complete levels autonomously and
eventually interact with the original game through SNES emulator memory
reading.

The development roadmap is divided into five stages:

1. Build a custom Python environment that simulates Super Mario World.
2. Integrate NEAT and train the AI.
3. Evolve mechanics and level complexity.
4. Move the environment closer to the original game.
5. Integrate with a SNES emulator, including memory reading and control.

## Current Status

Stage 1 is complete:

- Manual playable 2D environment with geometric placeholder visuals.
- Horizontal level with ground, two holes, elevated platforms, obstacles, and a
  finish line.
- Physics with gravity, acceleration, deceleration, maximum speeds, jumping,
  and platform collisions.
- Horizontal camera that follows the player within the level limits.
- Game states: `PLAYING`, `DEAD`, and `COMPLETED`.
- Restart with `R`, including after death or level completion.
- Headless game logic independent of Pygame and the renderer.
- Observation interface exposing player state, progress, and nearby obstacles.
- Automated tests with Pytest.

NEAT, neural networks, populations, genomes, and fitness evaluation are not
implemented in this stage.

## Technologies

- Python 3
- Pygame for rendering and the interactive game loop
- Pytest for automated tests

No other runtime dependencies are required. NumPy is not used in Stage 1.

## Architecture

```text
super-mario-world-neat/
├── src/
│   ├── game/
│   │   ├── __init__.py
│   │   ├── camera.py         # Horizontal camera and viewport clamping
│   │   ├── config.py         # Configuration loading and defaults
│   │   ├── environment.py    # Game loop state, actions, and observations
│   │   ├── level.py          # Level layout and world limits
│   │   ├── mario.py          # Player entity and its state
│   │   ├── physics.py        # Physics and collision resolution
│   │   └── platform.py       # Solid platforms and obstacles
│   ├── visualization/
│   │   ├── __init__.py
│   │   └── renderer.py       # Pygame rendering and HUD
│   └── main.py               # Application entry point and fixed timestep loop
├── tests/
│   ├── conftest.py
│   ├── test_collisions.py
│   ├── test_level.py
│   ├── test_physics.py
│   └── test_player.py
├── config/
│   └── game.json             # Window, physics, player, and observation settings
├── requirements.txt
├── README.md
└── .gitignore
```

The game logic in `src/game/` has no Pygame dependency. The renderer and window
are only used by `src/visualization/renderer.py` and `src/main.py`, which keeps
the simulation usable for headless execution and future parallel training.

## Installation

Python 3.10 or newer is recommended.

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

The window opens at 960x540 with a 16:9 aspect ratio. The physics simulation
uses a fixed timestep independent of rendering performance.

## Controls

| Key | Action |
| --- | --- |
| Right arrow | Move right |
| Left arrow | Move left |
| Space | Jump |
| Shift | Run |
| R | Restart level |
| Esc | Quit |

Holding Space does not trigger repeated jumps. After landing, release and press
Space again to jump.

## Level and Game Rules

The level is a horizontal course with a starting ground platform, two holes,
elevated platforms, solid obstacles, and a checkered finish line. Falling into
a hole or below the level causes death. Touching the finish line completes the
level. The camera follows the player horizontally and never leaves the level
boundaries.

## Running Tests

The tests do not open a game window:

```bash
pytest
```

Alternatively, using the virtual environment directly:

```bash
.venv/bin/python -m pytest
```

The suite covers gravity, acceleration, deceleration, speed limits, jumping,
prevention of double jumps, landing, platform collisions, lateral collisions,
hole death, level initialization, restart, finish-line completion, camera
limits, and observations.

## Configuration

Game settings live in `config/game.json`:

- `window`: resolution, FPS, and title.
- `physics`: fixed timestep, gravity, maximum fall speed, acceleration,
  deceleration, walk/run speeds, and jump velocity.
- `player`: player dimensions.
- `observation`: lookahead distance used for nearby obstacle information.

## Environment Interface

`Environment` is prepared for future NEAT integration without depending on
rendering:

- `env.reset()` restarts the level and returns an observation.
- `env.step(action)` advances the physics simulation using an `Action`
  (`left`, `right`, `jump`, `run`).
- `env.get_observation()` returns player position, velocities, ground contact,
  life state, level progress, completion flag, distance to the finish, and
  nearby solid objects with distances and dimensions.
- `env.state` exposes `PLAYING`, `DEAD`, or `COMPLETED`.
- `env.completed` and `env.progress` expose level completion and progress.

## Known Limitations

- Visuals are simple colored geometric shapes; no copyrighted sprites or
  assets are used.
- Only one manually defined level is available.
- There are no enemies, power-ups, coins, scoring, audio, or menus.
- The NEAT algorithm and training loop are not implemented yet.
- No SNES emulator integration or original game memory reading exists yet.
- Keyboard input is the only interactive control method.

## Roadmap

1. **Stage 1 (current):** custom Python simulation environment, physics,
   collisions, manual controls, camera, game states, and tests.
2. **Stage 2:** integrate NEAT-Python, define observations/actions for agents,
   and add a training loop with fitness evaluation.
3. **Stage 3:** expand mechanics and level variety.
4. **Stage 4:** bring the environment closer to the original game.
5. **Stage 5:** integrate a SNES emulator for memory reading and control of the
   original game.
