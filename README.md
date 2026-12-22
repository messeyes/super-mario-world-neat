# Super Mario World NEAT

A small retro 16-bit style 2D platformer environment written in Python with
Pygame, inspired by classic Super Mario World games and built as the foundation
for a future NEAT (NeuroEvolution of Augmenting Topologies) experiment.

**NEAT is not implemented in this repository yet.** There are no genomes,
populations, neural networks, fitness functions, or training loops. This stage
is focused on delivering a polished, testable, deterministic game environment
with a clean interface for future agents.

![Stage 1 - Sunny Meadows](docs/screenshots/stage1.png)

<details>
<summary>More screenshots</summary>

![Main menu](docs/screenshots/menu.png)

![Instructions](docs/screenshots/instructions.png)

![Stage 2 - Sunset Ridge](docs/screenshots/stage2.png)

![Stage 3 - Moonlit Citadel](docs/screenshots/stage3.png)

![Pause screen](docs/screenshots/pause.png)

![Game Over screen](docs/screenshots/game_over.png)

![Game Complete screen](docs/screenshots/game_complete.png)

</details>

All visuals and audio are original assets generated procedurally by scripts in
`tools/`; no copyrighted sprites, music, or textures are used.

## Quick Start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
make install
make run
```

Without Make, use `uv sync` and `uv run src/main.py`.

Move with the arrow keys or A/D, jump with Space, run with Shift, and pause with Esc.
See [all controls](docs/gameplay/controls.md).

## Documentation

| Subject | Where |
| --- | --- |
| Controls, mechanics, and stages | [docs/gameplay/](docs/gameplay/) |
| Code structure and layers | [docs/architecture/overview.md](docs/architecture/overview.md) |
| Environment API for agents | [docs/architecture/environment-api.md](docs/architecture/environment-api.md) |
| Configuration | [docs/architecture/configuration.md](docs/architecture/configuration.md) |
| Setup, commands, and tests | [docs/development/](docs/development/) |
| Decisions | [docs/decisions/](docs/decisions/) |
| Status and next stages | [docs/roadmap.md](docs/roadmap.md) |

## Contributing

Run `make check` before opening a pull request. It is the same command CI runs.
