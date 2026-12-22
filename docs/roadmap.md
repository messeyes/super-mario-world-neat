# Roadmap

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

## Current status: Stage 1.5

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
- Automated tests that run without opening a window or audio device.
