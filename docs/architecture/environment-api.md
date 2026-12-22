# Environment API

The simulation exposes a render-independent API intended for future agents:

- `env.reset()` resets the campaign and returns an observation.
- `env.step(action)` advances one fixed timestep with `Action(left, right,
  jump, run, fire)`.
- `env.restart_level()` restarts the current stage safely.
- `env.advance_level()` moves from a completed stage to the next stage.
- `env.drain_events()` returns gameplay events for audio/UI feedback.
- `env.get_observation()` provides player position, horizontal/vertical
  velocity, facing, ground contact, form, invulnerability, life state,
  level progress, stage index/name/theme, total stages, score, coins,
  lives, nearby obstacles/enemies/coins/power-ups/blocks/projectiles, and
  completion flags.
- States: `PLAYING`, `DEAD`, `COMPLETED`, `GAME_OVER`, `GAME_COMPLETE`.
- `env.time` tracks deterministic simulation time.
- `Renderer` is optional; the environment logic works entirely headless.

Not implemented yet: neural networks, genomes, populations, fitness
evaluation, NEAT training, or emulator integration.

## Example

Run it from the repository root with `PYTHONPATH=src uv run example.py`:

```python
from game.environment import Environment, GameState
from game.physics import Action

env = Environment()
obs = env.reset()
for _ in range(600):  # 10 simulated seconds at 60 steps per second
    obs = env.step(Action(right=True, run=True))
    env.drain_events()  # the list grows until it is drained
    if env.state is not GameState.PLAYING:
        break
print(obs["state"], round(obs["progress"], 2))
```
