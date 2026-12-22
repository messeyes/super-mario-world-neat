# Configuration

`config/game.json` contains:

- `window`: resolution, FPS, title.
- `physics`: fixed timestep, gravity, fall speed, acceleration/deceleration,
  walk/run speed, jump velocity.
- `player`: player dimensions. The size of each form is currently fixed by
  `PLAYER_FORM_SIZES` in `src/game/mario.py`, so changing these values does not
  resize the player.
- `rules`: starting lives, invulnerability time, death/respawn delay,
  completion life bonus, fireball cooldown and max fireballs.
- `audio`: music/SFX enabled defaults and volume.
- `observation`: lookahead settings.

The defaults live in the dataclasses of `src/game/config.py`. An unknown key in the
JSON raises an error. Stage files are described in
[stages](../gameplay/stages.md#adding-a-stage).
