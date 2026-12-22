# Game mechanics

The values below come from `config/game.json`
(see [configuration](../architecture/configuration.md)) and from constants in
`src/game/`.

## Player and lives

- The player starts with 3 lives (`rules.starting_lives`).
- Small form dies in one hit; big and fire forms shrink to small form and
  receive temporary invulnerability instead of dying.
- After taking damage the player blinks for 1.5 seconds and cannot be hurt
  repeatedly by the same or overlapping contacts.
- Dying reduces lives by one. If lives remain, the player respawns at the
  current stage spawn point after a short delay as small form with temporary
  invulnerability. At zero lives the game enters `GAME_OVER`.

## Power-ups

- **Mushroom**: turns small player into big form, allowing one damage hit.
  Walking into a mushroom marker or hitting a power block while small spawns
  one.
- **Fire Flower**: grants fire form. Press F/X to shoot a bouncing fireball
  (up to two active projectiles, with a short cooldown). Fireballs defeat
  walkers and flyers.
- Hitting a power block while already big/fire releases a Fire Flower.
- Collecting a power-up awards 500 points.

## Enemies

- **Walker**: patrols horizontally on the ground, is affected by gravity, turns
  around at solid obstacles and ledges, can be stomped from above, and hurts
  the player on side contact.
- **Flyer**: patrols horizontally around its spawn area with a vertical sine
  wave, can be stomped or hit by a fireball, and hurts the player on contact.
- Stomping an enemy bounces the player upward. Defeating an enemy awards 200
  points.

## Coins, blocks and scoring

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
