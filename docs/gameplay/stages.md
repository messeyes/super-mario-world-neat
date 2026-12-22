# Stages and progression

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

## Adding a stage

Create `config/levels/levelN.json`. Files are loaded in numeric order, so the
highest number is the final stage.

| Key | Meaning |
| --- | --- |
| `name` | Name shown in the HUD |
| `theme` | `day`, `sunset`, or `night_moon`: background and music |
| `width`, `height` | Stage size in pixels |
| `ground_top` | Y coordinate of the ground surface, in pixels |
| `completion_bonus` | Points for finishing the stage |
| `map` | Rows of characters; each character is one 20x20 tile |

| Character | Tile |
| --- | --- |
| `#` `D` | Ground surface and dirt |
| `=` | Platform |
| `S` | Stone obstacle |
| `1` `2` `3` `4` | Pipe pieces |
| `B` | Breakable brick |
| `?` | Question block (coin) |
| `!` | Power block (mushroom or fire flower) |
| `U` | Used block |
| `c` | Coin |
| `m` `F` | Mushroom, fire flower |
| `w` `f` | Walker, flyer. Walkers always start on `ground_top`, whatever their row |
| `@` | Player spawn column |
| `X` | Finish column |
| `,` `"` `^` | Decoration, no collision |

Leave at least three free tiles between a floor and the ceiling above it wherever
the player can be big: the big and fire forms are 56 px tall.
