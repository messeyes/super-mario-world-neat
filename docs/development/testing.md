# Tests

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
