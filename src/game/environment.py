from __future__ import annotations

from enum import Enum

from game.blocks import Block
from game.camera import Camera
from game.config import GameConfig
from game.enemy import Enemy, spawn_enemy, update_enemy
from game.items import Coin, PowerUp, Projectile, update_projectile
from game.level import Level, load_campaign
from game.mario import Player
from game.observation import observe
from game.physics import (
    Action,
    apply_gravity,
    apply_horizontal_movement,
    clamp,
    jump,
    move_x,
    move_y,
)

COIN_SCORE = 100
ENEMY_SCORE = 200
POWERUP_SCORE = 500
BRICK_SCORE = 50


def _overlaps_bounds(a: object, b: object) -> bool:
    return (
        getattr(a, "left") < getattr(b, "right")
        and getattr(a, "right") > getattr(b, "left")
        and getattr(a, "top") < getattr(b, "bottom")
        and getattr(a, "bottom") > getattr(b, "top")
    )


class GameState(Enum):
    PLAYING = "playing"
    DEAD = "dead"
    COMPLETED = "completed"
    GAME_OVER = "game_over"
    GAME_COMPLETE = "game_complete"


class Environment:
    def __init__(
        self,
        config: GameConfig | None = None,
        level: Level | None = None,
        seed: int | None = None,
    ):
        self.config = config or GameConfig()
        self.seed = self._validate_seed(seed)
        self._custom_level = level is not None
        self.levels = [level] if level is not None else load_campaign()
        self.player = Player(
            x=self.levels[0].spawn_x,
            y=0.0,
            width=self.config.player.width,
            height=self.config.player.height,
        )
        self.level_index = 1
        self.level = self.levels[0]
        self.camera = Camera(self.config.window.width, self.level.width)
        self.state = GameState.PLAYING
        self.lives = self.config.rules.starting_lives
        self.score = 0
        self.coins = 0
        self.events: list[str] = []
        self.popups: list[dict] = []
        self._jump_held = False
        self._death_timer = 0.0
        self.enemies: list = []
        self.coins_collectible: list = []
        self.powerups: list = []
        self.projectiles: list = []
        self.blocks: list = []
        self.effects: list = []
        self.time = 0.0
        self.reset()

    @staticmethod
    def _validate_seed(seed: int | None) -> int | None:
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, int)
        ):
            raise TypeError("seed must be an int or None")
        return seed

    def reset(self, seed: int | None = None) -> dict:
        if seed is not None:
            self.seed = self._validate_seed(seed)
        self.lives = self.config.rules.starting_lives
        self.score = 0
        self.coins = 0
        self.events = []
        self.popups = []
        self.time = 0.0
        self._start_level(1, keep_form=False)
        return self.get_observation()

    def restart_level(self) -> dict:
        if self.state is GameState.GAME_OVER:
            return self.reset()
        self._start_level(self.level_index, keep_form=True)
        return self.get_observation()

    def _start_level(self, index: int, keep_form: bool = False) -> None:
        index = max(1, min(index, len(self.levels)))
        form = self.player.form if keep_form else "small"
        self.level_index = index
        self.level = self.levels[index - 1]
        self.camera = Camera(self.config.window.width, self.level.width)
        self.player.reset(
            x=self.level.spawn_x,
            y=self.level.ground_top - self.config.player.height,
        )
        if form != "small":
            self.player.set_form(form)
            self.player.y = self.level.ground_top - self.player.height
        self.player.on_ground = True
        self.state = GameState.PLAYING
        self._jump_held = False
        self._death_timer = 0.0
        self._spawn_entities()
        self.camera.update(self.player.center_x)

    def _spawn_entities(self) -> None:
        self.enemies = [
            spawn_enemy(spawn, self.level.ground_top)
            for spawn in self.level.enemy_spawns
        ]
        self.coins_collectible = [Coin(x, y) for x, y in self.level.coin_spawns]
        self.powerups = [
            PowerUp(kind=str(spec["kind"]), x=float(spec["x"]), y=float(spec["y"]))
            for spec in self.level.powerup_spawns
        ]
        self.projectiles = []
        self.blocks = [
            Block(
                kind=str(spec["kind"]),
                x=float(spec["x"]),
                y=float(spec["y"]),
            )
            for spec in self.level.block_specs
        ]
        self.effects = []

    def advance_level(self) -> dict:
        if self.state is not GameState.COMPLETED:
            return self.get_observation()
        if self._custom_level or self.level_index >= len(self.levels):
            return self.get_observation()
        self._start_level(self.level_index + 1, keep_form=True)
        return self.get_observation()

    def emit(self, event: str) -> None:
        self.events.append(event)

    def drain_events(self) -> list[str]:
        events = self.events
        self.events = []
        return events

    def set_player_form(self, form: str) -> None:
        self.player.set_form(form)

    def add_effect(self, kind: str, x: float, y: float) -> None:
        self.effects.append({"kind": kind, "x": x, "y": y, "age": 0.0})

    def collect_coin(self, x: float | None = None, y: float | None = None) -> None:
        self.coins += 1
        self.score += COIN_SCORE
        if x is not None and y is not None:
            self.add_effect("sparkle", x, y)
        self.emit("coin")

    def collect_powerup(
        self, kind: str, x: float | None = None, y: float | None = None
    ) -> None:
        if kind == "mushroom":
            if self.player.form == "small":
                self.player.set_form("big")
        elif kind == "flower":
            self.player.set_form("fire")
        self.score += POWERUP_SCORE
        if x is not None and y is not None:
            self.add_effect("sparkle", x, y)
        self.emit("powerup")

    def add_popup(self, text: str, x: float, y: float) -> None:
        self.popups.append({"text": text, "x": x, "y": y, "age": 0.0})

    def damage(self) -> bool:
        if self.state is not GameState.PLAYING or self.player.invulnerable > 0.0:
            return False
        if self.player.form in ("big", "fire"):
            self.player.set_form("small")
            self.player.invulnerable = self.config.rules.invulnerability_time
            self.player.hurt_timer = 0.35
            self.emit("hurt")
            return True
        self._kill_player()
        return True

    def _kill_player(self) -> None:
        self.player.alive = False
        self.lives = max(0, self.lives - 1)
        self._death_timer = 0.0
        self.emit("death")
        if self.lives <= 0:
            self.state = GameState.GAME_OVER
        else:
            self.state = GameState.DEAD

    def _respawn(self) -> None:
        self._start_level(self.level_index, keep_form=False)
        self.player.invulnerable = self.config.rules.invulnerability_time

    def step(self, action: Action | None = None, dt: float | None = None) -> dict:
        action = action or Action()
        dt = self.config.physics.fixed_timestep if dt is None else dt
        self.time += dt

        if self.state is not GameState.PLAYING:
            if self.state is GameState.DEAD:
                self._death_timer += dt
                if self._death_timer >= self.config.rules.death_delay:
                    self._respawn()
            self._jump_held = action.jump
            return self.get_observation()

        jump_pressed = action.jump and not self._jump_held
        self._jump_held = action.jump
        if jump_pressed and jump(self.player, self.config.physics):
            self.emit("jump")

        self._handle_attack(action)
        apply_horizontal_movement(self.player, action, dt, self.config.physics)
        if self.player.vx > 1.0:
            self.player.facing = 1
        elif self.player.vx < -1.0:
            self.player.facing = -1
        apply_gravity(self.player, dt, self.config.physics)
        solids = self._solids()
        move_x(self.player, solids, self.player.vx * dt)
        dy = self.player.vy * dt
        hits = move_y(self.player, solids, dy)
        self._handle_block_hits(hits, moving_up=dy < 0.0)

        self._update_enemies(dt)
        self._update_projectiles(dt)
        self._handle_enemy_collisions()
        self._handle_items()
        self._update_timers(dt)
        self._clamp_to_level()
        self._update_state()
        self.camera.update(self.player.center_x)
        return self.get_observation()

    def _handle_block_hits(self, hits: list, moving_up: bool) -> None:
        if not moving_up or self.state is not GameState.PLAYING:
            return
        block_hits = [hit for hit in hits if isinstance(hit, Block)]
        if not block_hits:
            return
        hit = min(
            block_hits,
            key=lambda block: abs(
                block.x + block.width / 2.0 - self.player.center_x
            ),
        )
        hit.bump_timer = 0.22
        if hit.kind == "question_coin" and not hit.used:
            hit.used = True
            self.emit("bump")
            self.collect_coin(hit.x + hit.width / 2.0, hit.y)
            self.add_popup(f"+{COIN_SCORE}", hit.x + hit.width / 2.0, hit.y)
        elif hit.kind == "question_power" and not hit.used:
            hit.used = True
            kind = "mushroom" if self.player.form == "small" else "flower"
            self.powerups.append(
                PowerUp(
                    kind=kind,
                    x=hit.x + (hit.width - 24) / 2.0,
                    y=hit.y - 24.0,
                )
            )
            self.emit("bump")
        elif hit.kind == "brick":
            if self.player.form != "small":
                hit.broken = True
                hit.used = True
                self.score += BRICK_SCORE
                self.emit("break")
                self.add_popup(f"+{BRICK_SCORE}", hit.x + hit.width / 2.0, hit.y)
            else:
                self.emit("bump")

    def _update_enemies(self, dt: float) -> None:
        solids = self._solids()
        for enemy in self.enemies:
            update_enemy(enemy, solids, dt, self.config.physics)
            if enemy.alive and enemy.y > self.level.death_y:
                enemy.alive = False

    def _handle_enemy_collisions(self) -> None:
        if self.state is not GameState.PLAYING:
            return
        for enemy in self.enemies:
            if not enemy.alive or enemy not in self.enemies:
                continue
            if not _overlaps_bounds(self.player, enemy):
                continue
            if self.player.vy > 0.0 and self.player.bottom - enemy.top <= 18.0:
                enemy.alive = False
                self.player.vy = -self.config.physics.jump_speed * 0.65
                self.player.on_ground = False
                self.score += ENEMY_SCORE
                self.emit("stomp")
                self.add_effect("poof", enemy.center_x, enemy.top + enemy.height / 2.0)
                self.add_popup(f"+{ENEMY_SCORE}", enemy.center_x, enemy.top)
                continue
            self.damage()
            if self.state is not GameState.PLAYING:
                break

    def _handle_attack(self, action: Action) -> None:
        if not action.fire or self.player.form != "fire" or self.player.attack_cooldown > 0.0:
            return
        active = [shot for shot in self.projectiles if shot.alive]
        if len(active) >= self.config.rules.max_fireballs:
            return
        direction = self.player.facing
        x = (
            self.player.right
            if direction > 0
            else self.player.left - 12
        )
        self.projectiles.append(
            Projectile(
                x=x,
                y=self.player.top + self.player.height * 0.4,
                vx=direction * 380.0,
                direction=direction,
            )
        )
        self.player.attack_cooldown = self.config.rules.fireball_cooldown
        self.emit("fireball")

    def _update_projectiles(self, dt: float) -> None:
        solids = self._solids()
        for shot in self.projectiles:
            hit = update_projectile(shot, solids, self.enemies, dt)
            if isinstance(hit, Enemy):
                hit.alive = False
                self.score += ENEMY_SCORE
                self.emit("stomp")
                self.add_effect("poof", hit.center_x, hit.top + hit.height / 2.0)
                self.add_popup(f"+{ENEMY_SCORE}", hit.center_x, hit.top)
        self.projectiles = [shot for shot in self.projectiles if shot.alive]

    def _handle_items(self) -> None:
        if self.state is not GameState.PLAYING:
            return
        for coin in self.coins_collectible:
            if coin.alive and _overlaps_bounds(self.player, coin):
                coin.alive = False
                self.collect_coin(coin.x + coin.width / 2.0, coin.y + coin.height / 2.0)
                self.add_popup(f"+{COIN_SCORE}", coin.x, coin.y)
        for item in self.powerups:
            if item.alive and _overlaps_bounds(self.player, item):
                item.alive = False
                self.collect_powerup(
                    item.kind, item.x + item.width / 2.0, item.y + item.height / 2.0
                )
                self.add_popup(f"+{POWERUP_SCORE}", item.x, item.y)

    def _update_timers(self, dt: float) -> None:
        self.player.invulnerable = max(0.0, self.player.invulnerable - dt)
        self.player.hurt_timer = max(0.0, self.player.hurt_timer - dt)
        self.player.attack_cooldown = max(0.0, self.player.attack_cooldown - dt)
        for block in self.blocks:
            block.bump_timer = max(0.0, block.bump_timer - dt)
        for item in self.powerups:
            item.age += dt
        for popup in self.popups:
            popup["age"] += dt
        self.popups = [popup for popup in self.popups if popup["age"] < 0.9]
        for effect in self.effects:
            effect["age"] += dt
        self.effects = [effect for effect in self.effects if effect["age"] < 0.5]

    def _solids(self) -> list:
        solids = [*self.level.platforms, *self.level.obstacles]
        solids.extend(block for block in self.blocks if not block.broken)
        return solids

    def _clamp_to_level(self) -> None:
        if self.player.x < 0.0:
            self.player.x = 0.0
            if self.player.vx < 0.0:
                self.player.vx = 0.0
        max_x = self.level.width - self.player.width
        if self.player.x > max_x:
            self.player.x = max_x
            if self.player.vx > 0.0:
                self.player.vx = 0.0

    def _update_state(self) -> None:
        if self.state is not GameState.PLAYING:
            return
        if self.player.y > self.level.death_y:
            self._kill_player()
            return
        if self.player.right < self.level.finish_x:
            return

        bonus = self.level.completion_bonus + self.lives * self.config.rules.completion_life_bonus
        self.score += bonus
        self.add_popup(f"+{bonus}", self.level.finish_x, self.level.ground_top - 160.0)
        if not self._custom_level and self.level_index >= len(self.levels):
            self.state = GameState.GAME_COMPLETE
            self.emit("game_complete")
        else:
            self.state = GameState.COMPLETED
            self.emit("level_complete")

    @property
    def total_levels(self) -> int:
        return len(self.levels)

    @property
    def progress(self) -> float:
        if self.state in (GameState.COMPLETED, GameState.GAME_COMPLETE):
            return 1.0
        start_x = self.level.spawn_x
        finish_player_x = self.level.finish_x - self.player.width
        span = finish_player_x - start_x
        if span <= 0:
            return 1.0
        return clamp((self.player.x - start_x) / span, 0.0, 1.0)

    @property
    def completed(self) -> bool:
        return self.state in (GameState.COMPLETED, GameState.GAME_COMPLETE)

    @property
    def is_dead(self) -> bool:
        return self.state in (GameState.DEAD, GameState.GAME_OVER)

    @property
    def is_completed(self) -> bool:
        return self.completed

    @property
    def done(self) -> bool:
        return self.state in (
            GameState.COMPLETED,
            GameState.GAME_OVER,
            GameState.GAME_COMPLETE,
        )

    def get_progress(self) -> float:
        return self.progress

    def get_status(self) -> dict:
        return {
            "state": self.state.value,
            "progress": self.progress,
            "dead": self.is_dead,
            "game_over": self.state is GameState.GAME_OVER,
            "completed": self.is_completed,
            "game_completed": self.state is GameState.GAME_COMPLETE,
            "done": self.done,
            "time": self.time,
            "score": self.score,
            "coins": self.coins,
            "lives": self.lives,
            "level": self.level_index,
            "total_levels": self.total_levels,
        }

    def get_player_state(self) -> dict:
        player = self.player
        return {
            "x": player.x,
            "y": player.y,
            "width": player.width,
            "height": player.height,
            "vx": player.vx,
            "vy": player.vy,
            "on_ground": player.on_ground,
            "alive": player.alive,
            "facing": player.facing,
            "form": player.form,
            "invulnerable": player.invulnerable > 0.0,
            "attack_cooldown": player.attack_cooldown,
        }

    def get_enemy_states(self) -> list[dict]:
        return [
            {
                "kind": enemy.kind,
                "x": enemy.x,
                "y": enemy.y,
                "width": enemy.width,
                "height": enemy.height,
                "vx": enemy.vx,
                "vy": enemy.vy,
                "alive": enemy.alive,
                "facing": enemy.facing,
                "on_ground": enemy.on_ground,
            }
            for enemy in self.enemies
        ]

    def get_observation_vector(self) -> tuple[float, ...]:
        return observe(self)

    def get_observation(self) -> dict:
        player = self.player
        lookahead = self.config.observation.lookahead
        nearby = []
        for solid in self._solids():
            if solid.right > player.left and solid.left < player.right + lookahead:
                nearby.append(
                    {
                        "kind": solid.kind,
                        "distance": solid.left - player.right,
                        "width": solid.width,
                        "height": solid.height,
                        "top": solid.top,
                        "bottom": solid.bottom,
                    }
                )
        nearby.sort(key=lambda item: item["distance"])

        return {
            "x": player.x,
            "y": player.y,
            "vx": player.vx,
            "vy": player.vy,
            "on_ground": player.on_ground,
            "alive": player.alive,
            "facing": player.facing,
            "form": player.form,
            "invulnerable": player.invulnerable > 0.0,
            "progress": self.progress,
            "state": self.state.value,
            "completed": self.completed,
            "distance_to_finish": self.level.finish_x - player.right,
            "nearby_obstacles": nearby,
            "score": self.score,
            "coins": self.coins,
            "lives": self.lives,
            "level": self.level_index,
            "level_name": self.level.name,
            "level_theme": self.level.theme,
            "total_levels": len(self.levels),
            "enemies": [
                {
                    "kind": enemy.kind,
                    "x": enemy.x,
                    "y": enemy.y,
                    "vx": enemy.vx,
                    "vy": enemy.vy,
                    "alive": enemy.alive,
                }
                for enemy in self.enemies
                if enemy.alive
            ],
            "coins_collectible": [
                {"x": coin.x, "y": coin.y}
                for coin in self.coins_collectible
                if coin.alive
            ],
            "powerups": [
                {"kind": item.kind, "x": item.x, "y": item.y}
                for item in self.powerups
                if item.alive
            ],
            "blocks": [
                {
                    "kind": block.kind,
                    "x": block.x,
                    "y": block.y,
                    "used": block.used,
                    "broken": block.broken,
                }
                for block in self.blocks
            ],
            "projectiles": [
                {"x": shot.x, "y": shot.y, "vx": shot.vx, "vy": shot.vy}
                for shot in self.projectiles
                if shot.alive
            ],
            "game_completed": self.state is GameState.GAME_COMPLETE,
        }
