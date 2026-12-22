from __future__ import annotations

from enum import Enum

from game.camera import Camera
from game.config import GameConfig
from game.level import Level, create_default_level
from game.mario import Player
from game.physics import (
    Action,
    apply_gravity,
    apply_horizontal_movement,
    clamp,
    jump,
    move_x,
    move_y,
)


class GameState(Enum):
    PLAYING = "playing"
    DEAD = "dead"
    COMPLETED = "completed"


class Environment:
    def __init__(self, config: GameConfig | None = None, level: Level | None = None):
        self.config = config or GameConfig()
        self.level = level or create_default_level()
        self.player = Player(
            x=self.level.spawn_x,
            y=0.0,
            width=self.config.player.width,
            height=self.config.player.height,
        )
        self.camera = Camera(self.config.window.width, self.level.width)
        self.state = GameState.PLAYING
        self._jump_held = False
        self.reset()

    def reset(self) -> dict:
        self.player.reset(
            x=self.level.spawn_x,
            y=self.level.ground_top - self.player.height,
        )
        self.player.on_ground = True
        self.state = GameState.PLAYING
        self._jump_held = False
        self.camera.reset()
        self.camera.update(self.player.center_x)
        return self.get_observation()

    def step(self, action: Action | None = None, dt: float | None = None) -> dict:
        action = action or Action()
        dt = self.config.physics.fixed_timestep if dt is None else dt

        if self.state is not GameState.PLAYING:
            self._jump_held = action.jump
            return self.get_observation()

        jump_pressed = action.jump and not self._jump_held
        self._jump_held = action.jump
        if jump_pressed:
            jump(self.player, self.config.physics)

        apply_horizontal_movement(self.player, action, dt, self.config.physics)
        apply_gravity(self.player, dt, self.config.physics)
        move_x(self.player, self.level.solids, self.player.vx * dt)
        move_y(self.player, self.level.solids, self.player.vy * dt)

        self._clamp_to_level()
        self._update_state()
        self.camera.update(self.player.center_x)
        return self.get_observation()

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
        if self.player.y > self.level.death_y:
            self.player.alive = False
            self.state = GameState.DEAD
        elif self.player.right >= self.level.finish_x:
            self.state = GameState.COMPLETED

    @property
    def progress(self) -> float:
        if self.state is GameState.COMPLETED:
            return 1.0
        start_x = self.level.spawn_x
        finish_player_x = self.level.finish_x - self.player.width
        span = finish_player_x - start_x
        if span <= 0:
            return 1.0
        return clamp((self.player.x - start_x) / span, 0.0, 1.0)

    @property
    def completed(self) -> bool:
        return self.state is GameState.COMPLETED

    def get_observation(self) -> dict:
        player = self.player
        lookahead = self.config.observation.lookahead
        nearby = []
        for solid in self.level.solids:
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
            "progress": self.progress,
            "state": self.state.value,
            "completed": self.state is GameState.COMPLETED,
            "distance_to_finish": self.level.finish_x - player.right,
            "nearby_obstacles": nearby,
        }
