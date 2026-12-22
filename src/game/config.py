from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class WindowConfig:
    width: int = 960
    height: int = 540
    fps: int = 60
    title: str = "Super Mario World NEAT"


@dataclass(frozen=True)
class PhysicsConfig:
    fixed_timestep: float = 1.0 / 60.0
    gravity: float = 1800.0
    max_fall_speed: float = 900.0
    walk_acceleration: float = 1600.0
    walk_max_speed: float = 220.0
    run_max_speed: float = 340.0
    ground_deceleration: float = 2000.0
    air_deceleration: float = 600.0
    jump_speed: float = 720.0


@dataclass(frozen=True)
class PlayerConfig:
    width: int = 32
    height: int = 40


@dataclass(frozen=True)
class ObservationConfig:
    lookahead: float = 320.0


@dataclass(frozen=True)
class GameConfig:
    window: WindowConfig = field(default_factory=WindowConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    player: PlayerConfig = field(default_factory=PlayerConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)


def load_config(path: str | Path | None = None) -> GameConfig:
    if path is None:
        path = Path(__file__).resolve().parents[2] / "config" / "game.json"
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return GameConfig(
        window=WindowConfig(**data.get("window", {})),
        physics=PhysicsConfig(**data.get("physics", {})),
        player=PlayerConfig(**data.get("player", {})),
        observation=ObservationConfig(**data.get("observation", {})),
    )
