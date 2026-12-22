from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from game.platform import Platform

TILE_SIZE = 20
ROOT = Path(__file__).resolve().parents[2]
LEVELS_DIR = ROOT / "config" / "levels"

_BLOCK_KINDS = {
    "B": "brick",
    "?": "question_coin",
    "!": "question_power",
    "U": "used",
}
_GROUND_CHARS = {"#", "D"}
_SOLID_CATEGORIES = {
    "#": "ground",
    "D": "ground",
    "=": "platform",
    "S": "obstacle",
    "1": "pipe",
    "2": "pipe",
    "3": "pipe",
    "4": "pipe",
}


@dataclass
class Level:
    width: float
    height: float
    ground_top: float
    death_y: float
    finish_x: float
    spawn_x: float
    platforms: list[Platform]
    obstacles: list[Platform]
    holes: list[tuple[float, float]]
    tile_map: tuple[str, ...] = ()
    tile_size: int = TILE_SIZE
    theme: str = "day"
    index: int = 1
    name: str = "Level"
    completion_bonus: int = 1000
    block_specs: list[dict[str, Any]] = field(default_factory=list)
    coin_spawns: list[tuple[float, float]] = field(default_factory=list)
    powerup_spawns: list[dict[str, Any]] = field(default_factory=list)
    enemy_spawns: list[dict[str, Any]] = field(default_factory=list)

    @property
    def solids(self) -> list[Platform]:
        return [*self.platforms, *self.obstacles]


def _category(char: str) -> str | None:
    return _SOLID_CATEGORIES.get(char)


def _merge_category(rows: list[str], category: str, tile: int) -> list[Platform]:
    by_row: dict[int, list[tuple[int, int]]] = {}
    for r, row in enumerate(rows):
        starts: list[tuple[int, int]] = []
        c = 0
        while c < len(row):
            if _category(row[c]) != category:
                c += 1
                continue
            start = c
            while c < len(row) and _category(row[c]) == category:
                c += 1
            starts.append((start, c))
        if starts:
            by_row[r] = starts

    active: dict[tuple[int, int], tuple[int, int]] = {}
    merged: list[tuple[int, int, int, int]] = []
    for r in range(len(rows)):
        current = set(by_row.get(r, []))
        for span in list(active):
            if span not in current:
                start_row, end_row = active.pop(span)
                merged.append((span[0], start_row, span[1], end_row + 1))
        for span in current:
            if span in active:
                start_row, _ = active[span]
                active[span] = (start_row, r)
            else:
                active[span] = (r, r)
    for span, (start_row, end_row) in active.items():
        merged.append((span[0], start_row, span[1], end_row + 1))

    geometry: list[Platform] = []
    for c0, r0, c1, r1 in sorted(merged, key=lambda item: (item[1], item[0])):
        geometry.append(
            Platform(
                float(c0 * tile),
                float(r0 * tile),
                float((c1 - c0) * tile),
                float((r1 - r0) * tile),
                kind=category,
            )
        )
    return geometry


def _extract_holes(rows: list[str], ground_top: float, tile: int) -> list[tuple[float, float]]:
    row_index = round(ground_top / tile)
    if not (0 <= row_index < len(rows)):
        return []
    row = rows[row_index]
    holes: list[tuple[float, float]] = []
    c = 0
    while c < len(row):
        if row[c] in _GROUND_CHARS:
            c += 1
            continue
        start = c
        while c < len(row) and row[c] not in _GROUND_CHARS:
            c += 1
        holes.append((float(start * tile), float(c * tile)))
    return holes


def level_from_data(data: dict[str, Any], index: int = 1) -> Level:
    tile = int(data.get("tile_size", TILE_SIZE))
    rows: list[str] = list(data["map"])
    width = float(data["width"])
    height = float(data["height"])
    ground_top = float(data.get("ground_top", 460.0))
    expected_cols = round(width / tile)
    normalized = [row.ljust(expected_cols)[:expected_cols] for row in rows]

    platforms = _merge_category(normalized, "ground", tile)
    platforms += _merge_category(normalized, "platform", tile)
    obstacles = _merge_category(normalized, "obstacle", tile)
    obstacles += _merge_category(normalized, "pipe", tile)
    platforms.sort(key=lambda p: (p.y, p.x))
    obstacles.sort(key=lambda p: (p.y, p.x))

    blocks: list[dict[str, Any]] = []
    coins: list[tuple[float, float]] = []
    powerups: list[dict[str, Any]] = []
    enemies: list[dict[str, Any]] = []
    spawn_x: float | None = None
    finish_x: float | None = None

    for r, row in enumerate(normalized):
        for c, char in enumerate(row):
            x, y = float(c * tile), float(r * tile)
            if char == "@":
                spawn_x = x
            elif char == "X":
                finish_x = x
            elif char == "c":
                coins.append((x, y))
            elif char in ("m", "F"):
                powerups.append(
                    {"kind": "mushroom" if char == "m" else "flower", "x": x, "y": y}
                )
            elif char in ("w", "f"):
                enemies.append(
                    {"kind": "walker" if char == "w" else "flyer", "x": x, "y": y}
                )
            elif char in _BLOCK_KINDS:
                blocks.append({"kind": _BLOCK_KINDS[char], "x": x, "y": y})

    if spawn_x is None:
        spawn_x = float(data.get("spawn_x", 60.0))
    if finish_x is None:
        finish_x = float(data.get("finish_x", width - 200.0))

    return Level(
        width=width,
        height=height,
        ground_top=ground_top,
        death_y=height + 100.0,
        finish_x=finish_x,
        spawn_x=spawn_x,
        platforms=platforms,
        obstacles=obstacles,
        holes=_extract_holes(normalized, ground_top, tile),
        tile_map=tuple(normalized),
        tile_size=tile,
        theme=str(data.get("theme", "day")),
        index=index,
        name=str(data.get("name", f"Level {index}")),
        completion_bonus=int(data.get("completion_bonus", 1000)),
        block_specs=blocks,
        coin_spawns=coins,
        powerup_spawns=powerups,
        enemy_spawns=enemies,
    )


def _resolve_level_path(identifier: int | str | Path) -> Path:
    if isinstance(identifier, int):
        return LEVELS_DIR / f"level{identifier}.json"
    if isinstance(identifier, str) and identifier.isdigit():
        return LEVELS_DIR / f"level{int(identifier)}.json"
    return Path(identifier)


def load_level(identifier: int | str | Path = 1) -> Level:
    path = _resolve_level_path(identifier)
    data = json.loads(path.read_text(encoding="utf-8"))
    index = int(data.get("index", 1))
    if isinstance(identifier, int):
        index = identifier
    elif isinstance(identifier, str) and identifier.isdigit():
        index = int(identifier)
    return level_from_data(data, index=index)


def campaign_files() -> list[Path]:
    def sort_key(path: Path) -> tuple[int, str]:
        suffix = path.stem.removeprefix("level")
        return (int(suffix), path.name) if suffix.isdigit() else (10**9, path.name)

    return sorted(LEVELS_DIR.glob("level*.json"), key=sort_key)


def load_campaign() -> list[Level]:
    levels: list[Level] = []
    for index, path in enumerate(campaign_files(), start=1):
        data = json.loads(path.read_text(encoding="utf-8"))
        levels.append(level_from_data(data, index=index))
    return levels


def create_default_level() -> Level:
    return load_level(1)
