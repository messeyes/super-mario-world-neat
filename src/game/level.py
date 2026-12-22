from __future__ import annotations

from dataclasses import dataclass

from game.platform import Platform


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

    @property
    def solids(self) -> list[Platform]:
        return [*self.platforms, *self.obstacles]


def create_default_level() -> Level:
    width = 3200.0
    height = 540.0
    ground_top = 460.0
    ground_height = 80.0

    ground_segments = [
        (0.0, 760.0),
        (900.0, 1520.0),
        (1660.0, width),
    ]

    platforms = [
        Platform(start, ground_top, end - start, ground_height, kind="ground")
        for start, end in ground_segments
    ]
    platforms.extend(
        [
            Platform(360.0, 350.0, 140.0, 20.0, kind="platform"),
            Platform(1080.0, 330.0, 150.0, 20.0, kind="platform"),
            Platform(1900.0, 340.0, 160.0, 20.0, kind="platform"),
        ]
    )

    obstacles = [
        Platform(600.0, 420.0, 40.0, 40.0, kind="obstacle"),
        Platform(1280.0, 410.0, 50.0, 50.0, kind="obstacle"),
        Platform(2100.0, 400.0, 40.0, 60.0, kind="obstacle"),
    ]

    holes = [
        (current[1], following[0])
        for current, following in zip(ground_segments, ground_segments[1:])
        if following[0] > current[1]
    ]

    return Level(
        width=width,
        height=height,
        ground_top=ground_top,
        death_y=height + 100.0,
        finish_x=3000.0,
        spawn_x=60.0,
        platforms=platforms,
        obstacles=obstacles,
        holes=holes,
    )
