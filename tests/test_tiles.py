from pathlib import Path

from game.level import (
    TILE_SIZE,
    create_default_level,
    load_campaign,
    load_level,
)


def test_campaign_loads_three_distinct_tile_levels():
    levels = load_campaign()

    assert len(levels) >= 3
    assert [level.index for level in levels] == [1, 2, 3]
    assert len({level.theme for level in levels}) == 3
    assert all(level.tile_map for level in levels)
    assert levels[0].width < levels[1].width < levels[2].width
    assert levels[0].completion_bonus < levels[2].completion_bonus


def test_level_map_is_tile_defined_and_builds_collision_geometry():
    level = load_level(1)

    assert level.tile_size == TILE_SIZE
    assert len(level.tile_map) == round(level.height / TILE_SIZE)
    assert all(len(row) == round(level.width / TILE_SIZE) for row in level.tile_map)

    assert level.spawn_x == 60.0
    assert level.finish_x == 3000.0
    assert level.ground_top == 460.0
    assert level.holes == [(760.0, 900.0), (1520.0, 1660.0)]

    obstacle = next(item for item in level.obstacles if item.left == 600.0)
    assert (obstacle.top, obstacle.bottom, obstacle.width, obstacle.height) == (
        420.0,
        460.0,
        40.0,
        40.0,
    )
    assert level.block_specs
    assert level.coin_spawns
    assert level.powerup_spawns
    assert len(level.enemy_spawns) >= 2


def test_levels_define_distinct_mechanics_and_enemy_mix():
    levels = load_campaign()

    enemy_kinds = {
        spawn["kind"] for level in levels for spawn in level.enemy_spawns
    }
    assert {"walker", "flyer"} <= enemy_kinds
    assert any(block["kind"] == "question_power" for lvl in levels for block in lvl.block_specs)
    assert any(block["kind"] == "brick" for lvl in levels for block in lvl.block_specs)
    assert len(levels[2].holes) > len(levels[0].holes)
    assert len(levels[2].enemy_spawns) > len(levels[0].enemy_spawns)


def test_default_level_uses_campaign_first_level():
    default = create_default_level()
    first = load_level(1)

    assert default.width == first.width
    assert default.finish_x == first.finish_x
    assert default.tile_map == first.tile_map


def test_missing_level_raises_clear_error():
    try:
        load_level(Path("does-not-exist.json"))
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("missing level file should raise FileNotFoundError")
