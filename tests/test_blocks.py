from game.environment import Environment
from game.physics import Action


def _bump_from_below(env, block) -> None:
    env.player.x = block.x + (block.width - env.player.width) / 2.0
    env.player.y = env.level.ground_top - env.player.height
    env.player.vx = 0.0
    env.player.vy = 0.0
    env.player.on_ground = True
    for _ in range(30):
        env.step(Action(jump=True))
        if block.used:
            break


def test_question_block_releases_coin_and_becomes_used_solid():
    env = Environment()
    block = next(item for item in env.blocks if item.kind == "question_coin")

    _bump_from_below(env, block)

    assert block.used is True
    assert block.broken is False
    assert env.coins == 1
    assert env.score == 100
    assert "coin" in env.events
    assert block in env._solids()
    assert any(item["used"] for item in env.get_observation()["blocks"])


def test_question_power_block_spawns_mushroom_for_small_player():
    env = Environment()
    block = next(item for item in env.blocks if item.kind == "question_power")
    before = len(env.powerups)

    _bump_from_below(env, block)

    assert block.used is True
    assert len(env.powerups) == before + 1
    spawned = env.powerups[-1]
    assert spawned.kind == "mushroom"
    assert spawned.alive is True
    assert spawned.y <= block.y
    assert "bump" in env.events


def test_question_power_block_spawns_flower_for_big_player_and_is_collectible():
    env = Environment()
    block = next(item for item in env.blocks if item.kind == "question_power")
    env.set_player_form("big")
    env.player.y = env.level.ground_top - env.player.height

    _bump_from_below(env, block)

    spawned = env.powerups[-1]
    assert spawned.kind == "flower"
    env.player.x = spawned.x
    env.player.y = spawned.y
    env.player.vy = 0.0
    env.step(Action())
    assert spawned.alive is False
    assert env.player.form == "fire"
    assert env.score >= 500


def test_small_player_bumps_brick_without_breaking_it():
    env = Environment()
    brick = next(item for item in env.blocks if item.kind == "brick")

    _bump_from_below(env, brick)

    assert brick.broken is False
    assert brick.used is False
    assert brick in env._solids()
    assert "bump" in env.events


def test_big_player_breaks_brick_for_score_and_removes_solid():
    env = Environment()
    brick = next(item for item in env.blocks if item.kind == "brick")
    env.set_player_form("big")
    env.player.y = env.level.ground_top - env.player.height

    _bump_from_below(env, brick)

    assert brick.broken is True
    assert brick not in env._solids()
    assert "break" in env.events
    assert env.score == 50


def test_block_blocks_upward_player_movement():
    env = Environment()
    block = next(item for item in env.blocks if item.kind == "question_coin")
    env.player.x = block.x - 6
    env.player.y = env.level.ground_top - env.player.height
    env.player.on_ground = True

    for _ in range(3):
        env.step(Action(jump=True))
        assert env.player.top >= block.bottom
