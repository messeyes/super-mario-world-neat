from game.environment import Environment, GameState
from game.physics import Action


def test_player_lands_on_ground_and_does_not_pass_through():
    env = Environment()
    env.player.y = 300.0
    env.player.vy = 0.0
    env.player.on_ground = False

    for _ in range(120):
        env.step(Action())

    assert env.player.bottom == env.level.ground_top
    assert env.player.y == env.level.ground_top - env.player.height
    assert env.player.vy == 0.0
    assert env.player.on_ground is True
    assert env.player.alive is True


def test_player_lands_on_elevated_platform():
    env = Environment()
    platform = next(
        p for p in env.level.platforms if p.kind == "platform" and p.left == 360.0
    )
    env.player.x = platform.left + 40.0
    env.player.y = platform.top - 100.0
    env.player.vx = 0.0
    env.player.vy = 0.0
    env.player.on_ground = False

    for _ in range(120):
        env.step(Action())

    assert env.player.bottom == platform.top
    assert env.player.y == platform.top - env.player.height
    assert env.player.on_ground is True
    assert env.state is GameState.PLAYING


def test_lateral_collision_stops_player_at_obstacle():
    env = Environment()
    obstacle = next(o for o in env.level.obstacles if o.left == 600.0)
    env.player.x = obstacle.left - env.player.width - 40.0
    env.player.y = env.level.ground_top - env.player.height
    env.player.on_ground = True

    for _ in range(120):
        env.step(Action(right=True))

    assert env.player.right == obstacle.left
    assert env.player.vx == 0.0
    assert env.player.alive is True


def test_falling_into_hole_kills_player_and_allows_reset():
    env = Environment()
    hole_start, hole_end = env.level.holes[0]
    env.player.x = (hole_start + hole_end) / 2.0 - env.player.width / 2.0
    env.player.y = env.level.ground_top - env.player.height
    env.player.vx = 0.0
    env.player.vy = 0.0
    env.player.on_ground = False

    for _ in range(120):
        obs = env.step(Action())
        if env.state is GameState.DEAD:
            break

    assert env.state is GameState.DEAD
    assert env.player.alive is False
    assert obs["state"] == "dead"
    assert obs["alive"] is False

    frozen_y = env.player.y
    env.step(Action())
    assert env.player.y == frozen_y

    env.reset()
    assert env.state is GameState.PLAYING
    assert env.player.alive is True
    assert env.player.x == env.level.spawn_x
