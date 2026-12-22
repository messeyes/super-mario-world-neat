from game.environment import Environment, GameState
from game.physics import Action


def test_levels_spawn_walker_and_flyer_enemies():
    env = Environment()
    kinds = {enemy.kind for enemy in env.enemies}

    assert "walker" in kinds
    assert "flyer" in kinds
    assert len(env.enemies) >= 4
    obs = env.get_observation()
    assert len(obs["enemies"]) == len(env.enemies)
    assert all({"kind", "x", "y", "vx", "vy", "alive"} <= set(item) for item in obs["enemies"])


def test_walker_patrols_and_reverses_at_obstacle():
    env = Environment()
    walker = next(enemy for enemy in env.enemies if enemy.kind == "walker")
    obstacle = next(item for item in env.level.obstacles if item.left == 600.0)

    walker.x = obstacle.left - walker.width - 0.5
    walker.y = env.level.ground_top - walker.height
    walker.vx = 68.0
    start_x = walker.x
    env.step(Action())

    assert walker.vx < 0.0
    assert walker.right <= obstacle.left


def test_walker_reverses_at_ledge_instead_of_falling():
    env = Environment()
    walker = next(enemy for enemy in env.enemies if enemy.kind == "walker")
    hole_start, _ = env.level.holes[0]
    walker.x = hole_start - walker.width - 1.0
    walker.y = env.level.ground_top - walker.height
    walker.vx = 80.0
    walker.on_ground = True

    env.step(Action())

    assert walker.vx < 0.0


def test_flyer_moves_predictably_and_bobs_within_range():
    env = Environment()
    flyer = next(enemy for enemy in env.enemies if enemy.kind == "flyer")
    base_y = flyer.base_y
    start_x = flyer.x
    min_y = flyer.y
    max_y = flyer.y

    for _ in range(45):
        env.step(Action())
        min_y = min(min_y, flyer.y)
        max_y = max(max_y, flyer.y)

    assert abs(flyer.x - start_x) > 10.0
    assert abs(flyer.y - base_y) <= 31.0
    assert max_y > min_y


def test_stomping_enemy_defeats_it_and_awards_score():
    env = Environment()
    walker = next(enemy for enemy in env.enemies if enemy.kind == "walker")
    env.player.x = walker.x
    env.player.y = walker.top - env.player.height - 2.0
    env.player.vy = 300.0
    env.player.on_ground = False

    obs = env.step(Action())

    assert walker.alive is False
    assert env.score == 200
    assert env.player.vy < 0.0
    assert env.lives == 3
    assert env.state is GameState.PLAYING
    assert "stomp" in env.events
    assert walker not in obs["enemies"]


def test_touching_enemy_hurts_big_player_once():
    env = Environment()
    env.set_player_form("big")
    walker = next(enemy for enemy in env.enemies if enemy.kind == "walker")
    env.player.x = walker.x
    env.player.y = env.level.ground_top - env.player.height
    env.player.invulnerable = 0.0

    env.step(Action())

    assert env.player.form == "small"
    assert env.lives == 3
    assert env.player.invulnerable > 0.0
    assert env.state is GameState.PLAYING
    assert "hurt" in env.events


def test_small_player_contact_with_enemy_loses_life():
    env = Environment()
    walker = next(enemy for enemy in env.enemies if enemy.kind == "walker")
    env.player.x = walker.x
    env.player.y = env.level.ground_top - env.player.height
    env.player.invulnerable = 0.0

    env.step(Action())

    assert env.lives == 2
    assert env.state is GameState.DEAD
    assert env.player.alive is False
