from game.environment import Environment, GameState
from game.physics import Action


def test_collecting_coin_updates_counter_score_and_feedback():
    env = Environment()
    coin = env.coins_collectible[0]
    env.player.x = coin.x
    env.player.y = coin.y
    env.player.vy = 0.0
    start_coins = env.coins

    obs = env.step(Action())

    assert coin.alive is False
    assert env.coins == start_coins + 1
    assert env.score == 100
    assert "coin" in env.events
    assert obs["coins"] == start_coins + 1
    assert len(obs["coins_collectible"]) == len(env.coins_collectible) - 1


def test_collecting_mushroom_grows_player_and_scores():
    env = Environment()
    mushroom = next(item for item in env.powerups if item.kind == "mushroom")
    env.player.x = mushroom.x
    env.player.y = mushroom.y
    env.player.vy = 0.0
    old_height = env.player.height

    obs = env.step(Action())

    assert mushroom.alive is False
    assert env.player.form == "big"
    assert env.player.height > old_height
    assert env.score == 500
    assert "powerup" in env.events
    assert obs["form"] == "big"
    assert obs["score"] == 500


def test_collecting_flower_turns_player_into_fire_form():
    env = Environment()
    flower = next(item for item in env.powerups if item.kind == "flower")
    env.player.x = flower.x
    env.player.y = flower.y
    env.player.vy = 0.0

    env.step(Action())

    assert flower.alive is False
    assert env.player.form == "fire"
    assert env.player.height > 40
    assert env.state is GameState.PLAYING


def test_only_fire_form_shoots_projectiles():
    env = Environment()
    env.enemies = []

    for form in ("small", "big", "fire"):
        env.set_player_form(form)
        env.projectiles = []
        env.player.attack_cooldown = 0.0
        env.step(Action(fire=True))
        if form == "fire":
            assert len(env.projectiles) == 1
            assert "fireball" in env.events
        else:
            assert env.projectiles == []


def test_projectile_count_and_cooldown_are_limited():
    env = Environment()
    env.enemies = []
    env.set_player_form("fire")

    for _ in range(6):
        env.step(Action(fire=True))

    assert 1 <= len(env.projectiles) <= 2


def test_fireball_defeats_enemy_and_awards_score():
    env = Environment()
    env.set_player_form("fire")
    walker = env.enemies[0]
    walker.kind = "walker"
    walker.x = 160.0
    walker.y = env.level.ground_top - walker.height
    walker.vx = 0.0
    env.enemies = [walker]
    env.player.x = 100.0
    env.player.y = env.level.ground_top - env.player.height
    env.player.attack_cooldown = 0.0

    env.step(Action(fire=True))
    for _ in range(40):
        env.step(Action())
        if not walker.alive:
            break

    assert walker.alive is False
    assert env.score >= 200
    assert all(not shot.alive for shot in env.projectiles) or env.projectiles == []
