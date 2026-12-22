from game.environment import Environment
from game.physics import Action


def test_collecting_coin_spawns_sparkle_effect_that_expires():
    env = Environment()
    coin = env.coins_collectible[0]
    env.collect_coin(coin.x + 10, coin.y + 10)

    assert env.effects
    assert env.effects[-1]["kind"] == "sparkle"
    assert env.effects[-1]["x"] == coin.x + 10

    for _ in range(40):
        env.step(Action(), dt=0.02)
    assert env.effects == []


def test_powerup_collection_spawns_sparkle_effect():
    env = Environment()
    item = env.powerups[0]
    item.x = env.player.x
    item.y = env.player.y
    item.alive = True
    env._handle_items()

    assert any(effect["kind"] == "sparkle" for effect in env.effects)


def test_stomping_enemy_spawns_poof_and_score_popup():
    env = Environment()
    enemy = next(enemy for enemy in env.enemies if enemy.kind == "walker")
    env.player.x = enemy.x
    env.player.y = enemy.y - env.player.height + 4
    env.player.vy = 200.0
    env._handle_enemy_collisions()

    assert any(effect["kind"] == "poof" for effect in env.effects)
    assert any(popup["text"] == "+200" for popup in env.popups)
    assert env.score >= 200
