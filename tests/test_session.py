from game.environment import GameState
from game.physics import Action


def test_environment_tracks_animation_time():
    from game.environment import Environment

    env = Environment()
    assert env.time == 0.0
    env.step(Action(), dt=0.1)
    assert abs(env.time - 0.1) < 1e-9
    env.reset()
    assert env.time == 0.0


def test_restart_level_resets_entities_and_keeps_progress():
    from game.environment import Environment

    env = Environment()
    env.score = 700
    env.coins = 2
    env.player.set_form("big")
    coin = env.coins_collectible[0]
    coin.alive = False
    player_x = env.player.x

    obs = env.restart_level()

    assert obs["state"] == GameState.PLAYING.value
    assert env.score == 700
    assert env.coins == 2
    assert env.player.form == "big"
    assert env.coins_collectible[0].alive is True
    assert env.player.x == player_x


def test_restart_level_after_game_over_starts_new_run():
    from game.environment import Environment

    env = Environment()
    env.lives = 0
    env.state = GameState.GAME_OVER
    env.score = 900

    env.restart_level()

    assert env.state is GameState.PLAYING
    assert env.lives == Environment().config.rules.starting_lives
    assert env.score == 0
