from game.environment import Environment, GameState
from game.physics import Action


def test_initial_campaign_state_and_observation():
    env = Environment()
    obs = env.get_observation()

    assert env.lives == 3
    assert env.score == 0
    assert env.coins == 0
    assert env.level_index == 1
    assert env.total_levels == 3
    for key in ("score", "coins", "lives", "level", "level_name", "form", "invulnerable"):
        assert key in obs
    assert obs["score"] == 0
    assert obs["coins"] == 0
    assert obs["lives"] == 3
    assert obs["level"] == 1
    assert obs["form"] == "small"
    assert obs["invulnerable"] is False


def test_coin_and_score_feedback():
    env = Environment()

    env.collect_coin()

    assert env.coins == 1
    assert env.score == 100
    assert "coin" in env.events
    assert env.get_observation()["score"] == 100
    assert env.get_observation()["coins"] == 1


def test_big_player_survives_one_hit_then_shrinks_with_invulnerability():
    env = Environment()
    env.set_player_form("big")
    env.player.x = 300.0
    env.player.y = env.level.ground_top - env.player.height

    assert env.player.height > 40
    assert env.damage() is True
    assert env.player.form == "small"
    assert env.player.height == 40
    assert env.lives == 3
    assert env.player.invulnerable > 0.0
    assert env.state is GameState.PLAYING
    assert "hurt" in env.events

    assert env.damage() is False
    assert env.lives == 3


def test_small_player_damage_loses_life_and_respawns_after_delay():
    env = Environment()
    assert env.damage() is True
    assert env.lives == 2
    assert env.state is GameState.DEAD
    assert env.player.alive is False

    frozen_x = env.player.x
    env.step(Action(right=True))
    assert env.player.x == frozen_x

    dt = env.config.physics.fixed_timestep
    steps = int(env.config.rules.death_delay / dt) + 2
    for _ in range(steps):
        env.step(Action())
        if env.state is GameState.PLAYING:
            break

    assert env.state is GameState.PLAYING
    assert env.player.alive is True
    assert env.player.x == env.level.spawn_x
    assert env.player.invulnerable > 0.0
    assert env.lives == 2


def test_game_over_when_lives_run_out_and_reset_restores_campaign():
    env = Environment()
    env.lives = 1

    env.damage()

    assert env.state is GameState.GAME_OVER
    assert env.lives == 0
    assert env.get_observation()["state"] == "game_over"
    frozen_x = env.player.x
    env.step(Action(right=True))
    assert env.player.x == frozen_x

    obs = env.reset()
    assert env.state is GameState.PLAYING
    assert env.lives == 3
    assert env.score == 0
    assert env.coins == 0
    assert env.level_index == 1
    assert obs["state"] == "playing"


def test_completion_bonus_and_level_progression_preserve_run_stats():
    env = Environment()
    env.score = 400
    env.coins = 2
    env.lives = 2
    env.player.x = env.level.finish_x - env.player.width

    obs = env.step(Action())
    assert env.state is GameState.COMPLETED
    assert obs["completed"] is True
    assert env.score == 400 + env.level.completion_bonus + env.lives * 100
    assert "level_complete" in env.events

    obs = env.advance_level()
    assert env.level_index == 2
    assert env.level.name == "Sunset Ridge"
    assert env.state is GameState.PLAYING
    assert env.player.x == env.level.spawn_x
    assert env.player.bottom == env.level.ground_top
    assert obs["level"] == 2
    assert obs["score"] == 1600
    assert obs["coins"] == 2
    assert obs["lives"] == 2


def test_finishing_final_level_enters_game_complete_state():
    env = Environment()
    env.advance_level() if env.state is GameState.COMPLETED else None
    env.level_index = 3
    env._start_level(3)
    env.player.x = env.level.finish_x - env.player.width

    obs = env.step(Action())

    assert env.state is GameState.GAME_COMPLETE
    assert obs["state"] == "game_complete"
    assert obs["completed"] is True
    assert "game_complete" in env.events
    assert env.advance_level()["level"] == 3
