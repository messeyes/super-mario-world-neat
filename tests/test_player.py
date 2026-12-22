from game.environment import Environment, GameState
from game.physics import Action


def test_player_accelerates_right_and_left():
    env = Environment()

    env.step(Action(right=True))
    assert env.player.vx > 0.0

    env.reset()
    env.step(Action(left=True))
    assert env.player.vx < 0.0


def test_running_reaches_higher_speed_than_walking():
    env = Environment()
    for _ in range(60):
        env.step(Action(right=True))
    walk_speed = env.player.vx

    env.reset()
    for _ in range(60):
        env.step(Action(right=True, run=True))
    run_speed = env.player.vx

    assert walk_speed == env.config.physics.walk_max_speed
    assert run_speed == env.config.physics.run_max_speed
    assert run_speed > walk_speed


def test_gravity_pulls_airborne_player_down():
    env = Environment()
    env.player.y = 200.0
    env.player.vy = 0.0
    env.player.on_ground = False

    env.step(Action())

    assert env.player.y > 200.0
    assert env.player.vy > 0.0


def test_jump_velocity_and_no_double_jump_when_key_is_held():
    env = Environment()
    env.step(Action(jump=True))
    velocity_after_jump = env.player.vy
    y_after_jump = env.player.y

    assert velocity_after_jump < 0.0
    assert env.player.on_ground is False

    env.step(Action(jump=True))
    assert env.player.vy > velocity_after_jump
    assert env.player.y < y_after_jump

    for _ in range(100):
        env.step(Action(jump=True))
    assert env.player.on_ground is True
    assert env.player.bottom == env.level.ground_top
    assert env.player.vy == 0.0
    assert env.state is GameState.PLAYING


def test_new_jump_is_possible_after_releasing_and_landing():
    env = Environment()
    env.step(Action(jump=True))
    for _ in range(100):
        env.step(Action())
    assert env.player.on_ground is True

    env.step(Action(jump=True))
    assert env.player.vy < 0.0
    assert env.player.on_ground is False


def test_run_and_jump_can_be_combined():
    env = Environment()
    for _ in range(60):
        env.step(Action(right=True, run=True))
    assert env.player.vx == env.config.physics.run_max_speed

    env.step(Action(right=True, run=True, jump=True))

    assert env.player.vy < 0.0
    assert env.player.vx > env.config.physics.walk_max_speed
