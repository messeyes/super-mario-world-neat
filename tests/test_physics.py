from game.config import PhysicsConfig
from game.mario import Player
from game.physics import (
    Action,
    apply_gravity,
    apply_horizontal_movement,
    jump,
    move_toward,
)


def make_player(**kwargs) -> Player:
    defaults = dict(x=0.0, y=0.0, width=32, height=40, on_ground=True)
    defaults.update(kwargs)
    return Player(**defaults)


def test_gravity_is_applied_and_capped():
    physics = PhysicsConfig()
    player = make_player()

    apply_gravity(player, 0.1, physics)
    assert player.vy == physics.gravity * 0.1

    for _ in range(200):
        apply_gravity(player, physics.fixed_timestep, physics)
    assert player.vy == physics.max_fall_speed


def test_horizontal_input_accelerates_player():
    physics = PhysicsConfig()
    player = make_player()

    apply_horizontal_movement(player, Action(right=True), physics.fixed_timestep, physics)
    assert 0 < player.vx <= physics.walk_acceleration * physics.fixed_timestep


def test_speed_respects_walk_and_run_limits():
    physics = PhysicsConfig()

    walker = make_player()
    runner = make_player()
    for _ in range(600):
        apply_horizontal_movement(walker, Action(right=True), physics.fixed_timestep, physics)
        apply_horizontal_movement(
            runner, Action(right=True, run=True), physics.fixed_timestep, physics
        )

    assert walker.vx == physics.walk_max_speed
    assert runner.vx == physics.run_max_speed
    assert runner.vx > walker.vx
    assert abs(walker.vx) <= physics.walk_max_speed
    assert abs(runner.vx) <= physics.run_max_speed


def test_player_decelerates_without_input():
    physics = PhysicsConfig()
    player = make_player(vx=physics.walk_max_speed)

    for _ in range(600):
        apply_horizontal_movement(player, Action(), physics.fixed_timestep, physics)

    assert player.vx == 0.0
    assert move_toward(5.0, 0.0, 2.0) == 3.0


def test_jump_requires_ground_and_does_not_allow_double_jump():
    physics = PhysicsConfig()
    player = make_player()

    assert jump(player, physics) is True
    assert player.vy == -physics.jump_speed
    assert player.on_ground is False

    velocity_before = player.vy
    assert jump(player, physics) is False
    assert player.vy == velocity_before
