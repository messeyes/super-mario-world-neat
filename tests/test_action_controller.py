from __future__ import annotations

import math

import pytest

from game.action_controller import ACTION_COUNT, ACTION_NAMES, ActionController, JumpState
from game.environment import Environment


def outputs(right=0.0, left=0.0, jump=0.0, run=0.0):
    return [right, left, jump, run]


def test_outputs_are_converted_to_actions_with_fixed_order():
    controller = ActionController()

    assert ACTION_COUNT == 4
    assert ACTION_NAMES == ("right", "left", "jump", "run")
    action = controller.to_action(outputs(right=0.9, left=0.1, jump=0.6, run=0.4))
    assert action.right is True
    assert action.left is False
    assert action.jump is True
    assert action.run is False
    assert action.fire is False


def test_threshold_is_configurable():
    controller = ActionController(threshold=0.8)

    assert controller.to_action(outputs(right=0.79)).right is False
    assert controller.to_action(outputs(right=0.8)).right is True


def test_contradictory_horizontal_commands_cancel_each_other():
    controller = ActionController()

    action = controller.to_action(outputs(right=0.9, left=0.9, run=0.9))

    assert action.right is False
    assert action.left is False
    assert action.run is True


def test_actions_can_be_combined():
    controller = ActionController()

    action = controller.to_action(outputs(right=1.0, jump=1.0, run=1.0))

    assert action.right is True
    assert action.left is False
    assert action.jump is True
    assert action.run is True


def test_jump_press_hold_and_release_states():
    controller = ActionController()

    controller.to_action(outputs(jump=1.0))
    assert controller.jump_state is JumpState.PRESSED
    assert controller.jump_pressed is True
    assert controller.jump_held is True

    controller.to_action(outputs(jump=1.0))
    assert controller.jump_state is JumpState.HELD
    assert controller.jump_pressed is False
    assert controller.jump_held is True

    controller.to_action(outputs(jump=0.0))
    assert controller.jump_state is JumpState.RELEASED
    assert controller.jump_pressed is False
    assert controller.jump_held is False


def test_controller_does_not_trigger_infinite_jumps_when_jump_is_held():
    controller = ActionController()
    env = Environment()
    jump_command = outputs(jump=1.0)

    env.step(controller.to_action(jump_command))
    assert env.player.vy < 0.0

    for _ in range(180):
        env.step(controller.to_action(jump_command))
        assert env.player.alive is True
    assert env.player.on_ground is True
    assert env.player.vy == 0.0

    controller.to_action(outputs())
    env.step(controller.to_action(outputs()))
    env.step(controller.to_action(jump_command))
    assert env.player.vy < 0.0


def test_jump_is_ignored_while_airborne_even_after_release_and_press():
    controller = ActionController()
    env = Environment()

    env.step(controller.to_action(outputs(jump=1.0)))
    controller.to_action(outputs())
    env.step(controller.to_action(outputs()))
    velocity_before = env.player.vy
    env.step(controller.to_action(outputs(jump=1.0)))

    assert env.player.on_ground is False
    assert env.player.vy > velocity_before


def test_controller_rejects_invalid_outputs():
    controller = ActionController()

    with pytest.raises(ValueError):
        controller.to_action([0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        controller.to_action([0.1, 0.2, 0.3, 0.4, 0.5])
    with pytest.raises(ValueError):
        controller.to_action([0.1, math.nan, 0.3, 0.4])
    with pytest.raises(ValueError):
        ActionController(threshold=math.inf)


def test_controller_is_reproducible_for_same_output_sequence():
    sequence = [
        outputs(right=1.0, jump=1.0, run=1.0),
        outputs(right=0.8, jump=1.0, run=1.0),
        outputs(left=0.9, right=0.9),
        outputs(left=1.0),
        outputs(),
    ]
    first = ActionController()
    second = ActionController()

    first_actions = [first.to_action(values) for values in sequence]
    second_actions = [second.to_action(values) for values in sequence]

    assert first_actions == second_actions
    assert first.jump_state is second.jump_state
