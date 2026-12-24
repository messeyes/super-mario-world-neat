from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from ai.behavior import (
    BEHAVIOR_SCHEMA_VERSION,
    BehaviorCollector,
    BehaviorThresholds,
    EnemyEvent,
    EpisodeEvent,
    JumpEvent,
    MovementEvent,
    ObstacleEvent,
)
from ai.agent_runner import AgentRunner
from ai.fitness import compute_fitness
from ai.population_manager import PopulationManager


class FakeEnv:
    def __init__(self, *, obstacles=(), holes=(), enemies=(), ground_top=460.0):
        self.player = SimpleNamespace(
            x=0.0,
            y=0.0,
            width=32,
            height=40,
            vx=0.0,
            vy=0.0,
            on_ground=True,
        )
        self.level = SimpleNamespace(
            obstacles=list(obstacles),
            holes=list(holes),
            ground_top=ground_top,
        )
        self.enemies = list(enemies)
        self.config = SimpleNamespace(physics=SimpleNamespace(walk_max_speed=220.0))
        self.events = []
        self.is_dead = False
        self.is_completed = False
        self.state = SimpleNamespace(value="playing")
        self.seed = 9

    def move(self, *, x=None, y=None, vx=None, vy=None, grounded=None):
        if x is not None:
            self.player.x = x
        if y is not None:
            self.player.y = y
        if vx is not None:
            self.player.vx = vx
        if vy is not None:
            self.player.vy = vy
        if grounded is not None:
            self.player.on_ground = grounded


def _obstacle(x, y=0.0, width=20, height=40, kind="pipe"):
    return SimpleNamespace(
        x=x,
        y=y,
        width=width,
        height=height,
        left=x,
        top=y,
        right=x + width,
        bottom=y + height,
        kind=kind,
    )


def _enemy(x, y=460.0, kind="walker", alive=True):
    width, height = 26, 20
    return SimpleNamespace(
        kind=kind,
        x=x,
        y=y,
        width=width,
        height=height,
        alive=alive,
        left=x,
        top=y,
        right=x + width,
        bottom=y + height,
    )


def test_collector_records_movement_events_and_termination_in_step_order():
    env = FakeEnv()
    collector = BehaviorCollector()
    collector.start(env, max_steps=3, seed=9)
    env.move(x=10.0, y=2.0, vx=100.0, vy=-20.0, grounded=False)
    collector.observe_step(env, step=1)
    env.move(x=25.0, vx=300.0, grounded=True)
    collector.observe_step(env, step=2)
    env.move(x=25.0, vx=0.0, grounded=True)
    collector.observe_step(env, step=3)

    behavior = collector.finish(env, timesteps=3)

    assert behavior.schema_version == BEHAVIOR_SCHEMA_VERSION
    assert [event.kind for event in behavior.events] == [
        "movement",
        "movement",
        "movement",
        "episode_termination",
    ]
    moves = [event for event in behavior.events if isinstance(event, MovementEvent)]
    assert [event.step for event in moves] == [1, 2, 3]
    assert moves[0].x == pytest.approx(10.0)
    assert moves[0].y == pytest.approx(2.0)
    assert moves[0].direction == "right"
    assert moves[0].grounded is False
    assert moves[0].running is False
    assert moves[1].direction == "right"
    assert moves[1].running is True
    assert moves[2].direction == "idle"
    termination = behavior.events[-1]
    assert isinstance(termination, EpisodeEvent)
    assert termination.kind == "episode_termination"
    assert termination.step == 3
    assert termination.reason == "max_steps"
    assert behavior.movement.sample_count == 3
    assert behavior.movement.total_horizontal_displacement == pytest.approx(25.0)
    assert behavior.movement.total_distance_traveled == pytest.approx(25.0)
    assert behavior.movement.time_moving == 2
    assert behavior.movement.time_idle == 1
    assert behavior.movement.grounded_steps == 2
    assert behavior.movement.running_steps == 1
    assert behavior.movement.movement_efficiency == pytest.approx(1.0)
    assert behavior.end_x == pytest.approx(25.0)


def test_collector_records_jump_start_release_landing_and_duration():
    env = FakeEnv()
    collector = BehaviorCollector()
    collector.start(env, max_steps=5, seed=4)
    env.move(x=10.0, y=0.0, vx=20.0, vy=-720.0, grounded=False)
    env.events.append("jump")
    collector.observe_step(
        env, step=1, action=SimpleNamespace(jump=True, run=False)
    )
    env.move(x=35.0, y=-20.0, vy=-300.0, grounded=False)
    collector.observe_step(
        env, step=2, action=SimpleNamespace(jump=False, run=False)
    )
    env.move(x=60.0, y=0.0, vy=0.0, grounded=True)
    collector.observe_step(
        env, step=3, action=SimpleNamespace(jump=False, run=False)
    )

    behavior = collector.finish(env, timesteps=3)

    assert env.events == ["jump"]
    jump_events = [
        event for event in behavior.events if isinstance(event, JumpEvent)
    ]
    assert [event.kind for event in jump_events] == [
        "jump_start",
        "jump_release",
        "jump_landing",
    ]
    assert [event.jump_id for event in jump_events] == [1, 1, 1]
    assert jump_events[0].start_step == 1
    assert jump_events[1].duration == 1
    assert jump_events[1].horizontal_displacement == pytest.approx(25.0)
    assert jump_events[2].duration == 2
    assert jump_events[2].horizontal_displacement == pytest.approx(50.0)
    assert jump_events[2].start_x == pytest.approx(10.0)
    assert jump_events[2].end_x == pytest.approx(60.0)
    assert behavior.jumps.jumps == 1
    assert behavior.jumps.jump_count == 1
    assert behavior.jumps.jump_releases == 1
    assert behavior.jumps.landed_jumps == 1
    assert behavior.jumps.unlanded_jumps == 0
    assert behavior.jumps.average_jump_duration == pytest.approx(2.0)
    assert behavior.jumps.maximum_jump_duration == 2
    assert behavior.jumps.average_horizontal_displacement_per_jump == pytest.approx(50.0)
    assert behavior.jumps.jump_frequency == pytest.approx(1 / 3)
    assert behavior.jumps.jumps_ending_in_death == 0
    assert behavior.jumps.jumps_ending_in_termination == 0


def test_unlanded_jump_death_and_termination_metrics_are_distinct():
    died_env = FakeEnv()
    died_collector = BehaviorCollector()
    died_collector.start(died_env, max_steps=5, seed=1)
    died_env.move(x=10.0, y=0.0, vy=-720.0, grounded=False)
    died_env.events.append("jump")
    died_collector.observe_step(
        died_env, step=1, action=SimpleNamespace(jump=True, run=False)
    )
    died_env.move(x=20.0, y=20.0, vy=400.0, grounded=False)
    died_env.events.append("death")
    died_env.is_dead = True
    died_env.state = SimpleNamespace(value="dead")
    died_collector.observe_step(
        died_env, step=2, action=SimpleNamespace(jump=True, run=False)
    )

    died = died_collector.finish(died_env, timesteps=2)

    assert died.died is True
    assert died.jumps.jumps == 1
    assert died.jumps.landed_jumps == 0
    assert died.jumps.unlanded_jumps == 1
    assert died.jumps.jumps_ending_in_death == 1
    assert died.jumps.jumps_ending_in_termination == 0
    assert died.jumps.average_jump_duration is None
    assert died.jumps.maximum_jump_duration is None
    assert died.jumps.average_horizontal_displacement_per_jump is None
    assert any(
        isinstance(event, EpisodeEvent) and event.kind == "episode_death"
        for event in died.events
    )
    assert died.events[-1].kind == "episode_termination"
    assert died.events[-1].reason == "death"

    live_env = FakeEnv()
    live_collector = BehaviorCollector()
    live_collector.start(live_env, max_steps=1, seed=1)
    live_env.move(x=10.0, y=0.0, vy=-720.0, grounded=False)
    live_env.events.append("jump")
    live_collector.observe_step(
        live_env, step=1, action=SimpleNamespace(jump=True, run=False)
    )
    live = live_collector.finish(live_env, timesteps=1)

    assert live.died is False
    assert live.jumps.unlanded_jumps == 1
    assert live.jumps.jumps_ending_in_death == 0
    assert live.jumps.jumps_ending_in_termination == 1
    assert live.events[-1].reason == "max_steps"


def test_obstacle_encounter_outcomes_passed_collided_unresolved_and_gap():
    env = FakeEnv(obstacles=[_obstacle(100.0, y=100.0)])
    collector = BehaviorCollector(BehaviorThresholds(obstacle_encounter_distance=80.0))
    collector.start(env, max_steps=5)
    env.move(x=30.0, y=0.0)
    collector.observe_step(env, step=1)
    env.move(x=120.0, y=0.0)
    collector.observe_step(env, step=2)
    behavior = collector.finish(env, timesteps=2)
    obstacle = next(
        event for event in behavior.events if isinstance(event, ObstacleEvent)
    )
    assert obstacle.step == 1
    assert obstacle.obstacle_kind == "pipe"
    assert obstacle.distance == pytest.approx(38.0)
    assert obstacle.outcome == "passed"
    assert obstacle.resolved_step == 2
    assert behavior.obstacles.encounters == 1
    assert behavior.obstacles.passed == 1
    assert behavior.obstacles.collisions == 0
    assert behavior.obstacles.pass_rate == pytest.approx(1.0)
    assert behavior.obstacles.minimum_encounter_distance == pytest.approx(38.0)

    collided_env = FakeEnv(obstacles=[_obstacle(100.0, y=0.0)])
    collided_collector = BehaviorCollector()
    collided_collector.start(collided_env, max_steps=5)
    collided_env.move(x=60.0, y=0.0)
    collided_collector.observe_step(collided_env, step=1)
    collided_env.move(x=70.0, y=0.0)
    collided_collector.observe_step(collided_env, step=2)
    collided = collided_collector.finish(collided_env, timesteps=2)
    collided_event = next(
        event for event in collided.events if isinstance(event, ObstacleEvent)
    )
    assert collided_event.outcome == "collided"
    assert collided.obstacles.collisions == 1
    assert collided.obstacles.collision_rate == pytest.approx(1.0)
    assert collided.obstacles.pass_rate == pytest.approx(0.0)

    unresolved_env = FakeEnv(obstacles=[_obstacle(100.0, y=0.0)])
    unresolved_collector = BehaviorCollector()
    unresolved_collector.start(unresolved_env, max_steps=2)
    unresolved_env.move(x=50.0)
    unresolved_collector.observe_step(unresolved_env, step=1)
    unresolved = unresolved_collector.finish(unresolved_env, timesteps=1)
    unresolved_event = next(
        event for event in unresolved.events if isinstance(event, ObstacleEvent)
    )
    assert unresolved_event.outcome == "unresolved"
    assert unresolved_event.resolved_step is None
    assert unresolved.obstacles.unresolved == 1
    assert unresolved.obstacles.pass_rate == pytest.approx(0.0)

    gap_env = FakeEnv(holes=[(150.0, 200.0)], ground_top=100.0)
    gap_collector = BehaviorCollector()
    gap_collector.start(gap_env, max_steps=3)
    gap_env.move(x=90.0, y=0.0)
    gap_collector.observe_step(gap_env, step=1)
    gap_env.move(x=130.0, y=110.0)
    gap_collector.observe_step(gap_env, step=2)
    gap = gap_collector.finish(gap_env, timesteps=2)
    gap_event = next(
        event for event in gap.events if isinstance(event, ObstacleEvent)
    )
    assert gap_event.obstacle_kind == "gap"
    assert gap_event.obstacle_id == "gap-0"
    assert gap_event.outcome == "collided"


def test_enemy_encounter_collisions_unresolved_and_unknown_avoidances():
    env = FakeEnv(enemies=[_enemy(120.0, y=100.0)])
    collector = BehaviorCollector(BehaviorThresholds(enemy_encounter_distance=64.0))
    collector.start(env, max_steps=5)
    env.move(x=40.0, y=100.0)
    collector.observe_step(env, step=1)
    env.move(x=105.0, y=100.0)
    env.enemies[0].alive = False
    env.events.append("stomp")
    collector.observe_step(env, step=2)
    behavior = collector.finish(env, timesteps=2)
    enemy_event = next(
        event for event in behavior.events if isinstance(event, EnemyEvent)
    )
    assert enemy_event.step == 1
    assert enemy_event.enemy_id == "enemy-0"
    assert enemy_event.enemy_kind == "walker"
    assert enemy_event.distance == pytest.approx(48.0)
    assert enemy_event.relative_vertical == pytest.approx(-10.0)
    assert enemy_event.outcome == "stomp"
    assert enemy_event.collision is True
    assert enemy_event.interaction == "stomp"
    assert behavior.enemies.encounters == 1
    assert behavior.enemies.confirmed_collisions == 1
    assert behavior.enemies.confirmed_avoidances is None
    assert behavior.enemies.stomps == 1
    assert behavior.enemies.minimum_encounter_distance == pytest.approx(48.0)

    passed_env = FakeEnv(enemies=[_enemy(120.0)])
    passed_collector = BehaviorCollector()
    passed_collector.start(passed_env, max_steps=5)
    passed_env.move(x=40.0)
    passed_collector.observe_step(passed_env, step=1)
    passed_env.move(x=150.0)
    passed_collector.observe_step(passed_env, step=2)
    passed = passed_collector.finish(passed_env, timesteps=2)
    passed_event = next(
        event for event in passed.events if isinstance(event, EnemyEvent)
    )
    assert passed_event.outcome == "no_collision"
    assert passed_event.collision is False
    assert passed.enemies.no_collision_encounters == 1
    assert passed.enemies.confirmed_collisions == 0
    assert passed.enemies.confirmed_avoidances is None

    damage_env = FakeEnv(enemies=[_enemy(120.0, y=0.0)])
    damage_collector = BehaviorCollector()
    damage_collector.start(damage_env, max_steps=5)
    damage_env.move(x=40.0)
    damage_collector.observe_step(damage_env, step=1)
    damage_env.move(x=105.0)
    damage_env.events.append("hurt")
    damage_collector.observe_step(damage_env, step=2)
    damaged = damage_collector.finish(damage_env, timesteps=2)
    damage_event = next(
        event for event in damaged.events if isinstance(event, EnemyEvent)
    )
    assert damage_event.outcome == "damage"
    assert damage_event.interaction == "hurt"
    assert damage_event.collision is True
    assert damaged.enemies.damage_collisions == 1
    assert damaged.enemies.confirmed_collisions == 1

    unresolved_env = FakeEnv(enemies=[_enemy(120.0)])
    unresolved_collector = BehaviorCollector()
    unresolved_collector.start(unresolved_env, max_steps=2)
    unresolved_env.move(x=40.0)
    unresolved_collector.observe_step(unresolved_env, step=1)
    unresolved = unresolved_collector.finish(unresolved_env, timesteps=1)
    unresolved_event = next(
        event for event in unresolved.events if isinstance(event, EnemyEvent)
    )
    assert unresolved_event.outcome == "unresolved"
    assert unresolved.enemies.unresolved == 1


def test_collection_disabled_preserves_runner_results_and_enabled_does_not_change_them(
    small_neat_config,
):
    manager = PopulationManager(small_neat_config, seed=3)
    genome = manager.get_genome(manager.genome_ids[0])
    def structure(current):
        return (
            current.key,
            sorted(current.nodes),
            [
                (
                    key,
                    getattr(connection, "weight", None),
                    getattr(connection, "enabled", None),
                )
                for key, connection in sorted(current.connections.items())
            ],
        )

    before_structure = structure(genome)
    baseline_runner = AgentRunner(small_neat_config, max_steps=20, seed=7)
    baseline = baseline_runner.run_genome(genome, seed=7)
    random.seed(123)
    before_random = random.getstate()

    observed_runner = AgentRunner(
        small_neat_config,
        max_steps=20,
        seed=7,
        collect_behavior=True,
    )
    observed = observed_runner.run_genome(genome, seed=7)

    assert baseline.behavior is None
    assert observed.behavior is not None
    assert observed.timesteps == baseline.timesteps
    assert observed.distance_traveled == baseline.distance_traveled
    assert observed.final_state == baseline.final_state
    assert observed.died == baseline.died
    assert observed.completed == baseline.completed
    assert observed.max_progress == baseline.max_progress
    assert compute_fitness(observed, 20) == compute_fitness(baseline, 20)
    assert observed_runner.env.get_observation_vector() == baseline_runner.env.get_observation_vector()
    assert random.getstate() == before_random
    assert structure(genome) == before_structure
    assert observed.behavior.timesteps == observed.timesteps
    assert len(
        [
            event
            for event in observed.behavior.events
            if isinstance(event, MovementEvent)
        ]
    ) == observed.timesteps
    assert observed.behavior.events[-1].kind == "episode_termination"


def test_runner_rejects_invalid_collection_options(small_neat_config):
    with pytest.raises(TypeError, match="collect_behavior"):
        AgentRunner(small_neat_config, collect_behavior="yes")
    with pytest.raises(TypeError, match="thresholds"):
        AgentRunner(small_neat_config, behavior_thresholds="bad")


def test_behavior_collection_and_analysis_do_not_touch_random_state():
    from ai.behavior import analyze_events

    random.seed(9876)
    before = random.getstate()
    env = FakeEnv()
    collector = BehaviorCollector()
    collector.start(env, max_steps=3, seed=1)
    for step in range(1, 4):
        env.move(x=float(step * 5))
        collector.observe_step(env, step=step)
    behavior = collector.finish(env, timesteps=3)
    analyze_events(
        behavior.events,
        start_x=0.0,
        max_steps=3,
        timesteps=3,
    )
    assert random.getstate() == before


def test_collection_does_not_change_agent_action_sequence(
    small_neat_config, monkeypatch
):
    from ai.neat_agent import NeatAgent

    manager = PopulationManager(small_neat_config, seed=3)
    genome = manager.get_genome(manager.genome_ids[0])
    original_act = NeatAgent.act

    def run(collect_behavior):
        actions = []

        def recording_act(agent, env):
            action = original_act(agent, env)
            actions.append(
                (action.left, action.right, action.jump, action.run, action.fire)
            )
            return action

        monkeypatch.setattr(NeatAgent, "act", recording_act)
        runner = AgentRunner(
            small_neat_config,
            max_steps=25,
            seed=7,
            collect_behavior=collect_behavior,
        )
        result = runner.run_genome(genome, seed=7)
        return actions, result

    baseline_actions, baseline = run(False)
    observed_actions, observed = run(True)

    assert observed.behavior is not None
    assert observed_actions == baseline_actions
    assert observed.timesteps == baseline.timesteps
    assert observed.max_progress == baseline.max_progress
    assert compute_fitness(observed, 25) == compute_fitness(baseline, 25)
