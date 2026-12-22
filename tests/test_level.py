from game.camera import Camera
from game.environment import Environment, GameState
from game.physics import Action


def test_default_level_has_required_structure():
    env = Environment()
    level = env.level

    ground = [p for p in level.platforms if p.kind == "ground"]
    elevated = [p for p in level.platforms if p.kind == "platform"]

    assert len(ground) >= 3
    assert len(level.holes) >= 2
    assert len(elevated) >= 2
    assert len(level.obstacles) >= 1
    assert level.finish_x < level.width
    assert any(p.left <= level.finish_x <= p.right for p in ground)


def test_level_starts_in_playing_state_at_spawn():
    env = Environment()
    obs = env.get_observation()

    assert env.state is GameState.PLAYING
    assert env.player.alive is True
    assert env.player.x == env.level.spawn_x
    assert env.player.bottom == env.level.ground_top
    assert env.player.on_ground is True
    assert obs["state"] == "playing"
    assert obs["alive"] is True
    assert obs["on_ground"] is True
    assert obs["progress"] == 0.0
    assert obs["completed"] is False


def test_reset_restores_player_and_environment():
    env = Environment()
    for _ in range(20):
        env.step(Action(right=True, run=True))
    env.player.x = 1500.0
    env.player.vy = 300.0
    env.player.alive = False
    env.state = GameState.DEAD

    obs = env.reset()

    assert env.state is GameState.PLAYING
    assert env.player.alive is True
    assert env.player.x == env.level.spawn_x
    assert env.player.bottom == env.level.ground_top
    assert env.player.vx == 0.0
    assert env.player.vy == 0.0
    assert env.camera.x == 0.0
    assert obs["state"] == "playing"
    assert obs["completed"] is False


def test_reaching_finish_line_completes_level():
    env = Environment()
    env.player.x = env.level.finish_x - env.player.width

    obs = env.step(Action())

    assert env.state is GameState.COMPLETED
    assert env.completed is True
    assert obs["state"] == "completed"
    assert obs["completed"] is True
    assert obs["progress"] == 1.0
    assert obs["alive"] is True

    frozen_x = env.player.x
    env.step(Action(right=True))
    assert env.player.x == frozen_x
    assert env.state is GameState.COMPLETED


def test_camera_follows_player_and_stays_within_level():
    env = Environment()
    assert env.camera.x == 0.0

    env.player.x = 2000.0
    env.step(Action())
    assert 0.0 < env.camera.x < env.camera.max_x
    assert env.camera.world_to_screen(2000.0) == 2000.0 - env.camera.x

    env.player.x = env.level.width - env.player.width
    env.step(Action())
    assert env.camera.x == env.camera.max_x
    assert env.camera.max_x == env.level.width - env.config.window.width


def test_camera_clamps_to_zero_near_level_start():
    camera = Camera(viewport_width=960.0, level_width=3200.0)

    assert camera.update(100.0) == 0.0
    assert camera.update(-500.0) == 0.0


def test_observation_exposes_state_and_nearby_obstacles():
    env = Environment()
    env.player.x = 500.0

    obs = env.get_observation()

    for key in (
        "x",
        "y",
        "vx",
        "vy",
        "on_ground",
        "alive",
        "progress",
        "state",
        "completed",
        "distance_to_finish",
        "nearby_obstacles",
    ):
        assert key in obs

    obstacles = [
        item for item in obs["nearby_obstacles"] if item["kind"] == "obstacle"
    ]
    assert obstacles
    assert obstacles[0]["distance"] == 600.0 - (500.0 + env.player.width)
    assert obstacles[0]["top"] == 420.0
    assert obstacles[0]["bottom"] == 460.0
    assert obstacles[0]["width"] == 40.0
    assert obstacles[0]["height"] == 40.0
