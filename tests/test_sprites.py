from game.mario import Player
from visualization.sprites import (
    PLAYER_FRAMES,
    SpriteBank,
    animation_frame,
    enemy_frame,
    player_pose,
)


def make_player(**attrs):
    player = Player(x=0.0, y=0.0, width=32, height=40)
    player.on_ground = True
    for key, value in attrs.items():
        setattr(player, key, value)
    return player


def test_player_pose_matches_movement_and_state():
    assert player_pose(make_player(), 0.0, "playing") == "idle"
    assert player_pose(make_player(vx=120.0), 0.0, "playing") == "walk"
    assert player_pose(make_player(vx=300.0), 0.0, "playing") == "run"
    assert player_pose(make_player(on_ground=False, vy=-200.0), 0.0, "playing") == "jump"
    assert player_pose(make_player(on_ground=False, vy=200.0), 0.0, "playing") == "fall"
    assert player_pose(make_player(hurt_timer=0.2), 0.0, "playing") == "hurt"
    assert player_pose(make_player(alive=False), 0.0, "dead") == "death"
    assert player_pose(make_player(), 0.0, "completed") == "victory"


def test_player_and_enemy_animation_frames_cycle():
    for samples in (0.0, 0.25, 0.61, 1.3):
        assert animation_frame("walk", samples) in PLAYER_FRAMES["walk"]
        assert animation_frame("run", samples) in PLAYER_FRAMES["run"]
        assert animation_frame("idle", samples) in PLAYER_FRAMES["idle"]
    assert animation_frame("jump", 2.0) == 10
    assert animation_frame("fall", 2.0) == 11
    assert enemy_frame("walker", 0.0) != enemy_frame("walker", 0.2)
    assert enemy_frame("flyer", 0.0) != enemy_frame("flyer", 0.15)


def test_sprite_bank_loads_original_sheets_and_scales_frames():
    bank = SpriteBank()

    small = bank.scaled_frame("player_small", 0, 0, 12, 16, 2)
    assert small.get_size() == (24, 32)

    tile = bank.tile(5, 20)
    assert tile.get_size() == (20, 20)

    background = bank.scaled_background("day_sky", 960, 540)
    assert background.get_size() == (960, 540)

    goal = bank.scaled_frame("goal", 0, 0, 32, 112, 2)
    assert goal.get_size() == (64, 224)

    victory = bank.player_frame("player_big", 15, 2)
    assert victory.get_size() == (24, 48)
    small_victory = bank.player_frame("player_small", 15, 2)
    assert small_victory.get_size() == (24, 32)
