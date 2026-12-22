from audio.audio_manager import MUSIC_FILES, SFX_FILES, AudioManager
from game.config import AudioConfig


def test_audio_manager_uses_config_without_opening_device():
    manager = AudioManager(
        AudioConfig(music_enabled=False, sfx_enabled=True, volume=0.4),
        auto_init=False,
    )

    assert manager.available is False
    assert manager.music_enabled is False
    assert manager.sfx_enabled is True
    assert manager.volume == 0.4
    assert manager.play_music("day") is False
    assert manager.play_sfx("jump") is False


def test_audio_toggles_and_volume_are_clamped():
    manager = AudioManager(AudioConfig(), auto_init=False)

    assert manager.toggle_music() is False
    assert manager.music_enabled is False
    assert manager.toggle_music() is True
    assert manager.music_enabled is True
    assert manager.toggle_sfx() is False
    assert manager.sfx_enabled is False
    assert manager.toggle_sfx() is True

    manager.set_volume(2.5)
    assert manager.volume == 1.0
    manager.set_volume(-1.0)
    assert manager.volume == 0.0
    manager.set_volume(0.55)
    assert manager.volume == 0.55


def test_audio_assets_cover_music_and_required_events():
    assert set(MUSIC_FILES) == {"day", "sunset", "night_moon"}
    for name in (
        "jump",
        "coin",
        "powerup",
        "hurt",
        "stomp",
        "death",
        "level_complete",
        "game_complete",
        "break",
        "fireball",
        "bump",
    ):
        assert name in SFX_FILES

    from audio.audio_manager import ASSETS_AUDIO

    for relative in (*MUSIC_FILES.values(), *SFX_FILES.values()):
        assert (ASSETS_AUDIO / relative).is_file()
