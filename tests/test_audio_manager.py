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


def test_audio_manager_uses_cli_backend_when_pygame_mixer_is_missing(monkeypatch):
    from audio import audio_manager as module

    spawned = []

    class FakeProcess:
        def __init__(self, cmd):
            self.cmd = cmd
            self.running = True

        def poll(self):
            return None if self.running else 0

        def terminate(self):
            self.running = False

        def wait(self, timeout=None):
            return 0

        def kill(self):
            self.running = False

    def fake_popen(cmd, **kwargs):
        proc = FakeProcess(cmd)
        spawned.append((cmd, kwargs))
        return proc

    manager = module.AudioManager(AudioConfig(volume=0.5), auto_init=False)
    monkeypatch.setattr(manager, "_init_pygame_backend", lambda: False)
    monkeypatch.setattr(
        module.shutil,
        "which",
        lambda tool: f"/usr/bin/{tool}" if tool in {"paplay", "ffplay"} else None,
    )
    monkeypatch.setattr(module.subprocess, "Popen", fake_popen)

    assert manager.init() is True
    assert manager.backend == "cli"
    assert manager.available is True
    assert manager.play_music("sunset") is True
    assert spawned[-1][0][0] == "/usr/bin/ffplay"
    assert manager.play_sfx("coin") is True
    assert spawned[-1][0][0] == "/usr/bin/paplay"
    assert manager.stop_music() is True
    assert manager.play_music("day") is True
    manager.set_volume(0.25)
    assert len(spawned) >= 4
    manager.shutdown()
