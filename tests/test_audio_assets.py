import struct
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIO = ROOT / "assets" / "audio"

REQUIRED_SFX = {
    "jump": 0.1,
    "coin": 0.15,
    "powerup": 0.3,
    "hurt": 0.2,
    "stomp": 0.08,
    "death": 0.5,
    "level_complete": 0.8,
    "game_complete": 1.5,
    "break": 0.1,
    "fireball": 0.1,
    "bump": 0.05,
    "menu_move": 0.03,
    "menu_confirm": 0.08,
    "menu_back": 0.05,
}


def read_wav(path: Path):
    with wave.open(str(path), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 22050
        frames = wav.readframes(wav.getnframes())
        duration = wav.getnframes() / wav.getframerate()
    samples = struct.unpack(f"<{len(frames) // 2}h", frames)
    return duration, samples


def test_required_sound_effects_are_valid_and_audible():
    for name, minimum_duration in REQUIRED_SFX.items():
        path = AUDIO / f"{name}.wav"
        assert path.is_file(), name
        duration, samples = read_wav(path)
        assert duration >= minimum_duration, name
        assert max(abs(sample) for sample in samples) > 0, name


def test_three_original_music_loops_are_valid():
    for theme in ("day", "sunset", "night_moon"):
        path = AUDIO / f"music_{theme}.wav"
        assert path.is_file(), path
        duration, samples = read_wav(path)
        assert 7.0 <= duration <= 12.0
        assert max(abs(sample) for sample in samples) > 1000


def test_game_complete_jingle_is_longer_than_level_complete():
    level_duration, _ = read_wav(AUDIO / "level_complete.wav")
    game_duration, _ = read_wav(AUDIO / "game_complete.wav")
    assert game_duration > level_duration * 1.5
