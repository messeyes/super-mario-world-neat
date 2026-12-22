#!/usr/bin/env python3
"""Synthesize original chiptune music and sound effects as mono WAV files."""
from __future__ import annotations

import math
import random
import struct
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIO_DIR = ROOT / "assets" / "audio"
SAMPLE_RATE = 22050


def midi(note: int) -> float:
    return 440.0 * (2.0 ** ((note - 69) / 12.0))


def write_wav(path: Path, samples: list[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = [max(-32767, min(32767, int(round(s * 32767)))) for s in samples]
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(struct.pack(f"<{len(pcm)}h", *pcm))


def tone(
    freq: float,
    duration: float,
    wave_kind: str = "square",
    volume: float = 0.25,
    attack: float = 0.008,
    release: float = 0.03,
    duty: float = 0.5,
    pitch_end: float | None = None,
    vib: float = 0.0,
) -> list[float]:
    count = max(1, int(duration * SAMPLE_RATE))
    out: list[float] = []
    phase = 0.0
    target = freq if pitch_end is None else pitch_end
    for i in range(count):
        t = i / count
        cur = freq + (target - freq) * t
        if vib:
            cur *= 1.0 + math.sin(2.0 * math.pi * 5.5 * i / SAMPLE_RATE) * vib
        phase += cur / SAMPLE_RATE
        phase -= int(phase)
        if wave_kind == "square":
            raw = 1.0 if phase < duty else -1.0
        elif wave_kind == "pulse":
            raw = 1.0 if phase < 0.25 else -1.0
        elif wave_kind == "triangle":
            raw = 4.0 * abs(phase - 0.5) - 1.0
        elif wave_kind == "sine":
            raw = math.sin(phase * math.tau)
        elif wave_kind == "saw":
            raw = 2.0 * phase - 1.0
        else:
            raw = 0.0
        elapsed = i / SAMPLE_RATE
        remaining = (count - i) / SAMPLE_RATE
        env = 1.0
        if attack > 0 and elapsed < attack:
            env *= elapsed / attack
        if release > 0 and remaining < release:
            env *= remaining / release
        out.append(raw * volume * env)
    return out


def noise(duration: float, volume: float = 0.2, seed: int = 1, decay: bool = True) -> list[float]:
    rng = random.Random(seed)
    count = max(1, int(duration * SAMPLE_RATE))
    out: list[float] = []
    for i in range(count):
        env = 1.0 - i / count if decay else 1.0
        fade = min(1.0, i / 40.0, (count - i) / 80.0)
        out.append((rng.uniform(-1.0, 1.0)) * volume * env * fade)
    return out


def mix_into(target: list[float], source: list[float], start_sec: float, gain: float = 1.0) -> None:
    start = max(0, int(start_sec * SAMPLE_RATE))
    for i, value in enumerate(source):
        idx = start + i
        if idx >= len(target):
            target.extend([0.0] * (idx + 1 - len(target)))
        target[idx] += value * gain


def normalize(samples: list[float], peak: float = 0.82) -> list[float]:
    loudest = max((abs(x) for x in samples), default=0.0)
    if loudest == 0.0:
        return samples
    scale = peak / loudest
    return [x * scale for x in samples]


def build_sfx() -> dict[str, list[float]]:
    sfx: dict[str, list[float]] = {}

    jump = tone(220, 0.16, "square", 0.32, pitch_end=520)
    mix_into(jump, tone(440, 0.06, "pulse", 0.08, pitch_end=660), 0.05)
    sfx["jump"] = normalize(jump, 0.7)

    coin: list[float] = []
    mix_into(coin, tone(midi(83), 0.09, "square", 0.25, duty=0.25), 0.0)
    mix_into(coin, tone(midi(88), 0.16, "square", 0.28, duty=0.25, vib=0.004), 0.07)
    sfx["coin"] = normalize(coin, 0.7)

    powerup: list[float] = []
    for i, note in enumerate((72, 76, 79, 84, 88)):
        mix_into(powerup, tone(midi(note), 0.11, "pulse", 0.23, duty=0.25), i * 0.07)
    sfx["powerup"] = normalize(powerup, 0.72)

    hurt = tone(380, 0.26, "saw", 0.3, pitch_end=110, vib=0.03)
    mix_into(hurt, noise(0.12, 0.1, seed=4), 0.0)
    sfx["hurt"] = normalize(hurt, 0.7)

    stomp = tone(170, 0.12, "square", 0.32, pitch_end=70)
    mix_into(stomp, noise(0.08, 0.15, seed=7), 0.0)
    sfx["stomp"] = normalize(stomp, 0.68)

    bump = tone(130, 0.09, "triangle", 0.35, pitch_end=95)
    sfx["bump"] = normalize(bump, 0.55)

    break_brick = noise(0.18, 0.35, seed=11)
    mix_into(break_brick, tone(150, 0.12, "square", 0.22, pitch_end=65), 0.0)
    sfx["break"] = normalize(break_brick, 0.65)

    fireball = tone(760, 0.14, "pulse", 0.25, pitch_end=250, duty=0.25)
    mix_into(fireball, noise(0.08, 0.1, seed=13), 0.0)
    sfx["fireball"] = normalize(fireball, 0.65)

    death: list[float] = []
    for i, note in enumerate((76, 72, 69, 65, 62, 57)):
        mix_into(death, tone(midi(note), 0.16, "square", 0.25, duty=0.5), i * 0.12)
    sfx["death"] = normalize(death, 0.72)

    level_complete: list[float] = []
    fanfare = [(67, 0.12), (72, 0.12), (76, 0.12), (79, 0.24), (76, 0.12), (79, 0.42)]
    cursor = 0.0
    for note, dur in fanfare:
        mix_into(level_complete, tone(midi(note), dur, "square", 0.24, duty=0.25), cursor)
        mix_into(level_complete, tone(midi(note - 12), dur, "triangle", 0.16), cursor)
        cursor += dur
    sfx["level_complete"] = normalize(level_complete, 0.76)

    game_complete: list[float] = []
    victory = [(72, 0.14), (76, 0.14), (79, 0.14), (84, 0.26), (79, 0.14), (84, 0.26), (88, 0.5), (84, 0.18), (88, 0.65)]
    cursor = 0.0
    for note, dur in victory:
        mix_into(game_complete, tone(midi(note), dur, "square", 0.22, duty=0.25, vib=0.004), cursor)
        mix_into(game_complete, tone(midi(note - 12), dur, "triangle", 0.16), cursor)
        cursor += dur
    sfx["game_complete"] = normalize(game_complete, 0.78)

    sfx["menu_move"] = normalize(tone(midi(84), 0.055, "pulse", 0.2, duty=0.25), 0.5)
    confirm: list[float] = []
    mix_into(confirm, tone(midi(79), 0.06, "pulse", 0.22, duty=0.25), 0.0)
    mix_into(confirm, tone(midi(86), 0.1, "pulse", 0.22, duty=0.25), 0.055)
    sfx["menu_confirm"] = normalize(confirm, 0.58)
    back = tone(midi(81), 0.08, "pulse", 0.22, pitch_end=midi(72), duty=0.25)
    sfx["menu_back"] = normalize(back, 0.52)
    return sfx


MUSIC = {
    "day": {
        "bpm": 132,
        "beats": 16,
        "lead": [
            67, 71, 74, 79, 78, 74, 71, 74,
            76, 74, 71, 67, 69, 71, 74, 76,
            79, 78, 76, 74, 71, 74, 76, 79,
            81, 79, 76, 74, 71, 67, 71, 74,
        ],
        "lead_step": 0.5,
        "bass": [43, 43, 50, 50, 48, 43, 50, 50],
        "arp": [67, 71, 74, 79],
    },
    "sunset": {
        "bpm": 108,
        "beats": 16,
        "lead": [
            74, 77, 81, 79, 77, 76, 74, 72,
            69, 72, 74, 77, 76, 74, 69, 74,
            77, 81, 84, 81, 79, 77, 76, 74,
            72, 69, 72, 74, 77, 76, 74, 72,
        ],
        "lead_step": 0.5,
        "bass": [38, 38, 46, 46, 41, 41, 48, 48],
        "arp": [62, 65, 69, 74],
    },
    "night_moon": {
        "bpm": 96,
        "beats": 16,
        "lead": [
            69, None, 72, 76, 74, 72, 71, 69,
            67, 69, 72, 76, 77, 76, 74, 71,
            69, None, 72, 76, 79, 76, 74, 72,
            71, 69, 67, 64, 69, 71, 72, 69,
        ],
        "lead_step": 0.5,
        "bass": [45, 45, 41, 41, 48, 48, 43, 43],
        "arp": [57, 64, 69, 72],
    },
}


def render_music(name: str) -> list[float]:
    data = MUSIC[name]
    beat = 60.0 / data["bpm"]
    total = data["beats"] * beat
    length = int(total * SAMPLE_RATE) + int(0.05 * SAMPLE_RATE)
    out = [0.0] * length
    # Lead melody
    step = data["lead_step"] * beat
    for i, note in enumerate(data["lead"]):
        if note is None:
            continue
        start = i * step
        dur = step * (0.82 if i % 4 != 3 else 0.94)
        wave_kind = "pulse" if name == "day" else "square"
        mix_into(out, tone(midi(note), dur, wave_kind, 0.16, duty=0.25, vib=0.003), start)
        # Soft echo adds depth without external effects.
        if name != "day":
            mix_into(out, tone(midi(note), dur * 0.7, "triangle", 0.035), start + step * 0.5)
    # Bass
    bass_len = data["beats"] / len(data["bass"]) * beat
    for i, note in enumerate(data["bass"]):
        mix_into(out, tone(midi(note), bass_len * 0.88, "triangle", 0.22), i * bass_len)
        mix_into(out, tone(midi(note + 12), bass_len * 0.55, "square", 0.035, duty=0.5), i * bass_len)
    # Sparkling arpeggio on off-beats
    arp = data["arp"]
    for i in range(data["beats"] * 2):
        if i % 4 == 2:
            continue
        note = arp[i % len(arp)] + 12
        mix_into(out, tone(midi(note), 0.055, "pulse", 0.035, duty=0.125), i * beat * 0.5)
    # Light percussion: hats and soft kick
    for i in range(data["beats"] * 2):
        if i % 2 == 1:
            mix_into(out, noise(0.035, 0.045, seed=100 + i), i * beat * 0.5)
        if i % 4 == 0:
            mix_into(out, tone(95, 0.09, "sine", 0.11, pitch_end=48), i * beat * 0.5)
        if i % 8 == 4:
            mix_into(out, noise(0.09, 0.06, seed=200 + i), i * beat * 0.5)
    out = normalize(out, 0.72)
    # Fade loop edges a few milliseconds to avoid clicks.
    fade = min(220, len(out) // 4)
    for i in range(fade):
        gain = i / fade
        out[i] *= gain
        out[-1 - i] *= gain
    return out


def main() -> None:
    for name, samples in build_sfx().items():
        write_wav(AUDIO_DIR / f"{name}.wav", samples)
    for name in MUSIC:
        write_wav(AUDIO_DIR / f"music_{name}.wav", render_music(name))
    print(f"Generated original chiptune audio in {AUDIO_DIR}")


if __name__ == "__main__":
    main()
