from __future__ import annotations

import shutil
import subprocess
import warnings
from pathlib import Path

from game.config import AudioConfig

ASSETS_AUDIO = Path(__file__).resolve().parents[2] / "assets" / "audio"

MUSIC_FILES = {
    "day": "music_day.wav",
    "sunset": "music_sunset.wav",
    "night_moon": "music_night_moon.wav",
}

SFX_FILES = {
    "jump": "jump.wav",
    "coin": "coin.wav",
    "powerup": "powerup.wav",
    "hurt": "hurt.wav",
    "stomp": "stomp.wav",
    "death": "death.wav",
    "level_complete": "level_complete.wav",
    "game_complete": "game_complete.wav",
    "break": "break.wav",
    "fireball": "fireball.wav",
    "bump": "bump.wav",
    "menu_move": "menu_move.wav",
    "menu_confirm": "menu_confirm.wav",
    "menu_back": "menu_back.wav",
}


class AudioManager:
    def __init__(
        self,
        config: AudioConfig | None = None,
        asset_dir: Path | None = None,
        auto_init: bool = True,
    ):
        config = config or AudioConfig()
        self.config = config
        self.asset_dir = Path(asset_dir) if asset_dir is not None else ASSETS_AUDIO
        self.music_enabled = config.music_enabled
        self.sfx_enabled = config.sfx_enabled
        self.volume = max(0.0, min(1.0, float(config.volume)))
        self.available = False
        self.backend: str | None = None
        self.current_music: str | None = None
        self._music: dict[str, object] = {}
        self._sounds: dict[str, object] = {}
        self._music_sound: object | None = None
        self._pygame = None
        self._cli_music_tool: str | None = None
        self._cli_sfx_tool: str | None = None
        self._cli_music_proc: subprocess.Popen | None = None
        self._cli_sfx_procs: list[subprocess.Popen] = []
        if auto_init:
            self.init()

    def init(self) -> bool:
        self.available = False
        self.backend = None
        if self._init_pygame_backend():
            return True
        if self._init_cli_backend():
            return True
        return False

    def _init_pygame_backend(self) -> bool:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                import pygame

            self._pygame = pygame
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=22050, size=-16, channels=1, buffer=512)
            pygame.mixer.set_num_channels(16)
            self._load_assets()
            self.backend = "pygame"
            self.available = True
            return True
        except Exception:
            self.available = False
            self.backend = None
            self._pygame = None
            self._music_sound = None
            self._music.clear()
            self._sounds.clear()
            return False

    def _init_cli_backend(self) -> bool:
        if not self.asset_dir.is_dir():
            return False
        ffplay = shutil.which("ffplay")
        paplay = shutil.which("paplay")
        if ffplay is None and paplay is None:
            return False
        self._cli_music_tool = ffplay or paplay
        self._cli_sfx_tool = paplay or ffplay
        self.backend = "cli"
        self.available = True
        return True

    def _load_assets(self) -> None:
        pygame = self._pygame
        if pygame is None:
            return
        for name, filename in SFX_FILES.items():
            path = self.asset_dir / filename
            if path.is_file():
                try:
                    self._sounds[name] = pygame.mixer.Sound(str(path))
                except Exception:
                    continue
        for name, filename in MUSIC_FILES.items():
            path = self.asset_dir / filename
            if path.is_file():
                try:
                    self._music[name] = pygame.mixer.Sound(str(path))
                except Exception:
                    continue

    def _cli_music_command(self, path: Path) -> list[str]:
        tool = self._cli_music_tool or ""
        if Path(tool).name == "ffplay":
            return [
                tool,
                "-nodisp",
                "-autoexit",
                "-loglevel",
                "quiet",
                "-loop",
                "0",
                "-volume",
                str(round(self.volume * 100)),
                str(path),
            ]
        return [tool, f"--volume={round(self.volume * 65536)}", str(path)]

    def _cli_sfx_command(self, path: Path) -> list[str]:
        tool = self._cli_sfx_tool or ""
        if Path(tool).name == "ffplay":
            return [
                tool,
                "-nodisp",
                "-autoexit",
                "-loglevel",
                "quiet",
                "-volume",
                str(round(self.volume * 100)),
                str(path),
            ]
        return [tool, f"--volume={round(self.volume * 65536)}", str(path)]

    def _spawn_cli(self, command: list[str]) -> subprocess.Popen | None:
        try:
            return subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            return None

    def _cli_music_alive(self) -> bool:
        return self._cli_music_proc is not None and self._cli_music_proc.poll() is None

    def _prune_cli_sfx(self) -> None:
        self._cli_sfx_procs = [p for p in self._cli_sfx_procs if p.poll() is None]

    def play_music(self, theme: str) -> bool:
        theme = theme if theme in MUSIC_FILES else "day"
        if not self.music_enabled:
            self.stop_music()
            return False
        if self.current_music == theme and (
            self._music_sound is not None or self._cli_music_alive()
        ):
            return True
        self.stop_music()
        self.current_music = theme
        if not self.available:
            return False
        if self.backend == "cli":
            path = self.asset_dir / MUSIC_FILES[theme]
            if not path.is_file():
                return False
            self._cli_music_proc = self._spawn_cli(self._cli_music_command(path))
            return self._cli_music_proc is not None
        sound = self._music.get(theme)
        if sound is None:
            return False
        try:
            self._music_sound = sound
            self._pygame.mixer.stop()
            sound.set_volume(self.volume)
            sound.play(loops=-1)
            return True
        except Exception:
            self._music_sound = None
            return False

    def stop_music(self) -> bool:
        if self._music_sound is not None and self._pygame is not None:
            try:
                self._music_sound.stop()
            except Exception:
                pass
        if self._cli_music_proc is not None:
            try:
                self._cli_music_proc.terminate()
                self._cli_music_proc.wait(timeout=0.2)
            except Exception:
                try:
                    self._cli_music_proc.kill()
                except Exception:
                    pass
            self._cli_music_proc = None
        self._music_sound = None
        self.current_music = None
        return True

    def play_sfx(self, name: str) -> bool:
        if not self.sfx_enabled or not self.available:
            return False
        if self.backend == "cli":
            filename = SFX_FILES.get(name)
            if filename is None:
                return False
            path = self.asset_dir / filename
            if not path.is_file():
                return False
            self._prune_cli_sfx()
            proc = self._spawn_cli(self._cli_sfx_command(path))
            if proc is None:
                return False
            self._cli_sfx_procs.append(proc)
            return True
        sound = self._sounds.get(name)
        if sound is None:
            return False
        try:
            sound.set_volume(self.volume)
            sound.play()
            return True
        except Exception:
            return False

    def toggle_music(self) -> bool:
        self.music_enabled = not self.music_enabled
        if not self.music_enabled:
            self.stop_music()
        return self.music_enabled

    def toggle_sfx(self) -> bool:
        self.sfx_enabled = not self.sfx_enabled
        return self.sfx_enabled

    def set_volume(self, volume: float) -> float:
        self.volume = max(0.0, min(1.0, float(volume)))
        if self._music_sound is not None:
            try:
                self._music_sound.set_volume(self.volume)
            except Exception:
                pass
        elif self.backend == "cli" and self.current_music and self._cli_music_alive():
            theme = self.current_music
            self.stop_music()
            self.play_music(theme)
        return self.volume

    def shutdown(self) -> None:
        try:
            self.stop_music()
            for proc in self._cli_sfx_procs:
                try:
                    proc.terminate()
                except Exception:
                    pass
            self._cli_sfx_procs.clear()
            if self._pygame is not None and self._pygame.mixer.get_init():
                self._pygame.mixer.quit()
        except Exception:
            pass
        self.available = False
