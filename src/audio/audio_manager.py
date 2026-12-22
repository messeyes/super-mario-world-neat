from __future__ import annotations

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
        self.current_music: str | None = None
        self._music: dict[str, object] = {}
        self._sounds: dict[str, object] = {}
        self._music_sound: object | None = None
        self._pygame = None
        if auto_init:
            self.init()

    def init(self) -> bool:
        try:
            import pygame

            self._pygame = pygame
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=22050, size=-16, channels=1, buffer=512)
            pygame.mixer.set_num_channels(16)
            self._load_assets()
            self.available = True
        except Exception:
            self.available = False
            self._pygame = None
        return self.available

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

    def play_music(self, theme: str) -> bool:
        theme = theme if theme in MUSIC_FILES else "day"
        if not self.music_enabled:
            self.stop_music()
            return False
        if self.current_music == theme and self._music_sound is not None:
            return True
        self.stop_music()
        self.current_music = theme
        if not self.available:
            return False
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

    def stop_music(self) -> None:
        if self._music_sound is not None and self._pygame is not None:
            try:
                self._music_sound.stop()
            except Exception:
                pass
        self._music_sound = None
        self.current_music = None

    def play_sfx(self, name: str) -> bool:
        if not self.sfx_enabled or not self.available:
            return False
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
        return self.volume

    def shutdown(self) -> None:
        try:
            self.stop_music()
            if self._pygame is not None and self._pygame.mixer.get_init():
                self._pygame.mixer.quit()
        except Exception:
            pass
        self.available = False
