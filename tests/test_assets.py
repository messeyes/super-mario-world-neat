import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data.startswith(PNG_SIGNATURE), path
    assert data[12:16] == b"IHDR", path
    width, height = struct.unpack(">II", data[16:24])
    return width, height


def test_sprite_sheets_exist_with_expected_dimensions():
    expected = {
        "sprites/player_small.png": (48, 64),
        "sprites/player_big.png": (48, 96),
        "sprites/player_fire.png": (48, 96),
        "sprites/enemies.png": (64, 32),
        "sprites/items.png": (64, 64),
        "sprites/goal.png": (64, 112),
        "tiles/tileset.png": (64, 64),
    }
    for relative, size in expected.items():
        path = ASSETS / relative
        assert path.is_file(), relative
        assert png_size(path) == size


def test_parallax_background_layers_exist_for_all_three_themes():
    for theme in ("day", "sunset", "night_moon"):
        for layer in ("sky", "clouds", "far", "mid", "near"):
            path = ASSETS / "backgrounds" / f"{theme}_{layer}.png"
            assert path.is_file(), path
            assert png_size(path) == (480, 270)
