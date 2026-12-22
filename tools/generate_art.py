#!/usr/bin/env python3
"""Generate the original 16-bit style pixel art used by the game.

Everything is drawn procedurally from small pixel primitives so the project
ships original, reproducible art without third-party image tools.
"""
from __future__ import annotations

import math
import random
import struct
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"

Color = tuple[int, int, int]
RGBA = tuple[int, int, int, int]


def c(value: str, alpha: int = 255) -> RGBA:
    value = value.lstrip("#")
    return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16), alpha)


class Canvas:
    def __init__(self, width: int, height: int, fill: RGBA = (0, 0, 0, 0)):
        self.width = width
        self.height = height
        self.buffer = bytearray(width * height * 4)
        if fill != (0, 0, 0, 0):
            self.rect(0, 0, width, height, fill)

    def copy(self) -> "Canvas":
        other = Canvas(self.width, self.height)
        other.buffer[:] = self.buffer
        return other

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def px(self, x: int, y: int, color: RGBA) -> None:
        if self.in_bounds(x, y):
            i = (y * self.width + x) * 4
            self.buffer[i : i + 4] = bytes(color)

    def alpha(self, x: int, y: int) -> int:
        if not self.in_bounds(x, y):
            return 0
        return self.buffer[(y * self.width + x) * 4 + 3]

    def rect(self, x: int, y: int, w: int, h: int, color: RGBA) -> None:
        for yy in range(y, y + h):
            for xx in range(x, x + w):
                self.px(xx, yy, color)

    def hline(self, x: int, y: int, w: int, color: RGBA) -> None:
        self.rect(x, y, w, 1, color)

    def vline(self, x: int, y: int, h: int, color: RGBA) -> None:
        self.rect(x, y, 1, h, color)

    def blit(self, other: "Canvas", ox: int = 0, oy: int = 0) -> None:
        for y in range(other.height):
            for x in range(other.width):
                i = (y * other.width + x) * 4
                if other.buffer[i + 3]:
                    self.px(ox + x, oy + y, tuple(other.buffer[i : i + 4]))  # type: ignore[arg-type]

    def outline(self, color: RGBA, bounds: tuple[int, int, int, int] | None = None) -> None:
        if bounds is None:
            x0, y0, x1, y1 = 0, 0, self.width, self.height
        else:
            x0, y0, x1, y1 = bounds
        source = self.copy()
        for y in range(y0, y1):
            for x in range(x0, x1):
                if source.alpha(x, y):
                    continue
                for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                    if x0 <= nx < x1 and y0 <= ny < y1 and source.alpha(nx, ny):
                        self.px(x, y, color)
                        break

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = bytearray()
        stride = self.width * 4
        for y in range(self.height):
            raw.append(0)
            raw.extend(self.buffer[y * stride : (y + 1) * stride])

        def chunk(tag: bytes, data: bytes) -> bytes:
            return (
                struct.pack(">I", len(data))
                + tag
                + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
            )

        png = b"\x89PNG\r\n\x1a\n"
        png += chunk(b"IHDR", struct.pack(">IIBBBBB", self.width, self.height, 8, 6, 0, 0, 0))
        png += chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        png += chunk(b"IEND", b"")
        path.write_bytes(png)


# ---------------------------------------------------------------------------
# Player sprites
# ---------------------------------------------------------------------------

PALETTES = {
    "red": {
        "shirt": c("e23b34"),
        "shirt_dark": c("931f2c"),
        "shirt_hi": c("ff7760"),
        "overalls": c("2f63c8"),
        "overalls_dark": c("1c3682"),
        "overalls_hi": c("5f91f2"),
        "cap": c("e23b34"),
        "cap_dark": c("931f2c"),
        "cap_hi": c("ff7760"),
        "emblem": c("ffe066"),
    },
    "fire": {
        "shirt": c("f7f1dc"),
        "shirt_dark": c("b8ad93"),
        "shirt_hi": c("ffffff"),
        "overalls": c("ef6b3a"),
        "overalls_dark": c("a8342d"),
        "overalls_hi": c("ffb163"),
        "cap": c("f7f1dc"),
        "cap_dark": c("b8ad93"),
        "cap_hi": c("ffffff"),
        "emblem": c("e23b34"),
    },
}
SKIN = c("f6bd85")
SKIN_DARK = c("c98255")
SKIN_HI = c("ffe0b0")
HAIR = c("4a2720")
HAIR_DARK = c("2b1414")
BOOT = c("9a5a2e")
BOOT_DARK = c("552b1b")
EYE_WHITE = c("fff8e8")
BUTTON = c("ffd34d")
OUTLINE = c("2b1726")


def draw_arm(canvas: Canvas, pal: dict[str, RGBA], side: str, mode: str, dy: int, ty: int, big: bool) -> None:
    if side == "front":
        x = 10
        shirt, shirt_dark = pal["shirt"], pal["shirt_dark"]
    else:
        x = 0
        shirt, shirt_dark = pal["shirt_dark"], pal["shirt_dark"]

    length = 4 if big else 3
    y = ty + dy
    if mode == "down":
        canvas.rect(x, y, 2, length, shirt)
        canvas.px(x + (1 if side == "front" else 0), y + length - 1, (skin := SKIN))
        canvas.px(x + (0 if side == "front" else 1), y + length - 1, SKIN_DARK)
        canvas.px(x, y + length - 1, skin if side == "front" else SKIN_DARK)
        canvas.px(x + 1, y + length - 1, SKIN_DARK if side == "front" else skin)
        canvas.px(x, y + 1, shirt_dark)
    elif mode == "up":
        y = max(1, y - 2)
        canvas.rect(x, y, 2, length - 1, shirt)
        canvas.hline(x, y, 2, SKIN)
        canvas.px(x + (1 if side == "front" else 0), y + length - 2, shirt_dark)
    elif mode == "out":
        ox = 1 if side == "front" else -1
        canvas.rect(x, y, 2, 2, shirt)
        canvas.px(x + ox, y, SKIN)
        canvas.px(x + (0 if side == "front" else 1), y + 1, SKIN_DARK)
    else:  # hidden
        return
    # Keep arm visually attached to the torso.
    if side == "front":
        canvas.px(x - 1, ty, shirt_dark)


def draw_leg(
    canvas: Canvas,
    pal: dict[str, RGBA],
    base_x: int,
    dx: int,
    lift: int,
    h: int,
    big: bool,
    back: bool,
) -> None:
    boot_h = 3 if big else 2
    leg_top = 16 if big else 12
    bottom = h - 1 - lift
    boot_y = bottom - boot_h + 1
    x = base_x + dx
    pants = pal["overalls_dark"] if back else pal["overalls"]
    pants_dark = pal["overalls_dark"]
    boot = BOOT_DARK if back else BOOT
    boot_hi = BOOT_DARK if back else c("d48648")
    if boot_y > leg_top:
        canvas.rect(x, leg_top, 3, boot_y - leg_top, pants)
        canvas.vline(x + 2, leg_top, boot_y - leg_top, pants_dark)
    canvas.rect(x, boot_y, 4, boot_h, boot)
    canvas.hline(x, boot_y, 4, boot_hi)
    canvas.hline(x, bottom, 4, BOOT_DARK)
    if not back:
        canvas.px(x + 3, boot_y + 1, c("f0b06a"))


def draw_plumber(canvas: Canvas, ox: int, oy: int, form: str, big: bool, pose: dict) -> None:
    pal = PALETTES["fire" if form == "fire" else "red"]
    w, h = 12, 24 if big else 16
    bob = pose.get("bob", 0)
    head_h = 8 if big else 7
    torso_top = (8 if big else 7) + bob
    leg_top = 16 if big else 12
    torso_bottom = leg_top - 1
    torso_h = torso_bottom - torso_top + 1
    head_dx = pose.get("lean", 0)
    head_dy = bob
    eyes = pose.get("eyes", "open")

    # Local cell canvas keeps outline checks inside the frame.
    cell = Canvas(w, h)
    front_leg_dx, front_lift, back_leg_dx, back_lift = pose.get("legs", (0, 0, 0, 0))

    draw_arm(cell, pal, "back", pose.get("arm_back", "down"), pose.get("arm_back_dy", 0), torso_top, big)
    draw_leg(cell, pal, 3, back_leg_dx, back_lift, h, big, True)
    draw_leg(cell, pal, 6, front_leg_dx, front_lift, h, big, False)

    # Torso: shirt, straps, overalls and buttons.
    shirt_rows = 3 if big else 2
    cell.rect(2, torso_top, 8, torso_h, pal["shirt_dark"])
    cell.rect(3, torso_top, 6, min(shirt_rows, max(1, torso_h)), pal["shirt"])
    cell.hline(3, torso_top, 4, pal["shirt_hi"])
    overalls_top = torso_top + min(shirt_rows, torso_h)
    overalls_h = max(1, torso_bottom - overalls_top + 1)
    cell.rect(2, overalls_top, 8, overalls_h, pal["overalls_dark"])
    cell.rect(3, overalls_top, 6, max(1, overalls_h - 1), pal["overalls"])
    cell.vline(4, torso_top, min(2, torso_h), pal["overalls"])
    cell.vline(7, torso_top, min(2, torso_h), pal["overalls"])
    cell.px(4, overalls_top + 1, BUTTON)
    cell.px(7, overalls_top + 1, BUTTON)
    if overalls_h > 2:
        cell.px(5, overalls_top + 1, pal["overalls_hi"])
    cell.hline(3, torso_bottom, 6, pal["overalls_dark"])

    draw_arm(cell, pal, "front", pose.get("arm_front", "down"), pose.get("arm_front_dy", 0), torso_top, big)

    # Head and cap.
    hx = head_dx
    hy = head_dy
    face_top = hy + 3
    face_h = head_h - 3
    cell.rect(2 + hx, face_top, 8, face_h, SKIN_DARK)
    cell.rect(2 + hx, face_top, 7, max(1, face_h - 1), SKIN)
    cell.vline(2 + hx, face_top, max(1, face_h - 1), HAIR)
    cell.px(2 + hx, face_top, HAIR_DARK)
    cell.px(2 + hx, face_top + 1, HAIR_DARK)
    cell.hline(3 + hx, face_top, 4, SKIN_HI)
    # Ear and cheek shading.
    cell.px(3 + hx, face_top + face_h - 1, SKIN_DARK)
    cell.px(3 + hx, face_top + 1, SKIN_HI)

    eye_y = face_top + (1 if not big else 1)
    ex = 7 + hx
    if eyes == "x":
        cell.px(ex, eye_y, HAIR_DARK)
        cell.px(ex + 1, eye_y + 1, HAIR_DARK)
        cell.px(ex + 1, eye_y, HAIR_DARK)
        cell.px(ex, eye_y + 1, HAIR_DARK)
    elif eyes == "closed":
        cell.hline(ex - 1, eye_y + 1, 3, HAIR_DARK)
    else:
        cell.px(ex - 1, eye_y, EYE_WHITE)
        cell.px(ex, eye_y, HAIR_DARK)
        cell.px(ex - 1, eye_y + 1, EYE_WHITE)
        cell.px(ex, eye_y + 1, HAIR_DARK)

    # Nose and moustache.
    nose_y = face_top + face_h - 2
    cell.px(9 + hx, nose_y, SKIN)
    cell.px(9 + hx, nose_y + 1, SKIN_DARK)
    must_y = face_top + face_h - 2
    cell.hline(4 + hx, must_y, 4, HAIR_DARK)
    cell.px(4 + hx, must_y + 1, HAIR_DARK)
    cell.px(6 + hx, must_y + 1, HAIR_DARK)
    cell.px(5 + hx, must_y + 1, HAIR)
    if big:
        cell.hline(4 + hx, must_y + 1, 3, HAIR)

    cap_y = hy
    cap_rows = 3 if big else 3
    cell.rect(2 + hx, cap_y + 1, 8, cap_rows - 1, pal["cap_dark"])
    cell.rect(3 + hx, cap_y, 6, 1, pal["cap_hi"])
    cell.rect(3 + hx, cap_y + 1, 6, cap_rows - 2, pal["cap"])
    cell.rect(2 + hx, cap_y + cap_rows - 1, 10, 1, pal["cap"])
    cell.px(11 + hx if hx < 1 else 10 + hx, cap_y + cap_rows - 1, pal["cap_dark"])
    cell.hline(4 + hx, cap_y + 1, 3, pal["cap_hi"])
    # Cap emblem: an original four-pixel star/diamond.
    cell.px(6 + hx, cap_y + 1, pal["emblem"])
    cell.px(5 + hx, cap_y + 2, pal["emblem"])
    cell.px(6 + hx, cap_y + 2, pal["cap_dark"])
    cell.px(7 + hx, cap_y + 2, pal["emblem"])
    # Hair tuft beneath the cap.
    cell.px(2 + hx, face_top, HAIR_DARK)
    cell.px(3 + hx, face_top, HAIR_DARK)

    cell.outline(OUTLINE, (0, 0, w, h))
    canvas.blit(cell, ox, oy)


PLAYER_POSES: list[tuple[str, dict]] = [
    ("idle_0", dict(bob=0, legs=(0, 0, 0, 0), arm_front="down", arm_back="down", eyes="open")),
    ("idle_1", dict(bob=1, legs=(0, 0, 0, 0), arm_front="down", arm_front_dy=1, arm_back="down", arm_back_dy=1, eyes="open")),
    ("walk_0", dict(bob=0, legs=(1, 0, -1, 1), arm_front="down", arm_front_dy=1, arm_back="down", arm_back_dy=-1)),
    ("walk_1", dict(bob=1, legs=(0, 0, 0, 1), arm_front="down", arm_front_dy=1, arm_back="down", arm_back_dy=-1)),
    ("walk_2", dict(bob=0, legs=(-1, 1, 1, 0), arm_front="down", arm_front_dy=-1, arm_back="down", arm_back_dy=1)),
    ("walk_3", dict(bob=1, legs=(0, 1, 0, 0), arm_front="down", arm_front_dy=-1, arm_back="down", arm_back_dy=1)),
    ("run_0", dict(bob=0, lean=1, legs=(2, 0, -2, 1), arm_front="down", arm_front_dy=1, arm_back="up", arm_back_dy=-1)),
    ("run_1", dict(bob=0, lean=1, legs=(1, 1, -1, 2), arm_front="down", arm_front_dy=0, arm_back="down", arm_back_dy=-1)),
    ("run_2", dict(bob=0, lean=1, legs=(-2, 2, 2, 0), arm_front="up", arm_front_dy=-1, arm_back="down", arm_back_dy=1)),
    ("run_3", dict(bob=0, lean=1, legs=(-1, 2, 1, 1), arm_front="down", arm_front_dy=-1, arm_back="down", arm_back_dy=0)),
    ("jump", dict(bob=0, lean=1, legs=(1, 1, -1, 2), arm_front="up", arm_back="up", eyes="open")),
    ("fall", dict(bob=0, legs=(2, 0, -2, 0), arm_front="out", arm_back="out", eyes="open")),
    ("hurt", dict(bob=1, lean=-1, legs=(0, 0, -1, 0), arm_front="up", arm_back="up", eyes="x")),
    ("death_a", dict(bob=0, lean=-1, legs=(1, 1, -1, 1), arm_front="up", arm_back="up", eyes="x")),
    ("death_b", dict(bob=0, lean=1, legs=(-1, 1, 1, 1), arm_front="up", arm_back="up", eyes="x")),
    ("victory", dict(bob=0, legs=(0, 0, 0, 0), arm_front="up", arm_back="down", arm_back_dy=1, eyes="open")),
]


def make_player_sheet(form: str) -> Canvas:
    big = form != "small"
    fw, fh = 12, 24 if big else 16
    cols = 4
    rows = 4
    sheet = Canvas(cols * fw, rows * fh)
    for index, (_, pose) in enumerate(PLAYER_POSES):
        draw_plumber(sheet, (index % cols) * fw, (index // cols) * fh, form, big, pose)
    return sheet


# ---------------------------------------------------------------------------
# Enemies
# ---------------------------------------------------------------------------

def draw_walker(canvas: Canvas, ox: int, oy: int, frame: int) -> None:
    cell = Canvas(16, 16)
    shell = c("8b4fa8")
    shell_dark = c("4d2b6b")
    shell_hi = c("c48dde")
    face = c("f1c98a")
    face_dark = c("b9825c")
    foot = c("45233e")
    # Feet
    f1 = -1 if frame == 0 else 0
    f2 = 0 if frame == 0 else -1
    cell.rect(2 + f1, 13, 4, 2, foot)
    cell.rect(10 + f2, 13, 4, 2, foot)
    # Round shell / body
    cell.rect(2, 3, 12, 10, shell_dark)
    cell.rect(1, 5, 14, 6, shell_dark)
    cell.rect(3, 2, 10, 1, shell_dark)
    cell.rect(3, 4, 10, 8, shell)
    cell.hline(4, 3, 8, shell_hi)
    cell.hline(3, 4, 10, shell)
    cell.rect(3, 6, 3, 3, shell_hi)
    cell.px(3, 6, shell)
    # Face / belly patch
    cell.rect(5, 7, 7, 5, face)
    cell.hline(5, 11, 7, face_dark)
    cell.px(4, 9, face)
    cell.px(12, 9, face_dark)
    # Angry eyes
    cell.rect(5, 6, 3, 2, EYE_WHITE)
    cell.rect(9, 6, 2, 2, EYE_WHITE)
    cell.px(7, 7, HAIR_DARK)
    cell.px(9, 7, HAIR_DARK)
    cell.px(5, 5, HAIR_DARK)
    cell.px(6, 5, HAIR_DARK)
    cell.px(9, 5, HAIR_DARK)
    cell.px(10, 5, HAIR_DARK)
    # Tiny fangs / frown
    cell.hline(7, 10, 3, face_dark)
    cell.px(6, 10, HAIR_DARK)
    cell.px(10, 10, HAIR_DARK)
    cell.outline(OUTLINE, (0, 0, 16, 16))
    canvas.blit(cell, ox, oy)


def draw_walker_flat(canvas: Canvas, ox: int, oy: int) -> None:
    cell = Canvas(16, 16)
    shell = c("8b4fa8")
    shell_dark = c("4d2b6b")
    shell_hi = c("c48dde")
    face = c("f1c98a")
    cell.rect(2, 10, 12, 5, shell_dark)
    cell.rect(3, 9, 10, 5, shell)
    cell.hline(4, 9, 8, shell_hi)
    cell.rect(5, 12, 7, 2, face)
    cell.px(6, 11, HAIR_DARK)
    cell.px(10, 11, HAIR_DARK)
    cell.hline(7, 13, 3, HAIR_DARK)
    cell.outline(OUTLINE, (0, 0, 16, 16))
    canvas.blit(cell, ox, oy)


def draw_flyer(canvas: Canvas, ox: int, oy: int, frame: int) -> None:
    cell = Canvas(16, 16)
    wing = c("f07f73")
    wing_dark = c("a94058")
    wing_hi = c("ffd0a6")
    body = c("3fb9ad")
    body_dark = c("1e6876")
    body_hi = c("8be8cf")
    # Body
    cell.rect(6, 5, 4, 7, body_dark)
    cell.rect(6, 5, 3, 6, body)
    cell.vline(6, 5, 3, body_hi)
    cell.hline(5, 11, 6, body_dark)
    # Antennae / ears
    cell.px(6, 4, HAIR_DARK)
    cell.px(9, 4, HAIR_DARK)
    cell.px(5, 3, HAIR_DARK)
    cell.px(10, 3, HAIR_DARK)
    # Eyes
    cell.px(7, 6, EYE_WHITE)
    cell.px(9, 6, EYE_WHITE)
    cell.px(8, 7, HAIR_DARK)
    cell.px(9, 7, HAIR_DARK)
    # Wings flap
    if frame == 0:
        cell.rect(2, 2, 4, 2, wing_dark)
        cell.rect(1, 3, 4, 3, wing)
        cell.hline(2, 4, 2, wing_hi)
        cell.rect(10, 2, 4, 2, wing_dark)
        cell.rect(11, 3, 4, 3, wing)
        cell.hline(12, 4, 2, wing_hi)
        cell.px(3, 2, wing_hi)
        cell.px(12, 2, wing_hi)
    else:
        cell.rect(1, 7, 4, 3, wing_dark)
        cell.rect(1, 8, 5, 2, wing)
        cell.px(2, 8, wing_hi)
        cell.rect(11, 7, 4, 3, wing_dark)
        cell.rect(10, 8, 5, 2, wing)
        cell.px(13, 8, wing_hi)
    cell.outline(OUTLINE, (0, 0, 16, 16))
    canvas.blit(cell, ox, oy)


def make_enemy_sheet() -> Canvas:
    sheet = Canvas(16 * 4, 16 * 2)
    draw_walker(sheet, 0, 0, 0)
    draw_walker(sheet, 16, 0, 1)
    draw_walker_flat(sheet, 32, 0)
    draw_flyer(sheet, 0, 16, 0)
    draw_flyer(sheet, 16, 16, 1)
    return sheet


# ---------------------------------------------------------------------------
# Items, goal
# ---------------------------------------------------------------------------

def draw_coin(canvas: Canvas, ox: int, oy: int, frame: int) -> None:
    cell = Canvas(16, 16)
    gold = c("ffd447")
    gold_dark = c("c77c22")
    gold_hi = c("fff3a6")
    widths = [8, 6, 3, 6]
    width = widths[frame % 4]
    x0 = (16 - width) // 2
    for row in range(10):
        if row in (0, 9):
            w = max(2, width - 2)
        elif row in (1, 8):
            w = width - 1
        else:
            w = width
        if w <= 0:
            continue
        xx = (16 - w) // 2
        cell.hline(xx, 3 + row, w, gold_dark)
        if w > 2:
            cell.hline(xx + 1, 3 + row, w - 2, gold)
        if width >= 6 and 2 <= row <= 7:
            cell.px(xx + 1, 3 + row, gold_hi)
    if width >= 6:
        cell.px(8, 6, gold_hi)
        cell.px(8, 7, gold_hi)
        cell.hline(7, 8, 2, gold_dark)
    cell.outline(OUTLINE, (0, 0, 16, 16))
    canvas.blit(cell, ox, oy)


def draw_mushroom(canvas: Canvas, ox: int, oy: int, frame: int) -> None:
    cell = Canvas(16, 16)
    cap = c("e94b45")
    cap_dark = c("9f2538")
    cap_hi = c("ff8a6a")
    spot = c("fff1cf")
    stem = c("ffe2b8")
    stem_dark = c("c99267")
    # Cap
    cell.rect(3, 2, 10, 6, cap_dark)
    cell.rect(2, 4, 12, 4, cap_dark)
    cell.rect(3, 3, 10, 5, cap)
    cell.rect(4, 2, 8, 1, cap_hi)
    cell.hline(2, 4, 2, cap)
    cell.hline(12, 4, 2, cap)
    # Spots
    cell.rect(4, 3, 2, 2, spot)
    cell.rect(10, 4, 2, 2, spot)
    cell.rect(7, 2, 2, 2, spot)
    # Stem
    cell.rect(5, 8, 6, 5, stem_dark)
    cell.rect(6, 8, 4, 5, stem)
    cell.hline(5, 12, 6, stem_dark)
    # Eyes
    cell.px(6, 9, HAIR_DARK)
    cell.px(9, 9, HAIR_DARK)
    if frame % 2:
        cell.px(12, 2, spot)
        cell.px(3, 7, cap_hi)
    else:
        cell.px(13, 3, spot)
    cell.outline(OUTLINE, (0, 0, 16, 16))
    canvas.blit(cell, ox, oy)


def draw_flower(canvas: Canvas, ox: int, oy: int, frame: int) -> None:
    cell = Canvas(16, 16)
    petal = c("f05a3b")
    petal_dark = c("9e2838")
    petal_hi = c("ffb341")
    center = c("fff0a0")
    stem = c("3fa85e")
    stem_dark = c("1e6848")
    # Stem and leaves
    cell.rect(7, 8, 2, 6, stem_dark)
    cell.vline(7, 8, 5, stem)
    cell.px(5, 11, stem)
    cell.px(4, 10, stem)
    cell.px(5, 12, stem_dark)
    cell.px(10, 12, stem)
    cell.px(11, 11, stem)
    cell.px(10, 13, stem_dark)
    # Petals rotate between 4 frames
    offsets = [(0, 0), (1, 0), (0, 1), (-1, 0)]
    dx, dy = offsets[frame % 4]
    cell.rect(5, 3, 6, 5, petal_dark)
    cell.rect(4, 4, 8, 3, petal_dark)
    cell.rect(6, 2, 4, 6, petal_dark)
    cell.rect(5, 4, 6, 2, petal)
    cell.rect(6, 3, 4, 4, petal)
    cell.px(6 + dx, 2, petal_hi)
    cell.px(4, 4 + dy, petal_hi)
    cell.px(11, 5 - dy, petal_hi)
    cell.rect(6, 4, 4, 2, center)
    cell.px(7, 4, HAIR_DARK)
    cell.px(8, 5, HAIR_DARK)
    cell.outline(OUTLINE, (0, 0, 16, 16))
    canvas.blit(cell, ox, oy)


def draw_fireball(canvas: Canvas, ox: int, oy: int, frame: int) -> None:
    cell = Canvas(16, 16)
    core = c("fff29a")
    fire = c("ff9d32")
    red = c("d63b2f")
    cell.rect(5, 4, 6, 8, red)
    cell.rect(4, 6, 8, 4, red)
    cell.rect(6, 5, 4, 6, fire)
    cell.rect(6, 6, 4, 4, core)
    if frame % 2:
        cell.px(3, 4, fire)
        cell.px(12, 10, red)
        cell.px(5, 3, core)
    else:
        cell.px(3, 10, fire)
        cell.px(12, 5, red)
        cell.px(10, 4, core)
    cell.outline(OUTLINE, (0, 0, 16, 16))
    canvas.blit(cell, ox, oy)


def make_item_sheet() -> Canvas:
    sheet = Canvas(16 * 4, 16 * 4)
    for i in range(4):
        draw_coin(sheet, i * 16, 0, i)
    for i in range(2):
        draw_mushroom(sheet, i * 16, 16, i)
    for i in range(4):
        draw_flower(sheet, i * 16, 32, i)
    for i in range(2):
        draw_fireball(sheet, i * 16, 48, i)
    return sheet


def make_goal_sheet() -> Canvas:
    cell_w = 32
    sheet = Canvas(cell_w * 2, 112)
    pole = c("e9e4cf")
    pole_dark = c("88857e")
    gold = c("ffd447")
    gold_dark = c("bd7b24")
    flag_a = c("49c1a5")
    flag_b = c("f7f1d4")
    flag_dark = c("247a78")
    base = c("777b8c")
    base_dark = c("3d4056")
    for frame in range(2):
        ox = frame * cell_w
        cell = Canvas(cell_w, 112)
        # Base
        cell.rect(9, 104, 14, 8, base_dark)
        cell.rect(10, 103, 12, 6, base)
        cell.hline(11, 103, 10, c("aeb3c9"))
        # Pole
        cell.rect(13, 8, 4, 98, pole_dark)
        cell.rect(13, 8, 2, 98, pole)
        cell.px(13, 9, c("ffffff"))
        # Finial
        cell.rect(12, 4, 6, 4, gold_dark)
        cell.rect(13, 3, 4, 4, gold)
        cell.px(14, 4, c("fff3a6"))
        # Waving checkered pennant to the right of the pole.
        wave = [0, 1, 2, 0] if frame == 0 else [1, 0, -1, 0]
        for seg in range(4):
            sx = 17 + seg * 3
            sy = 13 + wave[seg]
            h = 14 - seg * 2
            color = flag_a if seg % 2 == 0 else flag_b
            cell.rect(sx, sy, 4, h, color)
            cell.vline(sx + 3, sy, h, flag_dark)
            cell.hline(sx, sy, 3, c("fff1c9") if seg % 2 else c("a4f0cf"))
            cell.px(sx + 1, sy + h // 2, gold_dark if seg % 2 == 0 else flag_a)
            cell.px(sx + 2, sy + h - 2, flag_dark)
        cell.outline(OUTLINE, (0, 0, cell_w, 112))
        sheet.blit(cell, ox, 0)
    return sheet


# ---------------------------------------------------------------------------
# Tileset
# ---------------------------------------------------------------------------

def tile_grass(variant: int = 0) -> Canvas:
    t = Canvas(16, 16)
    dirt = c("b46b3c")
    dirt_dark = c("824423")
    dirt_hi = c("d58d55")
    grass = c("3fb35c")
    grass_dark = c("1d7347")
    grass_hi = c("8ee06b")
    t.rect(0, 0, 16, 16, dirt)
    # dirt speckles
    rng = random.Random(40 + variant)
    for _ in range(18):
        x, y = rng.randrange(16), rng.randrange(5, 16)
        t.px(x, y, rng.choice((dirt_dark, dirt_hi, dirt_dark)))
    t.rect(0, 2, 16, 6, grass_dark)
    t.rect(0, 2, 16, 4, grass)
    # uneven grass fringe
    for x in range(16):
        drop = 1 + ((x * 7 + variant * 3) % 3 == 0) + ((x + variant) % 5 == 0)
        t.vline(x, 5, drop, grass if x % 3 else grass_dark)
    t.hline(0, 2, 16, grass_hi)
    t.px(3, 2, c("c7f28d"))
    t.px(11, 2, c("c7f28d"))
    if variant:
        # tiny flowers / sprout
        t.px(4, 3, c("ffe36e"))
        t.px(11, 4, c("f7a8c8"))
        t.px(11, 3, grass_hi)
    t.outline(OUTLINE, (0, 0, 16, 16))
    return t


def tile_dirt(variant: int = 0) -> Canvas:
    t = Canvas(16, 16)
    dirt = c("a85f35")
    dirt_dark = c("71371f")
    dirt_hi = c("cf8450")
    t.rect(0, 0, 16, 16, dirt)
    rng = random.Random(80 + variant)
    for _ in range(26):
        x, y = rng.randrange(1, 15), rng.randrange(1, 15)
        t.px(x, y, rng.choice((dirt_dark, dirt_hi, dirt)))
    # embedded pebbles
    t.rect(3 + (variant * 5) % 8, 5, 3, 2, dirt_dark)
    t.px(4 + (variant * 5) % 8, 5, dirt_hi)
    t.rect(10 - variant, 10, 2, 2, dirt_hi)
    t.px(10 - variant, 11, dirt_dark)
    t.outline(c("5b2c1b"), (0, 0, 16, 16))
    return t


def tile_stone() -> Canvas:
    t = Canvas(16, 16)
    stone = c("78829a")
    stone_dark = c("414a63")
    stone_hi = c("aab5ca")
    t.rect(0, 0, 16, 16, stone_dark)
    t.rect(1, 1, 14, 14, stone)
    t.rect(2, 2, 12, 2, stone_hi)
    t.hline(1, 8, 14, c("59637d"))
    t.vline(8, 1, 7, c("59637d"))
    t.vline(5, 8, 7, c("59637d"))
    t.vline(12, 8, 7, c("59637d"))
    t.px(2, 2, c("e2ebf7"))
    t.px(14, 13, stone_dark)
    t.px(14, 14, stone_dark)
    t.px(13, 14, stone_dark)
    t.px(2, 9, stone_hi)
    t.px(9, 3, stone_hi)
    t.outline(OUTLINE, (0, 0, 16, 16))
    return t


def tile_platform() -> Canvas:
    t = Canvas(16, 16)
    top = c("e9b964")
    top_hi = c("fff0a8")
    wood = c("b77442")
    wood_dark = c("673d2d")
    wood_hi = c("d7975c")
    t.rect(0, 0, 16, 16, wood_dark)
    t.rect(1, 1, 14, 3, top)
    t.hline(1, 1, 14, top_hi)
    t.rect(1, 5, 14, 7, wood)
    t.hline(1, 5, 14, wood_hi)
    t.vline(7, 4, 9, wood_dark)
    t.vline(14, 4, 10, wood_dark)
    t.hline(1, 12, 14, wood_dark)
    t.rect(3, 8, 2, 2, wood_hi)
    t.rect(10, 9, 3, 2, top)
    t.outline(OUTLINE, (0, 0, 16, 16))
    return t


def tile_brick() -> Canvas:
    t = Canvas(16, 16)
    brick = c("d36a3f")
    brick_dark = c("87372f")
    mortar = c("f1c07a")
    brick_hi = c("f39456")
    t.rect(0, 0, 16, 16, brick_dark)
    t.rect(1, 1, 14, 14, brick)
    t.hline(1, 1, 14, brick_hi)
    # Mortar lines
    for y in (5, 10):
        t.hline(0, y, 16, mortar)
        t.hline(0, y + 1, 16, brick_dark)
    t.vline(5, 2, 3, mortar)
    t.vline(11, 6, 4, mortar)
    t.vline(7, 11, 4, mortar)
    t.px(2, 2, c("ffbd7b"))
    t.px(13, 12, brick_dark)
    t.outline(OUTLINE, (0, 0, 16, 16))
    return t


def tile_question() -> Canvas:
    t = Canvas(16, 16)
    gold = c("f4b52d")
    gold_hi = c("ffe66c")
    gold_dark = c("a85d1d")
    brown = c("7d4521")
    t.rect(0, 0, 16, 16, brown)
    t.rect(1, 1, 14, 14, gold)
    t.hline(1, 1, 14, gold_hi)
    t.vline(1, 1, 14, gold_hi)
    t.hline(1, 14, 14, gold_dark)
    t.vline(14, 1, 14, gold_dark)
    # Corner rivets
    for x, y in ((3, 3), (12, 3), (3, 12), (12, 12)):
        t.px(x, y, brown)
        t.px(x + 1, y + 1, gold_hi)
    # Pixel question mark
    q = [
        ".####.",
        "##..##",
        "....##",
        "...##.",
        "..##..",
        "..##..",
        "......",
        "..##..",
    ]
    for gy, row in enumerate(q):
        for gx, ch in enumerate(row):
            if ch == "#":
                t.px(5 + gx, 4 + gy, brown)
                if gx + 1 < len(row) and row[gx + 1] != "#":
                    t.px(5 + gx, 4 + gy, brown)
    t.outline(OUTLINE, (0, 0, 16, 16))
    return t


def tile_used() -> Canvas:
    t = Canvas(16, 16)
    body = c("9a7850")
    hi = c("c4a173")
    dark = c("5b4130")
    t.rect(0, 0, 16, 16, dark)
    t.rect(1, 1, 14, 14, body)
    t.hline(1, 1, 14, hi)
    t.vline(1, 1, 14, hi)
    t.hline(1, 14, 14, dark)
    t.vline(14, 1, 14, dark)
    for x, y in ((3, 3), (12, 3), (3, 12), (12, 12)):
        t.px(x, y, dark)
    t.rect(6, 6, 4, 4, dark)
    t.px(6, 6, body)
    t.hline(6, 9, 4, hi)
    t.outline(OUTLINE, (0, 0, 16, 16))
    return t


def tile_pipe(part: str) -> Canvas:
    t = Canvas(16, 16)
    green = c("2fb85e")
    green_dark = c("17633f")
    green_hi = c("83eb8d")
    edge = c("0f3b2e")
    if part in ("tl", "tr"):
        t.rect(0, 0, 16, 6, edge)
        t.rect(0, 1, 16, 4, green)
        t.hline(0, 1, 16, green_hi)
        t.hline(0, 5, 16, green_dark)
        if part == "tl":
            t.rect(2, 6, 14, 10, edge)
            t.rect(3, 6, 12, 10, green)
            t.vline(3, 6, 10, green_dark)
            t.vline(5, 6, 10, green_hi)
            t.vline(14, 6, 10, green_dark)
        else:
            t.rect(0, 6, 14, 10, edge)
            t.rect(0, 6, 12, 10, green)
            t.vline(9, 6, 10, green_dark)
            t.vline(11, 6, 10, green_hi)
            t.vline(11, 6, 10, green)
    else:
        if part == "bl":
            t.rect(2, 0, 14, 16, edge)
            t.rect(3, 0, 12, 16, green)
            t.vline(3, 0, 16, green_dark)
            t.vline(5, 0, 16, green_hi)
            t.vline(14, 0, 16, green_dark)
        else:
            t.rect(0, 0, 14, 16, edge)
            t.rect(0, 0, 12, 16, green)
            t.vline(9, 0, 16, green_dark)
            t.vline(11, 0, 16, green)
            t.vline(1, 0, 16, green_hi)
    t.outline(OUTLINE, (0, 0, 16, 16))
    return t


def tile_decor(kind: str) -> Canvas:
    t = Canvas(16, 16)
    if kind == "flower":
        stem = c("2f8f4e")
        petal = c("ffdd66")
        petal2 = c("ff8eab")
        t.vline(4, 9, 5, stem)
        t.vline(11, 10, 4, stem)
        t.px(4, 8, petal)
        t.px(3, 9, petal)
        t.px(5, 9, petal)
        t.px(4, 10, petal)
        t.px(4, 9, c("f08a2a"))
        t.px(11, 9, petal2)
        t.px(10, 10, petal2)
        t.px(12, 10, petal2)
        t.px(11, 11, petal2)
        t.px(11, 10, c("fff3a6"))
    elif kind == "tuft":
        g = c("57bf63")
        d = c("24754a")
        for x, h in ((2, 4), (4, 5), (7, 3), (11, 4), (13, 3)):
            t.vline(x, 16 - h, h, g if x % 2 else d)
            t.px(x - 1, 16 - h + 1, g)
    elif kind == "rock":
        t.rect(4, 11, 7, 4, c("6f7987"))
        t.rect(5, 10, 5, 4, c("9ba6b3"))
        t.hline(5, 10, 4, c("cbd5db"))
        t.hline(5, 14, 6, c("414a5b"))
        t.px(8, 12, c("5c6675"))
    t.outline(OUTLINE, (0, 0, 16, 16))
    return t


def make_tileset() -> Canvas:
    tiles = [
        tile_grass(0),
        tile_dirt(0),
        tile_stone(),
        tile_platform(),
        tile_brick(),
        tile_question(),
        tile_used(),
        tile_pipe("tl"),
        tile_pipe("tr"),
        tile_pipe("bl"),
        tile_pipe("br"),
        tile_grass(1),
        tile_dirt(1),
        tile_decor("flower"),
        tile_decor("tuft"),
        tile_decor("rock"),
    ]
    sheet = Canvas(16 * 4, 16 * 4)
    for index, tile in enumerate(tiles):
        sheet.blit(tile, (index % 4) * 16, (index // 4) * 16)
    return sheet


# ---------------------------------------------------------------------------
# Parallax backgrounds
# ---------------------------------------------------------------------------

THEMES = {
    "day": {
        "sky": ["#3d8fe8", "#74c4f7", "#c8f1fb"],
        "sun": c("fff2a8"),
        "sun_glow": c("9fe0f8"),
        "cloud": c("ffffff"),
        "cloud_shade": c("cfe7f4"),
        "far": c("7da3d8"),
        "far_dark": c("4f76b5"),
        "snow": c("edf7ff"),
        "mid": c("57b06e"),
        "mid_dark": c("2f7d5b"),
        "tree": c("2e8e5d"),
        "tree_dark": c("1a5c4c"),
        "trunk": c("6d4b32"),
        "near": c("1f674e"),
        "near_hi": c("3f9664"),
    },
    "sunset": {
        "sky": ["#512f84", "#c05a8c", "#f4a261", "#ffd28a"],
        "sun": c("ffe3a1"),
        "sun_glow": c("ffbf86"),
        "cloud": c("ffd4b0"),
        "cloud_shade": c("d8868f"),
        "far": c("8e5fa8"),
        "far_dark": c("5e3d7e"),
        "snow": c("ffd9a6"),
        "mid": c("a45d7a"),
        "mid_dark": c("71375f"),
        "tree": c("743b6e"),
        "tree_dark": c("49264f"),
        "trunk": c("4a2a3e"),
        "near": c("342040"),
        "near_hi": c("633257"),
    },
    "night_moon": {
        "sky": ["#0a1038", "#1e2c6e", "#4c5a9c"],
        "sun": c("eef2d4"),
        "sun_glow": c("7d86bc"),
        "cloud": c("4e5a94"),
        "cloud_shade": c("30386c"),
        "far": c("39447f"),
        "far_dark": c("222b5c"),
        "snow": c("aebbe8"),
        "mid": c("24486a"),
        "mid_dark": c("152f51"),
        "tree": c("1c4a57"),
        "tree_dark": c("102f42"),
        "trunk": c("1a2438"),
        "near": c("0c1b31"),
        "near_hi": c("21415a"),
    },
}


def lerp_color(a: RGBA, b: RGBA, t: float) -> RGBA:
    return tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(4))  # type: ignore[return-value]


BAYER = [
    [0, 8, 2, 10],
    [12, 4, 14, 6],
    [3, 11, 1, 9],
    [15, 7, 13, 5],
]


def make_sky(theme_name: str) -> Canvas:
    theme = THEMES[theme_name]
    stops = [c(code) for code in theme["sky"]]
    sky = Canvas(480, 270)
    for y in range(270):
        pos = y / 269 * (len(stops) - 1)
        idx = min(int(pos), len(stops) - 2)
        frac = pos - idx
        for x in range(480):
            # ordered dithering between gradient stops gives a 16-bit feel
            threshold = (BAYER[y % 4][x % 4] + 0.5) / 16.0
            color = stops[idx] if frac < threshold else stops[idx + 1]
            sky.px(x, y, color)

    if theme_name == "night_moon":
        rng = random.Random(77)
        for _ in range(95):
            x, y = rng.randrange(480), rng.randrange(0, 180)
            star = rng.choice((c("ffffff"), c("bfd4ff"), c("ffe9b0"), c("8ea9e8")))
            sky.px(x, y, c("ffffff"))
            if rng.random() < 0.35:
                sky.px(x - 1, y, c("bfd4ff"))
                sky.px(x + 1, y, c("bfd4ff"))
                sky.px(x, y - 1, c("bfd4ff"))
                sky.px(x, y + 1, c("bfd4ff"))
        # moon with craters
        for y in range(30, 66):
            for x in range(392, 428):
                dx, dy = x - 410, y - 48
                if dx * dx + dy * dy <= 17 * 17:
                    shade = c("e1e7c7") if dx + dy > 9 else theme["sun"]
                    sky.px(x, y, shade)
        for cx, cy, r in ((402, 42, 4), (417, 55, 3), (408, 58, 2)):
            for y in range(cy - r, cy + r + 1):
                for x in range(cx - r, cx + r + 1):
                    if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
                        sky.px(x, y, c("c2caa9"))
        # tiny constellation
        for x, y in ((60, 38), (68, 44), (78, 39), (90, 48)):
            sky.px(x, y, c("e6f0ff"))
    else:
        # Sun / low sunset sun with soft glow
        if theme_name == "sunset":
            sx, sy, radius = 350, 176, 21
        else:
            sx, sy, radius = 402, 54, 17
        for y in range(sy - radius * 2, sy + radius * 2 + 1):
            for x in range(sx - radius * 2, sx + radius * 2 + 1):
                d = math.hypot(x - sx, y - sy)
                if radius + 3 < d <= radius * 1.9 and (x + y) % 3 != 0:
                    sky.px(x, y, theme["sun_glow"])
        for y in range(sy - radius, sy + radius + 1):
            for x in range(sx - radius, sx + radius + 1):
                if (x - sx) ** 2 + (y - sy) ** 2 <= radius * radius:
                    sky.px(x, y, theme["sun"])
        for i in range(0, radius, 3):
            sky.px(sx - i // 2, sy - i, lerp_color(theme["sun"], (255, 255, 255, 255), 0.35))
    return sky


def make_clouds(theme_name: str) -> Canvas:
    theme = THEMES[theme_name]
    canvas = Canvas(480, 270)
    rng = random.Random(123 if theme_name == "day" else 456 if theme_name == "sunset" else 789)
    clouds = [(35, 32, 1.0), (190, 58, 0.75), (322, 26, 1.1), (438, 74, 0.55), (128, 98, 0.5), (278, 90, 0.45)]
    for base_x, base_y, scale in clouds:
        width = int(34 * scale)
        height = int(10 * scale)
        for y in range(-height, height + 1):
            for x in range(-width, width + 1):
                lobe = False
                for lx, ly, rx, ry in (
                    (0, 0, width, height),
                    (-width * 0.45, 1, width * 0.55, height * 0.8),
                    (width * 0.4, 1, width * 0.5, height * 0.7),
                    (-width * 0.12, -height * 0.55, width * 0.42, height * 0.85),
                    (width * 0.28, -height * 0.35, width * 0.3, height * 0.6),
                ):
                    if ((x - lx) / max(1, rx)) ** 2 + ((y - ly) / max(1, ry)) ** 2 <= 1:
                        lobe = True
                        break
                if not lobe:
                    continue
                color = theme["cloud_shade"] if y > height * 0.25 else theme["cloud"]
                if y > height * 0.55 and (x + base_x) % 2 == 0:
                    color = theme["cloud_shade"]
                world_x = (base_x + x) % 480
                canvas.px(world_x, base_y + y, color)
    return canvas


def make_far(theme_name: str) -> Canvas:
    theme = THEMES[theme_name]
    canvas = Canvas(480, 270)
    horizon = 222
    for x in range(480):
        t = x / 480 * math.tau
        h = (
            42
            + 24 * math.sin(t * 2 + 0.4)
            + 16 * math.sin(t * 5 + 1.3)
            + 9 * abs(math.sin(t * 9 + 0.2))
            + 7 * math.sin(t * 13 + 2.1)
        )
        top = int(horizon - h - 26)
        for y in range(max(0, top), 270):
            depth = y - top
            color = theme["far"] if depth > 5 else theme["far_dark"]
            if depth < 5 and (x + y) % 2 == 0:
                color = theme["far_dark"]
            if depth > 34:
                color = lerp_color(theme["far"], theme["far_dark"], min(1.0, (depth - 34) / 60))
            canvas.px(x, y, color)
        # Snow caps around peaks
        if h > 66:
            snow_depth = int((h - 62) * 0.38) + 2
            for y in range(top, min(top + snow_depth, horizon)):
                if ((x + y) // 3) % 2 == 0:
                    canvas.px(x, y, theme["snow"])
                else:
                    canvas.px(x, y, theme["far"])
        # Subtle rocky ridge lines
        if (x * 3 + int(h)) % 29 == 0:
            for y in range(top + 12, horizon):
                canvas.px(x, y, theme["far_dark"] if (y + x) % 3 else theme["far"])
    return canvas


def draw_tree(canvas: Canvas, x: int, base_y: int, height: int, theme: dict) -> None:
    trunk_w = max(2, height // 9)
    canvas.rect(x - trunk_w // 2, base_y - height // 3, trunk_w, height // 3, theme["trunk"])
    if height >= 26:
        for layer in range(3):
            cy = base_y - height + 5 + layer * (height // 5)
            rw = max(4, 11 - layer * 2)
            rh = max(4, height // 4)
            for yy in range(cy - rh, cy + rh + 1):
                for xx in range(x - rw, x + rw + 1):
                    if ((xx - x) / rw) ** 2 + ((yy - cy) / rh) ** 2 <= 1:
                        col = theme["tree_dark"] if yy > cy + rh // 3 else theme["tree"]
                        if (xx + yy) % 5 == 0 and yy < cy:
                            col = theme["near_hi"]
                        canvas.px(xx, yy, col)


def make_mid(theme_name: str) -> Canvas:
    theme = THEMES[theme_name]
    canvas = Canvas(480, 270)
    for x in range(480):
        t = x / 480 * math.tau
        h = 28 + 13 * math.sin(t * 3 + 0.8) + 8 * math.sin(t * 7 + 2.0) + 3 * math.sin(t * 11)
        top = int(238 - h)
        for y in range(top, 270):
            color = theme["mid"]
            if y - top > 12:
                color = lerp_color(theme["mid"], theme["mid_dark"], min(1.0, (y - top - 12) / 30))
            canvas.px(x, y, color)
        if (x % 3 == 0) and (x // 3) % 2 == 0:
            canvas.px(x, top + 2, theme["near_hi"])
    for x, height in ((36, 34), (88, 28), (142, 38), (214, 30), (278, 36), (352, 29), (414, 35), (462, 26)):
        t = x / 480 * math.tau
        base = int(250 - (28 + 13 * math.sin(t * 3 + 0.8) + 8 * math.sin(t * 7 + 2.0) + 3 * math.sin(t * 11)))
        draw_tree(canvas, x, base + 8, height, theme)
    return canvas


def make_near(theme_name: str) -> Canvas:
    theme = THEMES[theme_name]
    canvas = Canvas(480, 270)
    for x in range(480):
        t = x / 480 * math.tau
        h = 12 + 6 * math.sin(t * 5 + 0.3) + 4 * math.sin(t * 9 + 1.7)
        top = int(258 - h)
        for y in range(top, 270):
            canvas.px(x, y, theme["near"] if y > top + 1 else theme["near_hi"])
    # silhouetted bushes / reeds
    for bx in range(8, 480, 27):
        bw = 11 + (bx // 27) % 5
        for y in range(246, 270):
            for x in range(bx - bw, bx + bw + 1):
                dx = (x - bx) / max(1, bw)
                dy = (y - 252) / 9
                if dx * dx + dy * dy <= 1.0 and x >= 0:
                    canvas.px(x % 480, y, theme["near"])
                    if (x + y) % 7 == 0 and y < 254:
                        canvas.px(x % 480, y, theme["near_hi"])
        for i in range(3):
            canvas.vline((bx + i * 4) % 480, 242 + i * 2, 12, theme["near"])
    return canvas


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    make_player_sheet("small").save(ASSETS / "sprites" / "player_small.png")
    make_player_sheet("big").save(ASSETS / "sprites" / "player_big.png")
    make_player_sheet("fire").save(ASSETS / "sprites" / "player_fire.png")
    make_enemy_sheet().save(ASSETS / "sprites" / "enemies.png")
    make_item_sheet().save(ASSETS / "sprites" / "items.png")
    make_goal_sheet().save(ASSETS / "sprites" / "goal.png")
    make_tileset().save(ASSETS / "tiles" / "tileset.png")
    for theme in THEMES:
        make_sky(theme).save(ASSETS / "backgrounds" / f"{theme}_sky.png")
        make_clouds(theme).save(ASSETS / "backgrounds" / f"{theme}_clouds.png")
        make_far(theme).save(ASSETS / "backgrounds" / f"{theme}_far.png")
        make_mid(theme).save(ASSETS / "backgrounds" / f"{theme}_mid.png")
        make_near(theme).save(ASSETS / "backgrounds" / f"{theme}_near.png")
    print("Generated original pixel art in", ASSETS)


if __name__ == "__main__":
    main()
