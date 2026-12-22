import pygame

from visualization.pixel_font import PixelFont


def test_pixel_font_renders_text_surface_from_glyph_pixels():
    font = PixelFont(scale=2)
    surface = font.render("SCORE 120", (255, 255, 255))

    assert surface.get_width() == font.width("SCORE 120")
    assert surface.get_height() == 7 * 2
    assert surface.get_at((0, 0)).a == 0
    assert surface.get_flags() & pygame.SRCALPHA
    opaque = sum(
        1
        for x in range(surface.get_width())
        for y in range(surface.get_height())
        if surface.get_at((x, y)).a > 0
    )
    assert opaque > 0


def test_pixel_font_scales_glyphs_and_handles_unknown_characters():
    font = PixelFont(scale=2)

    small = font.render("A", (255, 0, 0), scale=1)
    large = font.render("A", (255, 0, 0), scale=3)

    assert large.get_width() == small.get_width() * 3
    assert large.get_height() == small.get_height() * 3
    assert font.width("") == 0
    assert font.render("\u2603", (255, 255, 255)).get_width() > 0
