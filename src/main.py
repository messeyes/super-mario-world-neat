from __future__ import annotations

from enum import Enum

import pygame

from audio.audio_manager import AudioManager
from game.config import load_config
from game.environment import Environment, GameState
from game.physics import Action
from visualization.renderer import Renderer


class Screen(Enum):
    MENU = "menu"
    INSTRUCTIONS = "instructions"
    PLAYING = "playing"
    PAUSED = "paused"


MENU_ITEMS = 6
MENU_MUSIC = 2
MENU_SFX = 3
MENU_VOLUME = 4
MENU_QUIT = 5


def main() -> int:
    config = load_config()
    env = Environment(config)
    renderer = Renderer(config)
    audio = AudioManager(config.audio)
    audio.play_music("day")

    screen = Screen.MENU
    menu_selected = 0
    menu_time = 0.0
    accumulator = 0.0
    running = True
    fixed_step = config.physics.fixed_timestep

    def set_music(enabled: bool) -> None:
        if audio.music_enabled != enabled:
            audio.toggle_music()
        if enabled:
            audio.play_music(env.level.theme if screen is Screen.PLAYING else "day")

    def set_sfx(enabled: bool) -> None:
        if audio.sfx_enabled != enabled:
            audio.toggle_sfx()

    def return_to_menu() -> None:
        nonlocal screen, accumulator, menu_time, menu_selected
        screen = Screen.MENU
        menu_selected = 0
        accumulator = 0.0
        env.reset()
        audio.play_music("day")

    def start_adventure() -> None:
        nonlocal screen, accumulator
        env.reset()
        accumulator = 0.0
        screen = Screen.PLAYING
        audio.play_music(env.level.theme)
        audio.play_sfx("menu_confirm")

    while running:
        frame_time = min(renderer.clock.tick(config.window.fps) / 1000.0, 0.25)
        menu_time += frame_time

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                continue
            if event.type != pygame.KEYDOWN:
                continue
            key = event.key

            if screen is Screen.MENU:
                if key in (pygame.K_UP, pygame.K_w):
                    menu_selected = (menu_selected - 1) % MENU_ITEMS
                    audio.play_sfx("menu_move")
                elif key in (pygame.K_DOWN, pygame.K_s):
                    menu_selected = (menu_selected + 1) % MENU_ITEMS
                    audio.play_sfx("menu_move")
                elif key in (pygame.K_LEFT, pygame.K_RIGHT):
                    if menu_selected == MENU_MUSIC:
                        set_music(key == pygame.K_RIGHT)
                        audio.play_sfx("menu_move")
                    elif menu_selected == MENU_SFX:
                        set_sfx(key == pygame.K_RIGHT)
                        audio.play_sfx("menu_move")
                    elif menu_selected == MENU_VOLUME:
                        delta = 0.05 if key == pygame.K_RIGHT else -0.05
                        audio.set_volume(audio.volume + delta)
                        audio.play_sfx("menu_move")
                elif key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                    if menu_selected == 0:
                        start_adventure()
                    elif menu_selected == 1:
                        screen = Screen.INSTRUCTIONS
                        audio.play_sfx("menu_confirm")
                    elif menu_selected == MENU_MUSIC:
                        set_music(not audio.music_enabled)
                        audio.play_sfx("menu_move")
                    elif menu_selected == MENU_SFX:
                        set_sfx(not audio.sfx_enabled)
                        audio.play_sfx("menu_move")
                    elif menu_selected == MENU_VOLUME:
                        next_volume = audio.volume + 0.1
                        audio.set_volume(0.0 if next_volume > 1.0 else next_volume)
                        audio.play_sfx("menu_move")
                    elif menu_selected == MENU_QUIT:
                        running = False
                elif key == pygame.K_ESCAPE:
                    running = False

            elif screen is Screen.INSTRUCTIONS:
                if key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_ESCAPE, pygame.K_BACKSPACE):
                    screen = Screen.MENU
                    audio.play_sfx("menu_back")

            elif screen is Screen.PAUSED:
                if key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_ESCAPE, pygame.K_p):
                    screen = Screen.PLAYING
                    audio.play_sfx("menu_confirm")
                elif key == pygame.K_r:
                    env.restart_level()
                    accumulator = 0.0
                    screen = Screen.PLAYING
                    audio.play_sfx("menu_confirm")
                elif key == pygame.K_m:
                    set_music(not audio.music_enabled)
                    audio.play_sfx("menu_move")
                elif key == pygame.K_s:
                    set_sfx(not audio.sfx_enabled)
                    audio.play_sfx("menu_move")
                elif key in (pygame.K_LEFT, pygame.K_RIGHT):
                    delta = 0.05 if key == pygame.K_RIGHT else -0.05
                    audio.set_volume(audio.volume + delta)
                    audio.play_sfx("menu_move")
                elif key == pygame.K_q:
                    return_to_menu()
                    audio.play_sfx("menu_back")

            elif screen is Screen.PLAYING:
                if key == pygame.K_ESCAPE:
                    if env.state in (GameState.GAME_OVER, GameState.GAME_COMPLETE):
                        return_to_menu()
                        audio.play_sfx("menu_back")
                    elif env.state in (GameState.PLAYING, GameState.DEAD):
                        screen = Screen.PAUSED
                        audio.play_sfx("menu_confirm")
                elif key == pygame.K_r and env.state in (GameState.PLAYING, GameState.DEAD):
                    env.restart_level()
                    accumulator = 0.0
                    audio.play_sfx("menu_confirm")
                elif key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    if env.state is GameState.COMPLETED:
                        env.advance_level()
                        accumulator = 0.0
                        audio.play_music(env.level.theme)
                        audio.play_sfx("menu_confirm")
                    elif env.state in (GameState.GAME_OVER, GameState.GAME_COMPLETE):
                        env.reset()
                        accumulator = 0.0
                        audio.play_music(env.level.theme)
                        audio.play_sfx("menu_confirm")

        if screen is Screen.PLAYING and not running:
            break

        if screen is Screen.PLAYING:
            keys = pygame.key.get_pressed()
            action = Action(
                left=keys[pygame.K_LEFT] or keys[pygame.K_a],
                right=keys[pygame.K_RIGHT] or keys[pygame.K_d],
                jump=keys[pygame.K_SPACE] or keys[pygame.K_UP] or keys[pygame.K_w],
                run=keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT],
                fire=keys[pygame.K_f] or keys[pygame.K_x],
            )
            accumulator += frame_time
            while accumulator >= fixed_step:
                env.step(action)
                accumulator -= fixed_step
            for sound_event in env.drain_events():
                audio.play_sfx(sound_event)
            if env.state in (GameState.GAME_OVER, GameState.GAME_COMPLETE):
                accumulator = 0.0

        if not running:
            break

        if screen is Screen.MENU:
            renderer.draw_menu(
                menu_selected,
                audio.music_enabled,
                audio.sfx_enabled,
                audio.volume,
                menu_time,
            )
        elif screen is Screen.INSTRUCTIONS:
            renderer.draw_instructions(menu_time)
        elif screen is Screen.PAUSED:
            renderer.draw_pause(
                env,
                audio.music_enabled,
                audio.sfx_enabled,
                audio.volume,
            )
        else:
            renderer.draw(env)

    audio.shutdown()
    pygame.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
