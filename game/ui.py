"""Shared look of the menus and the race display: colors, text, and buttons."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import pygame


Color = tuple[int, int, int]

BACKGROUND = (9, 14, 26)
PANEL = (20, 29, 47)
PANEL_ACTIVE = (28, 42, 64)
BORDER = (52, 69, 97)
TEXT = (238, 243, 249)
MUTED = (150, 167, 190)
ACCENT = (84, 226, 186)
ON_ACCENT = (6, 30, 26)
WARNING = (255, 186, 84)
DANGER = (255, 104, 98)

FONT_DIR = Path(__file__).parent / "fonts"


@cache
def font(size: int, bold: bool = False) -> pygame.font.Font:
    # Bundled, so text has the same size on macOS, Windows, and Linux.
    return pygame.font.Font(FONT_DIR / f"Play-{'Bold' if bold else 'Regular'}.ttf", size)


def draw_text(
    surface: pygame.Surface,
    text: str,
    position: tuple[float, float],
    size: int = 16,
    color: Color = TEXT,
    bold: bool = False,
    anchor: str = "topleft",
) -> pygame.Rect:
    image = font(size, bold).render(text, True, color)
    rect = image.get_rect(**{anchor: (round(position[0]), round(position[1]))})
    surface.blit(image, rect)
    return rect


def draw_panel(
    surface: pygame.Surface,
    rect: pygame.Rect,
    fill: Color = PANEL,
    border: Color = BORDER,
    alpha: int = 255,
    width: int = 1,
) -> None:
    panel = pygame.Surface(rect.size, pygame.SRCALPHA)
    area = panel.get_rect()
    pygame.draw.rect(panel, (*fill, alpha), area, border_radius=12)
    pygame.draw.rect(panel, border, area, width=width, border_radius=12)
    surface.blit(panel, rect)


def dim(surface: pygame.Surface, alpha: int) -> None:
    shade = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
    shade.fill((*BACKGROUND, alpha))
    surface.blit(shade, (0, 0))


def format_lap(seconds: float | None) -> str:
    if seconds is None:
        return "--.--"
    minutes, rest = divmod(seconds, 60.0)
    return f"{minutes:.0f}:{rest:05.2f}" if minutes else f"{rest:.2f}"


def format_clock(seconds: float) -> str:
    return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"


@dataclass
class Button:
    rect: pygame.Rect
    label: str
    action: Callable[[], None]
    primary: bool = False

    def draw(self, surface: pygame.Surface, focused: bool) -> None:
        if self.primary:
            fill = ACCENT if focused else (58, 178, 146)
            draw_panel(surface, self.rect, fill, TEXT if focused else fill, width=2)
        else:
            draw_panel(
                surface,
                self.rect,
                PANEL_ACTIVE if focused else PANEL,
                ACCENT if focused else BORDER,
                width=2 if focused else 1,
            )
        color = ON_ACCENT if self.primary else TEXT
        size = 22 if self.primary else 17
        draw_text(surface, self.label, self.rect.center, size, color, True, "center")
