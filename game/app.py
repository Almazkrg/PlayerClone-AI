"""The game window: menu, players, race, and session result screens."""

import math
from pathlib import Path
import time

import pygame

from game import ui
from game.ai import LEADERBOARD, POLICY_DIR, REAL_POLICY_DIR, AIDriver, NoRecording, Opponent, best_per_track
from game.ai import load_opponents as read_opponents
from game.data_logger import DataLogger
from game.profiles import MAX_NAME_LENGTH, Player, ProfileStore, Recorded, recorded_totals
from game.render import CAR_COLORS, WORLD_SIZE, build_car, build_world, draw_car
from game.session import CHECKPOINTS, STEP, Controls, RaceSession
from game.track import TRACKS, Track, wrap_angle


WIDTH, HEIGHT = WORLD_SIZE
HUD_HEIGHT = 58
IDLE_PAUSE_SECONDS = 3.0
# After a long hiccup the game slows down instead of jumping ahead.
MAX_CATCH_UP = 0.1

# Physical key positions, so WASD also works with a Russian or Kazakh layout.
LEFT_KEYS = {pygame.KSCAN_A, pygame.KSCAN_LEFT}
RIGHT_KEYS = {pygame.KSCAN_D, pygame.KSCAN_RIGHT}
GAS_KEYS = {pygame.KSCAN_W, pygame.KSCAN_UP}
BRAKE_KEYS = {pygame.KSCAN_S, pygame.KSCAN_DOWN}
CONFIRM_KEYS = {pygame.KSCAN_RETURN, pygame.KSCAN_KP_ENTER, pygame.KSCAN_SPACE}


class View:
    """A screen. Buttons can be used with the mouse or with Tab/arrows and Enter."""

    def __init__(self, app: "App") -> None:
        self.app = app
        self.buttons: list[ui.Button] = []
        self.focus = 0

    def handle(self, event: pygame.event.Event) -> None:
        if event.type == pygame.MOUSEMOTION:
            self.focus = self._button_at(event.pos, self.focus)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            pressed = self._button_at(event.pos, -1)
            if pressed >= 0:
                self.focus = pressed
                self.buttons[pressed].action()
        elif event.type == pygame.KEYDOWN:
            self.key(event.scancode)

    def _button_at(self, position: tuple[int, int], default: int) -> int:
        for index, button in enumerate(self.buttons):
            if button.rect.collidepoint(position):
                return index
        return default

    def key(self, scancode: int) -> None:
        if not self.buttons:
            return
        if scancode in CONFIRM_KEYS:
            self.buttons[self.focus].action()
        elif scancode in (pygame.KSCAN_DOWN, pygame.KSCAN_TAB):
            self.focus = (self.focus + 1) % len(self.buttons)
        elif scancode == pygame.KSCAN_UP:
            self.focus = (self.focus - 1) % len(self.buttons)

    def update(self, seconds: float) -> None:
        pass

    def draw(self, surface: pygame.Surface) -> None:
        raise NotImplementedError

    def draw_buttons(self, surface: pygame.Surface) -> None:
        for index, button in enumerate(self.buttons):
            button.draw(surface, index == self.focus)

    def close(self) -> None:
        """Called when the window closes while this screen is open."""


class MenuView(View):
    def __init__(self, app: "App") -> None:
        super().__init__(app)
        self.totals = recorded_totals(app.data_dir)
        self.cards = [
            pygame.Rect(400 + index * 280, 212, 260, 318) for index in range(len(TRACKS))
        ]
        self.buttons = [
            ui.Button(
                pygame.Rect(60, 566, 880, 66),
                "START RECORDING" if app.player else "CREATE A PLAYER TO START",
                app.start_race if app.player else app.show_players,
                primary=True,
            ),
            ui.Button(
                pygame.Rect(80, 466, 260, 44),
                "Change player" if app.player else "Create player",
                app.show_players,
            ),
        ]
        if app.opponents:
            self.buttons.append(
                ui.Button(pygame.Rect(80, 412, 260, 44), self._rival_label(), self._next_rival)
            )

    def _rival_label(self) -> str:
        rival = self.app.opponent
        return f"Rival:  {rival.label}" if rival else "Rival:  none"

    def _next_rival(self) -> None:
        count = len(self.app.opponents)
        self.app.opponent_index = (self.app.opponent_index + 2) % (count + 1) - 1
        self.buttons[-1].label = self._rival_label()

    def handle(self, event: pygame.event.Event) -> None:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for index, card in enumerate(self.cards):
                if card.collidepoint(event.pos):
                    self.app.track_index = index
        super().handle(event)

    def key(self, scancode: int) -> None:
        if scancode in (pygame.KSCAN_LEFT, pygame.KSCAN_RIGHT):
            step = 1 if scancode == pygame.KSCAN_RIGHT else -1
            self.app.track_index = (self.app.track_index + step) % len(TRACKS)
        elif scancode in (pygame.KSCAN_1, pygame.KSCAN_2):
            self.app.track_index = scancode - pygame.KSCAN_1
        elif scancode == pygame.KSCAN_P:
            self.app.show_players()
        elif scancode == pygame.KSCAN_O and self.app.opponents:
            self._next_rival()
        elif scancode == pygame.KSCAN_ESCAPE:
            self.app.quit()
        else:
            super().key(scancode)

    def recorded(self, track: Track) -> Recorded:
        player = self.app.player
        key = (player.player_id if player else "", track.track_id)
        return self.totals.get(key, Recorded())

    def draw(self, surface: pygame.Surface) -> None:
        app = self.app
        surface.blit(app.worlds[app.track_index], (0, 0))
        ui.dim(surface, 232)
        title = ui.draw_text(surface, "PLAYERCLONE", (60, 52), 58, bold=True)
        ui.draw_text(surface, "AI", (title.right + 16, 52), 58, ui.ACCENT, True)
        ui.draw_text(
            surface, "BEHAVIOUR INTELLIGENCE  ·  RACING SIMULATION", (62, 124), 17, ui.MUTED
        )

        ui.draw_text(surface, "PLAYER", (60, 184), 14, ui.ACCENT, True)
        ui.draw_panel(surface, pygame.Rect(60, 212, 300, 318), alpha=235)
        self._draw_player(surface)

        ui.draw_text(surface, "TRACK", (400, 184), 14, ui.ACCENT, True)
        for index, (track, card) in enumerate(zip(TRACKS, self.cards)):
            self._draw_track(surface, index, track, card)

        self.draw_buttons(surface)
        ui.draw_text(
            surface,
            "LEFT / RIGHT  track      ENTER  start      P  players"
            + ("      O  rival" if self.app.opponents else "")
            + "      ESC  quit",
            (WIDTH / 2, 672),
            15,
            ui.MUTED,
            anchor="center",
        )

    def _draw_player(self, surface: pygame.Surface) -> None:
        player = self.app.player
        if player is None:
            ui.draw_text(surface, "No player selected", (80, 236), 22, bold=True)
            ui.draw_text(surface, "Every recording belongs to a", (80, 280), 16, ui.MUTED)
            ui.draw_text(surface, "player. Create one to start.", (80, 304), 16, ui.MUTED)
            return
        car = self.app.car_sprite(player)
        surface.blit(car, car.get_rect(midright=(340, 258)))
        ui.draw_text(surface, player.name, (80, 232), 22, bold=True)
        ui.draw_text(surface, player.player_id, (80, 264), 14, ui.MUTED)
        records = [self.recorded(track) for track in TRACKS]
        rows = (
            ("Recorded", format_minutes(sum(r.seconds for r in records))),
            ("Sessions", str(sum(r.sessions for r in records))),
        )
        for row, (label, value) in enumerate(rows):
            y = 326 + row * 46
            ui.draw_text(surface, label, (80, y), 17, ui.MUTED)
            ui.draw_text(surface, value, (340, y), 20, bold=True, anchor="topright")

    def _draw_track(
        self, surface: pygame.Surface, index: int, track: Track, card: pygame.Rect
    ) -> None:
        selected = index == self.app.track_index
        ui.draw_panel(
            surface,
            card,
            ui.PANEL_ACTIVE if selected else ui.PANEL,
            ui.ACCENT if selected else ui.BORDER,
            235,
            2 if selected else 1,
        )
        preview = self.app.previews[index]
        surface.blit(preview, preview.get_rect(midtop=(card.centerx, card.top + 12)))
        ui.draw_text(surface, track.name, (card.left + 16, card.top + 196), 19, bold=True)
        player = self.app.player
        recorded = self.recorded(track)
        rows = (
            ("Recorded", format_minutes(recorded.seconds)),
            ("Best lap", ui.format_lap(player.best_laps.get(track.track_id) if player else None)),
        )
        for row, (label, value) in enumerate(rows):
            y = card.top + 236 + row * 32
            ui.draw_text(surface, label, (card.left + 16, y), 16, ui.MUTED)
            ui.draw_text(
                surface, value, (card.right - 16, y), 17, bold=True, anchor="topright"
            )


class PlayersView(View):
    ROWS = 7

    def __init__(self, app: "App") -> None:
        super().__init__(app)
        self.typing = not app.profiles.players
        self.name = ""
        self.error = ""
        self.top = 0
        # The key press that opened this screen must not be typed into the field.
        self._ignore_text = True
        self._build()
        if app.player:
            self.focus = app.profiles.players.index(app.player)
        self._show_focus()

    def _build(self) -> None:
        self.buttons = [
            ui.Button(pygame.Rect(0, 0, 0, 0), player.name, lambda p=player: self._select(p))
            for player in self.app.profiles.players
        ]
        self.buttons.append(
            ui.Button(pygame.Rect(0, 0, 0, 0), "+  New player", self._start_typing)
        )

    def _show_focus(self) -> None:
        """Scroll so that the focused row is visible, and place the rows."""
        self.top = min(self.top, self.focus)
        self.top = max(self.top, self.focus - self.ROWS + 1)
        for index, button in enumerate(self.buttons):
            visible = self.top <= index < self.top + self.ROWS
            y = 176 + (index - self.top) * 66
            button.rect = pygame.Rect(200, y if visible else -100, 600, 56)

    def _select(self, player: Player) -> None:
        self.app.player = player
        self.app.show_menu()

    def _start_typing(self) -> None:
        self.typing = True
        self.name = ""
        self.error = ""
        self._ignore_text = True

    def handle(self, event: pygame.event.Event) -> None:
        if not self.typing:
            if event.type == pygame.MOUSEWHEEL:
                self.focus = max(0, min(len(self.buttons) - 1, self.focus - event.y))
            super().handle(event)
            self._show_focus()
        elif event.type == pygame.TEXTINPUT and not self._ignore_text:
            self.name = (self.name + event.text)[:MAX_NAME_LENGTH]
            self.error = ""
        elif event.type == pygame.KEYDOWN:
            self._typing_key(event.scancode)

    def update(self, seconds: float) -> None:
        self._ignore_text = False

    def _typing_key(self, scancode: int) -> None:
        if scancode == pygame.KSCAN_BACKSPACE:
            self.name = self.name[:-1]
            self.error = ""
        elif scancode in (pygame.KSCAN_RETURN, pygame.KSCAN_KP_ENTER):
            try:
                self._select(self.app.profiles.add(self.name))
            except ValueError as error:
                self.error = str(error)
        elif scancode == pygame.KSCAN_ESCAPE:
            if self.app.profiles.players:
                self.typing = False
            else:
                self.app.show_menu()

    def key(self, scancode: int) -> None:
        if scancode == pygame.KSCAN_ESCAPE:
            self.app.show_menu()
        else:
            super().key(scancode)

    def draw(self, surface: pygame.Surface) -> None:
        surface.blit(self.app.worlds[self.app.track_index], (0, 0))
        ui.dim(surface, 236)
        ui.draw_text(surface, "WHO IS DRIVING?", (WIDTH / 2, 74), 40, bold=True, anchor="midtop")
        if self.typing:
            self._draw_name_field(surface)
            return
        for index, button in enumerate(self.buttons[self.top : self.top + self.ROWS], self.top):
            button.draw(surface, index == self.focus)
            if index < len(self.app.profiles.players):
                car = self.app.car_sprite(self.app.profiles.players[index])
                surface.blit(car, car.get_rect(midleft=(222, button.rect.centery)))
        hidden = len(self.buttons) - self.ROWS
        more = f"      {len(self.app.profiles.players)} players, scroll for more" if hidden > 0 else ""
        ui.draw_text(
            surface,
            f"UP / DOWN  choose      ENTER  select      ESC  back{more}",
            (WIDTH / 2, 672),
            15,
            ui.MUTED,
            anchor="center",
        )

    def _draw_name_field(self, surface: pygame.Surface) -> None:
        ui.draw_text(
            surface,
            "Use the same name every time, so all your recordings stay together.",
            (WIDTH / 2, 226),
            17,
            ui.MUTED,
            anchor="center",
        )
        field = pygame.Rect(250, 268, 500, 72)
        ui.draw_panel(surface, field, ui.PANEL_ACTIVE, ui.DANGER if self.error else ui.ACCENT, width=2)
        typed = ui.draw_text(
            surface, self.name, (field.left + 24, field.centery), 28, bold=True, anchor="midleft"
        )
        if not self.name:
            ui.draw_text(
                surface, "Player name", (field.left + 34, field.centery), 26, ui.BORDER, anchor="midleft"
            )
        if time.monotonic() % 1.0 < 0.55:
            x = typed.right + 4 if self.name else field.left + 24
            pygame.draw.line(surface, ui.ACCENT, (x, field.top + 18), (x, field.bottom - 18), 2)
        if self.error:
            ui.draw_text(surface, self.error, (WIDTH / 2, 368), 17, ui.DANGER, anchor="center")
        ui.draw_text(
            surface, "ENTER  save      ESC  back", (WIDTH / 2, 672), 15, ui.MUTED, anchor="center"
        )


class RaceView(View):
    def __init__(self, app: "App", player: Player, track: Track) -> None:
        super().__init__(app)
        self.player = player
        self.track = track
        self.world = app.worlds[TRACKS.index(track)]
        self.sprite = app.car_sprite(player)
        self.session = RaceSession(track, DataLogger(player.player_id, app.data_dir))
        self.rival_model = app.opponent
        if self.rival_model and self.rival_model.per_track is not None:
            # "Best AI" races with this track's fastest policy.
            self.rival_model = self.rival_model.per_track.get(track.track_id)
        self._new_rival()
        self.held: set[int] = set()
        self.paused = False
        self.pause_reason = ""
        self.message = ""
        self.message_until = 0.0
        self._behind = 0.0
        self._last_pose = self._pose()
        center = WIDTH // 2 - 160
        self.buttons = [
            ui.Button(pygame.Rect(center, 318, 320, 54), "Continue", self._resume, primary=True),
            ui.Button(pygame.Rect(center, 384, 320, 48), "Back to the start line", self._restart),
            ui.Button(pygame.Rect(center, 442, 320, 48), "Finish and save", self.finish),
        ]

    def _pose(self, session: RaceSession | None = None) -> tuple[float, float, float]:
        car = (session or self.session).car
        return car.x, car.y, car.heading

    def _new_rival(self) -> None:
        """An AI car that drives the same track at the same time. It records nothing."""
        self.rival = None
        if self.rival_model:
            self.rival = RaceSession(self.track, NoRecording())
            self.rival_driver = AIDriver(self.rival_model)
            self._rival_last = self._pose(self.rival)

    def _pause(self, reason: str = "") -> None:
        self.paused = True
        self.pause_reason = reason
        self.focus = 0

    def _resume(self) -> None:
        self.paused = False
        self.session.idle_steps = 0
        self._behind = 0.0

    def _restart(self) -> None:
        self.session.reset()
        self._new_rival()
        self._last_pose = self._pose()
        self.message = ""
        self._resume()

    def finish(self) -> None:
        self.session.logger.close()
        if self.session.samples:
            self.app.show_result(self.session, self.rival, self.rival_model.label if self.rival_model else "")
        else:
            self.app.show_menu()

    def close(self) -> None:
        self.session.logger.close()

    def handle(self, event: pygame.event.Event) -> None:
        if event.type == pygame.WINDOWFOCUSLOST:
            self.held.clear()
            if self.session.started and not self.paused:
                self._pause("The game window lost focus.")
            return
        if event.type == pygame.KEYDOWN:
            self.held.add(event.scancode)
        elif event.type == pygame.KEYUP:
            self.held.discard(event.scancode)
        if self.paused:
            super().handle(event)
        elif event.type == pygame.KEYDOWN:
            if event.scancode == pygame.KSCAN_R:
                self._restart()
            elif event.scancode in (pygame.KSCAN_ESCAPE, pygame.KSCAN_P):
                self._pause()

    def key(self, scancode: int) -> None:
        if scancode in (pygame.KSCAN_ESCAPE, pygame.KSCAN_P):
            self._resume()
        elif scancode == pygame.KSCAN_R:
            self._restart()
        else:
            super().key(scancode)

    def controls(self) -> Controls:
        held = self.held
        gas, brake = bool(held & GAS_KEYS), bool(held & BRAKE_KEYS)
        return Controls(
            steering=bool(held & RIGHT_KEYS) - bool(held & LEFT_KEYS),
            throttle=1 if gas else -1 if brake else 0,
        )

    def update(self, seconds: float) -> None:
        if self.paused:
            return
        self._behind = min(self._behind + seconds, MAX_CATCH_UP)
        while self._behind >= STEP:
            self._behind -= STEP
            self._last_pose = self._pose()
            if self.session.advance(self.controls()):
                self._lap_completed(self.session.lap_times[-1])
            # The rival starts with the player, so both lap clocks start together.
            if self.rival and self.session.started:
                self._rival_last = self._pose(self.rival)
                self.rival.advance(self.rival_driver.controls(self.rival))
        if self.session.idle_seconds >= IDLE_PAUSE_SECONDS:
            self._pause("Nothing is recorded while the car is parked.")

    def _lap_completed(self, seconds: float) -> None:
        best = self.app.profiles.record_lap(self.player, self.track.track_id, seconds)
        self.message = f"LAP  {ui.format_lap(seconds)}" + ("   PERSONAL BEST" if best else "")
        self.message_until = time.monotonic() + 2.5

    def draw(self, surface: pygame.Surface) -> None:
        surface.blit(self.world, (0, 0))
        # Blend the last two physics steps, so motion is smooth at any frame rate.
        blend = self._behind / STEP
        if self.rival:
            x, y, heading = self._rival_last
            now_x, now_y, now_heading = self._pose(self.rival)
            rival_x, rival_y = x + (now_x - x) * blend, y + (now_y - y) * blend
            draw_car(
                surface,
                self.app.rival_sprite,
                rival_x,
                rival_y,
                heading + wrap_angle(now_heading - heading) * blend,
                alpha=190,
            )
            ui.draw_text(
                surface, f"AI {self.rival_model.label}", (rival_x, rival_y - 26), 12, ui.TEXT, True, "center"
            )
        x, y, heading = self._last_pose
        now_x, now_y, now_heading = self._pose()
        draw_car(
            surface,
            self.sprite,
            x + (now_x - x) * blend,
            y + (now_y - y) * blend,
            heading + wrap_angle(now_heading - heading) * blend,
        )
        if self.session.in_contact:
            pygame.draw.rect(surface, ui.DANGER, surface.get_rect(), 6)
        self._draw_hud(surface)
        if self.rival:
            self._draw_rival(surface)
        self._draw_banner(surface)
        if self.paused:
            self._draw_pause(surface)

    def _draw_hud(self, surface: pygame.Surface) -> None:
        session = self.session
        bar = pygame.Surface((WIDTH, HUD_HEIGHT), pygame.SRCALPHA)
        bar.fill((*ui.BACKGROUND, 238))
        surface.blit(bar, (0, 0))
        recording = session.started and not self.paused
        pygame.draw.circle(surface, ui.DANGER if recording else ui.MUTED, (26, 20), 6)
        ui.draw_text(
            surface,
            f"REC  {ui.format_clock(session.recorded_seconds)}",
            (40, 20),
            16,
            bold=True,
            anchor="midleft",
        )
        ui.draw_text(
            surface, f"{self.player.name}  ·  {self.track.name}", (20, 42), 14, ui.MUTED, anchor="midleft"
        )
        last = session.lap_times[-1] if session.lap_times else None
        values = (
            ("LAPS DONE", str(len(session.lap_times)), ui.TEXT),
            ("LAP TIME", ui.format_lap(session.lap_time), ui.ACCENT),
            ("LAST", ui.format_lap(last), ui.TEXT),
            ("BEST", ui.format_lap(session.best_lap), ui.TEXT),
            ("WALL HITS", str(session.collisions), ui.TEXT),
            ("SPEED", f"{abs(session.car.speed):.0f}", ui.TEXT),
        )
        for index, (label, value, color) in enumerate(values):
            x = 420 + index * 104
            ui.draw_text(surface, label, (x, 16), 12, ui.MUTED, True, "center")
            ui.draw_text(surface, value, (x, 38), 21, color, True, "center")

        gap = 4
        width = (WIDTH - gap * (CHECKPOINTS - 1)) / CHECKPOINTS
        for index in range(CHECKPOINTS):
            passed = index < session.laps.checkpoints_passed
            color = ui.ACCENT if passed else ui.BORDER
            pygame.draw.rect(
                surface, color, (round(index * (width + gap)), HUD_HEIGHT, round(width), 5)
            )

    def _draw_rival(self, surface: pygame.Surface) -> None:
        rival = self.rival
        text = (
            f"VS  AI {self.rival_model.label}     LAPS {len(rival.lap_times)}"
            f"     BEST {ui.format_lap(rival.best_lap)}"
            + (f"     RESPAWNS {self.rival_driver.respawns}" if self.rival_driver.respawns else "")
        )
        rect = pygame.Rect(12, HUD_HEIGHT + 14, ui.font(14, True).size(text)[0] + 28, 30)
        ui.draw_panel(surface, rect, ui.BACKGROUND, ui.WARNING, 225)
        ui.draw_text(surface, text, rect.center, 14, ui.WARNING, True, "center")

    def _draw_banner(self, surface: pygame.Surface) -> None:
        """Key help or a message, below the road so that it never hides the car."""
        session = self.session
        road = self.track.locate(session.car.x, session.car.y)
        facing_back = math.cos(session.car.heading - road.heading) < -0.3
        center = (WIDTH // 2, HEIGHT - 26)
        if not session.started:
            text, color = "PRESS  W  OR  UP  TO START RECORDING", ui.ACCENT
        elif facing_back and session.car.speed > 40.0:
            text, color = "WRONG WAY", ui.WARNING
        elif time.monotonic() < self.message_until and self.message:
            text, color = self.message, ui.ACCENT
        else:
            text = "W A S D  or arrows  drive        R  back to start line        ESC  pause / finish"
            ui.draw_text(surface, text, center, 15, (92, 66, 30), True, "center")
            return
        rect = pygame.Rect(0, 0, ui.font(20, True).size(text)[0] + 56, 42)
        rect.center = center
        ui.draw_panel(surface, rect, ui.BACKGROUND, color, 235, 2)
        ui.draw_text(surface, text, rect.center, 20, color, True, "center")

    def _draw_pause(self, surface: pygame.Surface) -> None:
        ui.dim(surface, 170)
        ui.draw_panel(surface, pygame.Rect(WIDTH // 2 - 230, 200, 460, 320))
        ui.draw_text(surface, "PAUSED", (WIDTH / 2, 240), 32, bold=True, anchor="center")
        ui.draw_text(
            surface,
            self.pause_reason or "Recording is on hold.",
            (WIDTH / 2, 280),
            16,
            ui.MUTED,
            anchor="center",
        )
        self.draw_buttons(surface)


class ResultView(View):
    def __init__(
        self, app: "App", session: RaceSession, rival: RaceSession | None = None, rival_name: str = ""
    ) -> None:
        super().__init__(app)
        self.session = session
        self.rival = rival
        self.rival_name = rival_name
        self.buttons = [
            ui.Button(pygame.Rect(230, 520, 260, 58), "Drive again", app.start_race, primary=True),
            ui.Button(pygame.Rect(510, 520, 260, 58), "Menu", app.show_menu),
        ]

    def key(self, scancode: int) -> None:
        if scancode == pygame.KSCAN_ESCAPE:
            self.app.show_menu()
        elif scancode in (pygame.KSCAN_LEFT, pygame.KSCAN_RIGHT):
            self.focus = 1 - self.focus
        else:
            super().key(scancode)

    def draw(self, surface: pygame.Surface) -> None:
        session = self.session
        surface.blit(self.app.worlds[self.app.track_index], (0, 0))
        ui.dim(surface, 232)
        ui.draw_text(surface, "SESSION SAVED", (WIDTH / 2, 100), 42, bold=True, anchor="midtop")
        name = self.app.player.name if self.app.player else session.logger.player_id
        ui.draw_text(
            surface, f"{name}  ·  {session.track.name}", (WIDTH / 2, 166), 18, ui.MUTED, anchor="midtop"
        )
        if self.rival:
            yours, theirs = len(session.lap_times), len(self.rival.lap_times)
            verdict = "YOU WIN" if yours > theirs else "AI WINS" if theirs > yours else "DRAW"
            ui.draw_text(
                surface,
                f"{verdict}   ·   you {yours} laps, best {ui.format_lap(session.best_lap)}"
                f"   ·   AI {self.rival_name} {theirs} laps, best {ui.format_lap(self.rival.best_lap)}",
                (WIDTH / 2, 202),
                17,
                ui.WARNING,
                True,
                "midtop",
            )
        values = (
            ("RECORDED", ui.format_clock(session.recorded_seconds)),
            ("LAPS", str(len(session.lap_times))),
            ("BEST LAP", ui.format_lap(session.best_lap)),
            ("WALL HITS", str(session.collisions)),
        )
        for index, (label, value) in enumerate(values):
            card = pygame.Rect(110 + index * 200, 240, 180, 130)
            ui.draw_panel(surface, card, alpha=235)
            ui.draw_text(surface, label, (card.centerx, card.top + 34), 14, ui.MUTED, True, "center")
            ui.draw_text(surface, value, (card.centerx, card.top + 80), 34, bold=True, anchor="center")
        ui.draw_text(
            surface, f"{session.samples} rows saved to", (WIDTH / 2, 416), 16, ui.MUTED, anchor="center"
        )
        ui.draw_text(surface, session.logger.path.name, (WIDTH / 2, 442), 16, anchor="center")
        self.draw_buttons(surface)


def load_opponents(
    folder: Path, leaderboard: Path = LEADERBOARD, real_folder: Path | None = REAL_POLICY_DIR
) -> list[Opponent]:
    """The ML pipeline's policies: "Best AI", then those learned from people, then synthetic.

    Without them, or without the ML packages, there are no rivals.
    """
    opponents: list[Opponent] = []
    try:
        if real_folder and (real_folder / "metrics.json").exists():
            # General before personalised, forests before MLPs: in 60 s test drives on the
            # first human recordings, that is roughly how often they kept going.
            real = read_opponents(real_folder, "real")
            opponents += sorted(real, key=lambda o: (o.profile is not None, o.model.endswith("mlp")))
        if (folder / "metrics.json").exists():
            synthetic = read_opponents(folder)
            best = best_per_track(synthetic, leaderboard) if leaderboard.exists() else None
            opponents = ([best] if best else []) + opponents + synthetic
    except Exception as error:  # Missing ML packages, or policies from another version.
        print(f"No AI rivals: {error}")
        return []
    return opponents


def format_minutes(seconds: float) -> str:
    return f"{seconds / 60.0:.1f} min"


class App:
    def __init__(
        self,
        data_dir: Path,
        profiles: ProfileStore,
        player: Player | None = None,
        model_dir: Path = POLICY_DIR,
        leaderboard: Path = LEADERBOARD,
        real_model_dir: Path | None = REAL_POLICY_DIR,
    ) -> None:
        self.data_dir = data_dir
        self.opponents = load_opponents(model_dir, leaderboard, real_model_dir)
        self.opponent_index = -1
        self.profiles = profiles
        self.player = player
        self.track_index = 0
        self.running = True
        # SCALED keeps the 1000x720 picture sharp and in proportion at any window size.
        self.surface = pygame.display.set_mode(WORLD_SIZE, pygame.SCALED | pygame.RESIZABLE)
        pygame.display.set_caption("PlayerClone AI")
        self.worlds = [build_world(track) for track in TRACKS]
        self.previews = [pygame.transform.smoothscale(world, (236, 170)) for world in self.worlds]
        self._sprites: dict[int, pygame.Surface] = {}
        self.rival_sprite = build_car((236, 236, 236))
        self.view: View = MenuView(self)

    def car_sprite(self, player: Player) -> pygame.Surface:
        color = self.profiles.players.index(player) % len(CAR_COLORS)
        if color not in self._sprites:
            self._sprites[color] = build_car(CAR_COLORS[color])
        return self._sprites[color]

    def show_menu(self) -> None:
        self.view = MenuView(self)

    def show_players(self) -> None:
        self.view = PlayersView(self)

    def start_race(self) -> None:
        if self.player:
            self.view = RaceView(self, self.player, TRACKS[self.track_index])

    @property
    def opponent(self) -> Opponent | None:
        return self.opponents[self.opponent_index] if self.opponent_index >= 0 else None

    def show_result(
        self, session: RaceSession, rival: RaceSession | None = None, rival_name: str = ""
    ) -> None:
        self.view = ResultView(self, session, rival, rival_name)

    def quit(self) -> None:
        self.running = False

    def frame(self, seconds: float) -> None:
        """Process input, move the game on by `seconds`, and draw."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.quit()
            else:
                self.view.handle(event)
        self.view.update(seconds)
        self.view.draw(self.surface)
        pygame.display.flip()

    def run(self) -> None:
        clock = pygame.time.Clock()
        before = time.perf_counter()
        try:
            while self.running:
                clock.tick(60)
                now = time.perf_counter()
                self.frame(now - before)
                before = now
        finally:
            self.view.close()
