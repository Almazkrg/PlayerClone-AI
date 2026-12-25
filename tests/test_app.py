import os
from pathlib import Path
import tempfile
import unittest
import warnings

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

from game.app import App, MenuView, PlayersView, RaceView, ResultView
from game.data_logger import DataLogger
from game.profiles import ProfileStore, player_id_from_name, recorded_totals
from game.render import build_world
from game.track import TRACKS


class ProfileTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.path = self.folder / "profiles.json"

    def test_spellings_of_a_name_share_one_id(self) -> None:
        self.assertEqual(player_id_from_name(" Almaz "), "almaz")
        self.assertEqual(player_id_from_name("Player 01"), "player_01")
        self.assertEqual(player_id_from_name("player_01"), "player_01")
        self.assertEqual(player_id_from_name("Әсем Қ."), "әсем_қ")

    def test_duplicate_empty_and_long_names_are_refused(self) -> None:
        store = ProfileStore(self.path)
        store.add("Almaz")
        for name in ("almaz", "  ", "!!!", "x" * 40):
            with self.assertRaises(ValueError):
                store.add(name)
        self.assertEqual(len(store.players), 1)

    def test_profiles_and_best_laps_are_saved(self) -> None:
        store = ProfileStore(self.path)
        player = store.add("Әсем")
        self.assertTrue(store.record_lap(player, "kart_01", 12.0))
        self.assertFalse(store.record_lap(player, "kart_01", 13.0))
        self.assertTrue(store.record_lap(player, "kart_01", 11.0))

        self.assertEqual(ProfileStore(self.path).players, [player])
        self.assertEqual(player.best_laps, {"kart_01": 11.0})

    def test_damaged_file_is_kept_aside(self) -> None:
        self.path.write_text("{broken", encoding="utf-8")
        self.assertEqual(ProfileStore(self.path).players, [])
        self.assertTrue(self.path.with_suffix(".broken.json").exists())

    def test_totals_come_from_the_files(self) -> None:
        for _ in range(2):
            with DataLogger("almaz", self.folder) as logger:
                for _ in range(40):
                    logger.log({"track_id": "kart_01", "timestamp": 0.0})
        (self.folder / "empty.csv").write_text("player_id,track_id\n", encoding="utf-8")

        totals = recorded_totals(self.folder)
        self.assertEqual(list(totals), [("almaz", "kart_01")])
        self.assertEqual(totals["almaz", "kart_01"].sessions, 2)
        self.assertAlmostEqual(totals["almaz", "kart_01"].seconds, 4.0)


class RenderTests(unittest.TestCase):
    def test_drawn_road_matches_the_drivable_road(self) -> None:
        pygame.display.init()
        for track in TRACKS:
            world = build_world(track)
            for x in range(5, 1000, 9):
                for y in range(5, 720, 9):
                    red, green, blue, _ = world.get_at((x, y))
                    road = track.locate(x + 0.5, y + 0.5)
                    is_sand_or_grass = max(red, green) > 170 and blue < 135
                    if track.contains(x + 0.5, y + 0.5):
                        self.assertFalse(is_sand_or_grass, (track.track_id, x, y))
                    elif abs(road.offset) > track.half_width + 6.0:
                        asphalt = max(red, green, blue) < 90
                        self.assertFalse(asphalt, (track.track_id, x, y))


class AppTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        pygame.init()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.app = App(self.folder / "csv", ProfileStore(self.folder / "profiles.json"))
        pygame.event.clear()

    def press(self, scancode: int, text: str = "", hold: bool = False) -> None:
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, scancode=scancode))
        if text:
            pygame.event.post(pygame.event.Event(pygame.TEXTINPUT, text=text))
        if not hold:
            pygame.event.post(pygame.event.Event(pygame.KEYUP, scancode=scancode))
        self.app.frame(0.0)

    def type(self, text: str) -> None:
        pygame.event.post(pygame.event.Event(pygame.TEXTINPUT, text=text))
        self.app.frame(0.0)

    def csv_files(self) -> list[Path]:
        return list((self.folder / "csv").glob("*.csv"))

    def start_race(self) -> RaceView:
        if not self.app.player:
            self.app.player = self.app.profiles.add("Almaz")
        self.app.start_race()
        assert isinstance(self.app.view, RaceView)
        return self.app.view

    def test_create_player_drive_and_save(self) -> None:
        self.press(pygame.KSCAN_P, "p")
        self.assertIsInstance(self.app.view, PlayersView)
        self.type("Алмаз")
        self.press(pygame.KSCAN_RETURN)
        self.assertEqual(self.app.player.player_id, "алмаз")

        self.press(pygame.KSCAN_2)
        self.press(pygame.KSCAN_RETURN)
        self.assertIsInstance(self.app.view, RaceView)
        self.press(pygame.KSCAN_W, hold=True)
        for _ in range(60):
            self.app.frame(1 / 60)
        self.press(pygame.KSCAN_ESCAPE)
        self.assertTrue(self.app.view.paused)
        self.press(pygame.KSCAN_DOWN)
        self.press(pygame.KSCAN_DOWN)
        self.press(pygame.KSCAN_RETURN)

        self.assertIsInstance(self.app.view, ResultView)
        self.assertEqual(len(self.csv_files()), 1)
        self.press(pygame.KSCAN_ESCAPE)
        self.assertIsInstance(self.app.view, MenuView)
        self.assertEqual(self.app.view.recorded(TRACKS[1]).sessions, 1)

    def test_recording_does_not_depend_on_the_frame_rate(self) -> None:
        counts = []
        for frame_rate in (24, 60, 144):
            view = self.start_race()
            self.press(pygame.KSCAN_W, hold=True)
            for _ in range(frame_rate * 2):
                self.app.frame(1 / frame_rate)
            counts.append(view.session.samples)
        self.assertLessEqual(max(counts) - min(counts), 1)
        self.assertAlmostEqual(counts[1], 40, delta=1)

    def test_nothing_is_recorded_while_paused(self) -> None:
        view = self.start_race()
        self.press(pygame.KSCAN_W, hold=True)
        for _ in range(30):
            self.app.frame(1 / 60)
        pygame.event.post(pygame.event.Event(pygame.WINDOWFOCUSLOST))
        self.app.frame(0.0)
        self.assertTrue(view.paused)
        samples = view.session.samples
        for _ in range(30):
            self.app.frame(1 / 60)
        self.assertEqual(view.session.samples, samples)

    def test_parked_car_pauses_the_recording(self) -> None:
        view = self.start_race()
        self.press(pygame.KSCAN_W, hold=True)
        self.app.frame(1 / 30)
        pygame.event.post(pygame.event.Event(pygame.KEYUP, scancode=pygame.KSCAN_W))
        for _ in range(60 * 5):
            self.app.frame(1 / 60)
        self.assertTrue(view.paused)
        self.assertLess(view.session.recorded_seconds, 4.0)

    def test_leaving_without_driving_saves_nothing(self) -> None:
        view = self.start_race()
        view.finish()
        self.assertIsInstance(self.app.view, MenuView)
        self.assertEqual(self.csv_files(), [])

    def test_many_players_scroll(self) -> None:
        for number in range(12):
            self.app.profiles.add(f"Player {number}")
        self.app.show_players()
        for _ in range(12):
            self.press(pygame.KSCAN_DOWN)
        view = self.app.view
        self.assertEqual(view.focus, 12)
        self.assertGreater(view.buttons[12].rect.top, 0)
        self.assertLess(view.buttons[12].rect.bottom, 660)


class HumanVsAITests(AppTests):
    def setUp(self) -> None:
        try:
            import joblib
            from sklearn.dummy import DummyClassifier
        except ImportError:
            self.skipTest("the ML packages are not installed")
        import json

        super().setUp()
        policies = self.folder / "policies"
        policies.mkdir()
        # The pipeline's bundle format: label 5 is steering 0, throttle +1.
        pipeline = DummyClassifier(strategy="constant", constant=5).fit([[0.0, 0.0]] * 2, [5, 4])
        bundle = {
            "personalized": True,
            "state_fields": ["speed"],
            "profiles": {"fields": ["calm"], "unknown": [0.0], "players": {"tester": [1.0]}},
            "pipeline": pipeline,
        }
        joblib.dump(bundle, policies / "personalized_rf.joblib")
        (policies / "metrics.json").write_text(json.dumps({"validation": {"personalized_rf": 1.0}}))
        self.policies = policies
        self.app = App(
            self.folder / "csv", ProfileStore(self.folder / "p2.json"),
            model_dir=policies, leaderboard=self.folder / "none.csv", real_model_dir=None,
        )

    def test_race_against_an_ai_driver(self) -> None:
        self.app.player = self.app.profiles.add("Almaz")
        self.app.show_menu()
        self.press(pygame.KSCAN_O)
        self.assertEqual(self.app.opponent.label, "RF tester")
        self.press(pygame.KSCAN_RETURN)
        view = self.app.view
        self.assertIsNotNone(view.rival)
        self.app.frame(1 / 60)
        self.assertFalse(view.rival.started)  # The rival waits for the player.
        self.press(pygame.KSCAN_W, hold=True)
        for _ in range(120):
            self.app.frame(1 / 60)
        self.assertTrue(view.rival.started)
        self.assertGreater(view.rival.car.speed, 0.0)
        view.finish()
        self.assertIsInstance(self.app.view, ResultView)
        self.assertEqual(len(self.csv_files()), 1)  # Only the person is recorded.

    def test_best_ai_takes_the_fastest_policy_on_each_track(self) -> None:
        board = self.folder / "leaderboard.csv"
        board.write_text(
            "model,profile,track,laps,completed,seconds\n"
            "personalized_rf,tester,kart_01,1,True,9.5\n"
            "personalized_rf,tester,oval_02,0,False,30.0\n"
        )
        app = App(
            self.folder / "csv", self.app.profiles,
            model_dir=self.policies, leaderboard=board, real_model_dir=None,
        )
        app.player = app.profiles.add("Almaz")
        self.assertEqual([o.label for o in app.opponents], ["Best AI", "RF tester"])
        app.opponent_index = 0
        app.track_index = 0  # kart_01: the tester's policy is the fastest.
        app.start_race()
        self.assertEqual(app.view.rival_model.label, "RF tester")
        self.assertIsNotNone(app.view.rival)
        app.track_index = 1  # oval_02: no policy finished, so there is no rival.
        app.start_race()
        self.assertIsNone(app.view.rival)

    def test_policies_learned_from_people_come_before_synthetic_ones(self) -> None:
        app = App(
            self.folder / "csv", self.app.profiles,
            model_dir=self.policies, leaderboard=self.folder / "none.csv", real_model_dir=self.policies,
        )
        self.assertEqual([o.source for o in app.opponents], ["real", "synthetic"])

    def test_the_ai_presses_the_pedal_to_start(self) -> None:
        import joblib
        from sklearn.dummy import DummyClassifier

        from game.ai import AIDriver, NoRecording, Opponent
        from game.session import RaceSession
        from game.track import TRACKS

        # Label 4 is steering 0, throttle 0: a policy that never chooses to start.
        bundle = joblib.load(self.policies / "personalized_rf.joblib")
        bundle["pipeline"] = DummyClassifier(strategy="constant", constant=4).fit([[0.0]] * 2, [4, 5])
        session = RaceSession(TRACKS[0], NoRecording())
        driver = AIDriver(Opponent("personalized_rf", "tester", bundle))
        from game.session import STEPS_PER_SAMPLE

        for _ in range(STEPS_PER_SAMPLE):
            session.advance(driver.controls(session))
        self.assertTrue(session.started)
        self.assertGreater(session.car.speed, 0.0)
        self.assertEqual(driver.controls(session).throttle, 0)  # A moving car: the policy decides.

    def test_an_ai_that_makes_no_headway_is_put_back_on_the_road(self) -> None:
        import joblib
        from sklearn.dummy import DummyClassifier

        from game.ai import STUCK_SECONDS, AIDriver, NoRecording, Opponent
        from game.session import STEP, RaceSession
        from game.track import TRACKS

        # Label 3 is full left, no pedal: after the start it circles to a stop.
        bundle = joblib.load(self.policies / "personalized_rf.joblib")
        bundle["pipeline"] = DummyClassifier(strategy="constant", constant=3).fit([[0.0]] * 2, [3, 5])
        track = TRACKS[0]
        session = RaceSession(track, NoRecording())
        driver = AIDriver(Opponent("personalized_rf", "tester", bundle))
        for _ in range(round(STUCK_SECONDS / STEP) + 1):
            session.advance(driver.controls(session))
        self.assertEqual(driver.respawns, 1)
        car = session.car
        place = track.locate(car.x, car.y)
        self.assertAlmostEqual(place.offset, 0.0, places=3)
        from game.track import wrap_angle

        self.assertAlmostEqual(wrap_angle(car.heading - place.heading), 0.0, places=3)

    def test_no_rival_by_default(self) -> None:
        self.app.player = self.app.profiles.add("Almaz")
        self.app.start_race()
        self.assertIsNone(self.app.view.rival)


if __name__ == "__main__":
    unittest.main()
