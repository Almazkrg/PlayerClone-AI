import csv
import json
from pathlib import Path
import random
import tempfile
import unittest

from game.data_logger import TELEMETRY_FIELDS as CURRENT_FIELDS
from ml.preprocessing.schema import TELEMETRY_FIELDS
from dataclasses import fields

from ml.synthetic.legacy_track import TRACKS
from ml.preprocessing.__main__ import prepare
from ml.preprocessing.align import align
from ml.preprocessing.load import load_sessions, read_session
from ml.preprocessing.schema import OBSERVATIONS, POST, PRE, validate_header
from ml.preprocessing.split import split_sessions
from ml.synthetic.generate import generate
from ml.synthetic.geometry import IndexedTrack


def sample(i, **changes):
    values = dict(player_id="p", session_id="s", track_id="kart_01", timestamp=i / 20,
                  position_x=i, position_y=0, speed=20, acceleration=0, heading_angle=1.5,
                  sensor_left=50, sensor_right=52, sensor_front=300, track_curvature=0.01,
                  previous_action="neutral", steering=0, throttle=1, collision=0)
    return dict(values, **changes)


class SessionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.file = self.directory / "s.csv"

    def write(self, rows, fields=TELEMETRY_FIELDS, path=None):
        with (path or self.file).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fields)
            writer.writeheader()
            writer.writerows(rows)

    def read(self, mode=POST):
        return read_session(self.file, mode, 0.15)

    def test_header_contract(self):
        validate_header(TELEMETRY_FIELDS, POST)
        for header in (TELEMETRY_FIELDS[:-1], TELEMETRY_FIELDS + ("unexpected",),
                       tuple(reversed(TELEMETRY_FIELDS)), ("speed",) * 17, None):
            with self.subTest(header=header), self.assertRaises(ValueError):
                validate_header(header, POST)
        with self.assertRaises(ValueError):
            validate_header(TELEMETRY_FIELDS, PRE)

    def test_current_schema_signed_curvature_and_sensor_limit(self):
        row = dict.fromkeys(CURRENT_FIELDS, 0)
        row.update(sample(0), telemetry_format=PRE, episode_id="a", lap_number=1,
                   track_curvature=-.015, sensor_front_left=300)
        self.write([row, dict(row, timestamp=.05, sensor_front_left=301)], CURRENT_FIELDS)
        rows, report = self.read(PRE)
        self.assertEqual(len(rows), 1)
        self.assertEqual(report["rejected"][0]["reasons"], ["out_of_range:sensor_front_left"])

    def test_next_sample_values_and_endpoints(self):
        self.write([sample(1), sample(2, steering=1), sample(3, throttle=-1)])
        rows, _ = self.read()
        pairs = list(align(rows, POST))
        self.assertEqual([(p["observation_line"], p["target_line"]) for p in pairs], [(2, 3), (3, 4)])
        self.assertEqual([p["steering"] for p in pairs], [1, 0])
        self.assertEqual([p["throttle"] for p in pairs], [1, -1])
        for key in OBSERVATIONS:
            self.assertEqual(pairs[0][key], rows[0][key])
        self.assertNotIn("previous_action", pairs[0])
        with self.assertRaises(ValueError):
            list(align(rows, PRE))

    def test_future_pre_action_contract_and_conflicts(self):
        fields = TELEMETRY_FIELDS + ("episode_id", "telemetry_format")
        samples = [sample(i, episode_id=str(i), telemetry_format=PRE, steering=i-1) for i in (1, 2)]
        self.write(samples, fields)
        rows, report = self.read(PRE)
        pairs = list(align(rows, PRE))
        self.assertEqual(report["segments"], 2)
        self.assertEqual([p["steering"] for p in pairs], [0, 1])
        self.assertTrue(all(p["target_line"] == p["observation_line"] for p in pairs))
        with self.assertRaises(ValueError):
            self.read(POST)
        samples[-1]["telemetry_format"] = POST
        self.write(samples, fields)
        with self.assertRaises(ValueError):
            self.read(PRE)

    def test_corrupt_values_and_duplicates_break_continuity(self):
        self.write([sample(1), sample(1), sample(2, steering=0.5, throttle=3, position_x=""),
                    sample(3, sensor_left="nan", speed="inf"), sample(4), sample(5)])
        rows, report = self.read()
        reasons = {reason for item in report["rejected"] for reason in item["reasons"]}
        self.assertEqual(reasons, {"duplicate_row", "duplicate_timestamp", "invalid_target:steering",
                                   "invalid_target:throttle", "missing:position_x",
                                   "invalid_number:sensor_left", "invalid_number:speed"})
        self.assertEqual(report["valid"], 3)
        self.assertEqual([p["observation_line"] for p in align(rows, POST)], [6])

    def test_timestamp_and_field_count_errors(self):
        self.write([sample(-1), sample(1), sample(2, timestamp="bad"), sample(3),
                    sample(3, steering=1), sample(2), sample(4)])
        with self.file.open("a") as handle:
            handle.write("p,s\n")
        rows, report = self.read()
        reasons = [r["reasons"] for r in report["rejected"]]
        for index, reason in enumerate(("negative_timestamp", "invalid_number:timestamp",
                                        "duplicate_timestamp", "timestamp_regression", "wrong_field_count")):
            self.assertIn(reason, reasons[index])
        self.assertEqual(len(list(align(rows, POST))), 0)

    def test_gap_track_episode_and_reset_boundaries(self):
        samples = [sample(i, episode_id="a") for i in (1, 2, 10, 11, 12, 13, 14)]
        for row in samples[3:]:
            row["track_id"] = "oval_02"
        for row in samples[4:]:
            row["episode_id"] = "b"
        for row in samples[5:]:
            row["position_x"] += 400
        self.write(samples, TELEMETRY_FIELDS + ("episode_id",))
        rows, report = self.read()
        self.assertEqual([b["reasons"] for b in report["boundaries"]],
                         [["start"], ["time_gap"], ["track_change"], ["episode_change"], ["position_jump"]])
        self.assertEqual([(p["observation_line"], p["target_line"]) for p in align(rows, POST)],
                         [(2, 3), (7, 8)])

    def test_no_pair_between_files_and_no_duplicate_session(self):
        self.write([sample(1)])
        other = self.directory / "z.csv"
        self.write([sample(2, session_id="t")], path=other)
        rows, _ = load_sessions(self.directory, POST, "real")
        self.assertEqual(list(align(rows, POST)), [])
        self.write([sample(1)], path=other)
        with self.assertRaisesRegex(ValueError, "Duplicate session_id"):
            load_sessions(self.directory, POST, "real")

    def test_insufficient_sessions_stay_unassigned(self):
        pairs = [sample(1), sample(2, session_id="z")]
        assignments, insufficient = split_sessions(pairs, 42)
        self.assertEqual(assignments, {})
        self.assertEqual(insufficient, {"p": ["s", "z"]})

    def test_split_whole_multitrack_sessions(self):
        pairs = [sample(i, session_id=str(i)) for i in range(6)]
        pairs.append(sample(7, session_id="2", track_id="oval_02"))
        assignments, _ = split_sessions(pairs, 6)
        self.assertEqual(set(assignments), {str(i) for i in range(6)})
        self.assertEqual(set(assignments.values()), {"train", "validation", "test"})
        self.assertEqual(assignments, split_sessions(reversed(pairs), 6)[0])


class SyntheticTests(unittest.TestCase):
    def test_index_matches_game_geometry(self):
        track = TRACKS[0]
        indexed = IndexedTrack(**{f.name: getattr(track, f.name) for f in fields(track)})
        rng = random.Random(17)
        for _ in range(500):
            x, y = rng.uniform(40, 900), rng.uniform(50, 700)
            self.assertEqual(indexed.contains(x, y), track.contains(x, y))
        x, y = track.centerline[6]
        self.assertEqual(indexed.sensors(x, y, 0), track.sensors(x, y, 0))

    def test_reproducibility_manifest_alignment_and_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b, c = (root / key for key in ("a", "b", "c"))
            generate(a, seconds=1)
            generate(b, seconds=1)
            generate(c, seed=7, seconds=1)
            self.assertEqual({p.name: p.read_bytes() for p in a.iterdir()},
                             {p.name: p.read_bytes() for p in b.iterdir()})
            def first_trajectory(directory):
                entry = json.loads((directory / "manifest.json").read_text())["sessions"][0]
                with (directory / entry["file"]).open() as handle:
                    return [r["speed"] + "/" + r["steering"] for r in csv.DictReader(handle)]
            self.assertNotEqual(first_trajectory(a), first_trajectory(c))
            report = prepare(a, root / "out", POST, "synthetic")
            self.assertEqual((report["valid"], report["rejected"], report["segments"]), (480, 0, 24))
            self.assertEqual(report["pairs_by_split"], dict(train=152, validation=152, test=152))
            with (root / "out" / "aligned.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            groups = {}
            by_player_track = {}
            for row in rows:
                groups.setdefault(row["session_id"], set()).add(row["split"])
                by_player_track.setdefault((row["player_id"], row["track_id"]), set()).add(row["split"])
                self.assertEqual(row["source"], "synthetic")
            self.assertEqual(len(groups), 24)
            self.assertTrue(all(len(s) == 1 for s in groups.values()))
            self.assertEqual(len(by_player_track), 8)
            self.assertTrue(all(len(s) == 3 for s in by_player_track.values()))
            for mode, source in ((PRE, "synthetic"), (POST, "real")):
                with self.assertRaisesRegex(ValueError, "manifest"):
                    load_sessions(a, mode, source)
            # An unlisted file cannot be silently merged into synthetic data.
            (a / "other.csv").touch()
            with self.assertRaisesRegex(ValueError, "inventory"):
                load_sessions(a, POST, "synthetic")
