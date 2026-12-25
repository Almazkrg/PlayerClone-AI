import csv
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd
from PIL import Image

from ml.eda.__main__ import run_eda
from ml.eda.dataset import read_dataset
from ml.eda.metrics import annotate_training, behaviour, describe, session_coverage
from ml.preprocessing.__main__ import prepare
from ml.preprocessing.schema import POST, PRE, TELEMETRY_FIELDS
from ml.synthetic.generate import generate


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(dict(
            session_id=["s"]*4, segment_id=[1, 1, 2, 2], timestamp=[0, .1, 5, 5.2],
            track_id=["t"]*4, player_id=["p"]*4, split=["train"]*4, dt=[None, .1, None, .2],
            speed=[-3, 0, 2, 7], acceleration=[0, 0, -5, 1], steering=[-1, 1, -1, -1],
            throttle=[-1, 1, -1, 0], collision=[1, 1, 0, 0], track_curvature=[0, .1, .2, .3],
            sensor_left=[2]*4, sensor_right=[4]*4, sensor_front=[8]*4))

    def test_ratios_and_corner_denominators(self):
        train, threshold = annotate_training(self.data)
        metrics = behaviour(train)
        self.assertAlmostEqual(threshold, .225)
        self.assertEqual(metrics["mean_corner_abs_speed"], 7)
        self.assertEqual(metrics["braking_forward_ratio"], .5)
        self.assertEqual(metrics["acceleration_ratio"], .25)
        self.assertEqual(metrics["reverse_ratio"], .25)
        self.assertEqual(metrics["collision_interval_ratio"], .5)
        self.assertEqual(metrics["steering_changes"], 1)
        self.assertAlmostEqual(metrics["steering_changes_per_s"], 1/.3)
        self.assertEqual(metrics["steering_left_ratio"], .75)
        self.assertEqual(metrics["steering_neutral_ratio"], 0)
        self.assertEqual(metrics["steering_right_ratio"], .25)
        self.assertEqual(metrics["max_abs_speed"], 7)

    def test_descriptive_statistics_and_irregular_sampling(self):
        train, _ = annotate_training(self.data)
        stats = describe(train)
        self.assertEqual(stats["speed"]["mean"], 1.5)
        self.assertEqual(stats["absolute_speed"]["mean"], 3)
        self.assertEqual(stats["speed"]["median"], 1)
        self.assertAlmostEqual(stats["speed"]["std"], (53/3)**.5)
        self.assertAlmostEqual(stats["speed"]["p25"], -.75)
        self.assertEqual(stats["speed"]["min"], -3)
        self.assertEqual(stats["speed"]["max"], 7)
        coverage = session_coverage(train).iloc[0]
        self.assertAlmostEqual(coverage.actual_hz, 2/.3)
        self.assertEqual(coverage.observed_span_s, 5.2)

    def test_missing_denominators_and_split_guard(self):
        singleton = self.data.iloc[[0]].copy()
        row = behaviour(annotate_training(singleton)[0])
        for field in ("braking_forward_ratio", "mean_corner_abs_speed", "steering_changes_per_s"):
            self.assertIsNone(row[field])
        singleton["split"] = "test"
        with self.assertRaises(ValueError):
            annotate_training(singleton)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw = self.root / "raw"
        self.raw.mkdir()

    def write_fixture(self, mode, changed=(), player="p"):
        header = TELEMETRY_FIELDS + (("episode_id", "telemetry_format") if mode == PRE else ())
        for session in ("s1", "s2", "s3"):
            with (self.raw / f"{session}.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=header)
                writer.writeheader()
                for i in range(5):
                    row = dict.fromkeys(TELEMETRY_FIELDS, 0)
                    row.update(player_id=player, session_id=session, track_id="oval", timestamp=i/20,
                               position_x=i, speed=390 if session in changed else i,
                               track_curvature=1 if session in changed else .01,
                               steering=-1 if i == 0 or session in changed else 1,
                               previous_action="neutral", sensor_front="" if i == 4 else 2)
                    if mode == PRE:
                        row.update(episode_id="a", telemetry_format=PRE)
                    writer.writerow(row)

    def test_holdout_extremes_do_not_change_train_analysis(self):
        self.write_fixture(POST)
        first, second = self.root / "first", self.root / "second"
        prepare(self.raw, first, POST, "real")
        coverage, train, targets, quality = read_dataset(self.raw, first, "real", POST)
        self.assertEqual(quality["reason_counts"]["missing:sensor_front"], 3)
        self.assertEqual(list(targets.steering), [1, 1, 1])
        self.assertEqual(list(train.steering), [-1, 1, 1, 1])
        holdout = coverage.loc[coverage.split != "train", "session_id"].unique()
        self.write_fixture(POST, changed=set(holdout))
        prepare(self.raw, second, POST, "real")
        _, updated, new_targets, _ = read_dataset(self.raw, second, "real", POST)
        pd.testing.assert_frame_equal(train, updated)
        pd.testing.assert_frame_equal(targets, new_targets)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            read_dataset(self.raw, first, "real", POST)

    def test_pre_action_and_manifest_conflict(self):
        self.write_fixture(PRE)
        processed = self.root / "processed"
        prepare(self.raw, processed, PRE, "real")
        _, train, targets, _ = read_dataset(self.raw, processed, "real", PRE)
        self.assertEqual(list(train.steering), list(targets.steering))
        for source, mode in (("real", POST), ("synthetic", PRE)):
            with self.assertRaisesRegex(ValueError, "mismatch"):
                read_dataset(self.raw, processed, source, mode)
        path = processed / "splits.json"
        manifest = json.loads(path.read_text())
        sid = train.session_id.iloc[0]
        manifest["sessions"][sid] = "test"
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "split manifest"):
            read_dataset(self.raw, processed, "real", PRE)

    def test_recognizable_synthetic_ids_cannot_enter_real_eda(self):
        for player in ("synthetic_player_1", "synthetic_driver_01"):
            self.write_fixture(POST, player=player)
            processed = self.root / "processed"
            with self.assertRaisesRegex(ValueError, "declared real"):
                prepare(self.raw, processed, POST, "real")
            self.assertFalse(processed.exists())

    def test_visualizations_and_output_scope(self):
        raw, processed, output = (self.root / key for key in ("synthetic", "processed", "eda"))
        generate(raw, seconds=1)
        prepare(raw, processed, POST, "synthetic")
        result = run_eda(raw, processed, output, "synthetic", POST)
        self.assertEqual(result["training"]["observations"], 160)
        self.assertEqual(result["training"]["aligned_pairs"], 152)
        self.assertAlmostEqual(result["overview"]["actual_hz"], 20)
        sessions = pd.read_csv(output / "session_statistics.csv")
        self.assertTrue(sessions.loc[sessions.split != "train", "mean_abs_speed"].isna().all())
        self.assertTrue(sessions.loc[sessions.split == "train", "mean_abs_speed"].notna().all())
        self.assertEqual(len(set(result["figures"])), 13)
        for index, name in enumerate(result["figures"]):
            with Image.open(output / name) as image:
                self.assertGreaterEqual(image.width, 1000)
                self.assertIn("SYNTHETIC", image.info["Title"])
                self.assertIn("все splits" if index < 2 else "train", image.info["Title"])
                self.assertGreater(image.convert("L").getextrema()[1] - image.convert("L").getextrema()[0], 100)
        saved = json.loads((output / "eda_summary.json").read_text())
        self.assertEqual(saved["training"], result["training"])
