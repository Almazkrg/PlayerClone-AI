from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from ml.features import behaviour, cloning
from ml.features.__main__ import run
from ml.preprocessing.align import align
from ml.preprocessing.schema import PRE, POST
from ml.preprocessing.__main__ import prepare
from ml.synthetic.generate import generate


def observations(mode=POST):
    rows = []
    for i, speed in enumerate([-2, 4, 8, 0]):
        rows.append(dict(player_id="p", session_id="s", track_id="a", source_file="s.csv",
                         source_line=i+2, split="train", segment_id=i//2, episode_id=str(i//2),
                         telemetry_format=mode, speed=speed, position_x=i, position_y=1,
                         heading_angle=0.0, sensor_left=12+i, sensor_right=10+i, sensor_front=20+i,
                         track_curvature=i/10, acceleration=(-1)**i*2, collision=int(i<2),
                         steering=[-1, 0, 1, 1][i], throttle=[-1, -1, 1, 0][i],
                         timestamp=[0, .1, 5, 5.2][i], dt=[None, .1, None, .2][i]))
    return pd.DataFrame(rows)


def examples(frame, mode):
    pairs = pd.DataFrame(align(frame.to_dict("records"), mode)).assign(source="real", split="train")
    return cloning.vectors(frame, pairs, mode, window=3)


class BehaviourTests(unittest.TestCase):
    def test_all_twenty_metrics(self):
        data, threshold = behaviour.vectors(observations(), "real")
        self.assertAlmostEqual(threshold, .225)
        expected = dict(mean_abs_speed=3.5, median_abs_speed=3, max_abs_speed=8,
                        std_abs_speed=(35/3)**.5, p75_abs_speed=5, p95_abs_speed=7.4,
                        mean_abs_acceleration=2, acceleration_ratio=.25, braking_forward_ratio=.5,
                        neutral_throttle_ratio=.25, reverse_ratio=.25, steering_left_ratio=.25,
                        steering_right_ratio=.5, steering_neutral_ratio=.25, steering_changes_per_s=1/.3,
                        mean_corner_abs_speed=0, collision_interval_ratio=.5, mean_sensor_front=21.5,
                        mean_sensor_left=13.5, mean_sensor_right=11.5)
        self.assertEqual(set(expected), set(behaviour.FORMULAS))
        for key, value in expected.items():
            with self.subTest(key=key):
                self.assertAlmostEqual(data.iloc[0][key], value)

    def test_multitrack_and_undefined_denominators(self):
        frame = observations()
        frame.loc[2:, "track_id"] = "b"
        frame.loc[2:, "speed"] = -1
        frame.loc[3, ["segment_id", "track_id", "dt"]] = [2, "a", None]
        data, _ = behaviour.vectors(frame, "real")
        self.assertEqual(len(data), 2)
        singleton = data.loc[data.track_id == "b"].iloc[0]
        for key in ("std_abs_speed", "braking_forward_ratio", "steering_changes_per_s", "mean_corner_abs_speed"):
            self.assertTrue(pd.isna(singleton[key]))

    def test_holdout_cannot_change_threshold_or_screen(self):
        train = observations()
        groups = [train, train.assign(session_id="s2", speed=train.speed*2),
                  train.assign(session_id="s3", split="test"), train.assign(session_id="s4", split="validation")]
        frame = pd.concat(groups, ignore_index=True)
        a, cutoff = behaviour.vectors(frame, "real")
        frame.loc[frame.split != "train", ["speed", "track_curvature"]] = [400, 1]
        b, new = behaviour.vectors(frame, "real")
        self.assertEqual(new, cutoff)
        pd.testing.assert_frame_equal(a[a.split == "train"], b[b.split == "train"])
        screen = behaviour.screen(a)
        self.assertEqual(screen, behaviour.screen(b))
        self.assertEqual(screen["excluded"]["collision_interval_ratio"]["reason"], "constant")
        self.assertEqual(screen["excluded"]["max_abs_speed"]["reason"], "correlated")


class CausalTests(unittest.TestCase):
    def test_online_pre_action_and_segment_reset(self):
        frame = observations(PRE)
        actual = examples(frame, PRE)
        online = cloning.CausalExtractor(3)
        previous = None
        for i, row in enumerate(frame.to_dict("records")):
            if i % 2 == 0:
                previous = None
            expected = online.step(row, (row["session_id"], row["segment_id"]), previous)
            previous = row["steering"], row["throttle"]
            for key, value in expected.items():
                self.assertEqual(value, actual.loc[i, key])
        self.assertEqual(list(actual.previous_steering), [0, -1, 0, 1])
        self.assertEqual(list(actual.has_previous_action), [0, 1, 0, 1])
        self.assertEqual(list(actual.rolling_abs_speed), [2, 3, 8, 4])
        self.assertEqual(list(actual.rolling_sensor_front), [20, 20.5, 22, 22.5])
        self.assertEqual(list(actual.sensor_difference), [2]*4)
        self.assertEqual(list(actual.heading_cos), [1]*4)

    def test_current_contract_uses_recorded_history_and_signed_geometry(self):
        frame = observations(PRE).assign(previous_steering=0, previous_throttle=1,
                                         sensor_front_left=33, sensor_front_right=41,
                                         heading_error=-.25, distance_from_center=-4)
        actual = examples(frame, PRE)
        for key in (*cloning.ROAD_FIELDS, "previous_steering", "previous_throttle"):
            self.assertEqual(actual[key].tolist(), frame[key].tolist())
        self.assertEqual(actual.target_line.tolist(), actual.observation_line.tolist())

    def test_post_action_is_last_applied_command(self):
        actual = examples(observations(), POST)
        self.assertEqual(list(actual.previous_steering), [-1, 1])
        self.assertEqual(list(actual.previous_throttle), [-1, 1])
        self.assertEqual(list(actual.steering), [0, 1])
        self.assertEqual(list(actual.rolling_abs_speed), [2, 8])
        self.assertEqual(list(actual.target_line), [3, 5])

    def test_target_and_future_observations_do_not_affect_inputs(self):
        keys = list(cloning.FORMULAS | cloning.ROLLING)
        for mode in (PRE, POST):
            frame = observations(mode)
            original = examples(frame, mode)
            frame.loc[0 if mode == PRE else 1, ["steering", "throttle"]] = [1, 1]
            frame.loc[1:, ["speed", "heading_angle", "sensor_left"]] = [300, 1.2, 40]
            modified = examples(frame, mode)
            pd.testing.assert_series_equal(original.loc[0, keys], modified.loc[0, keys])
            self.assertNotEqual(original.loc[0, "steering"], modified.loc[0, "steering"])

    def test_same_segment_number_in_different_sessions(self):
        frame = observations(PRE).iloc[:2]
        joined = pd.concat([frame, frame.assign(session_id="another", source_file="another.csv", speed=50)])
        result = examples(joined, PRE)
        self.assertEqual(list(result.has_previous_action), [0, 1, 0, 1])
        self.assertEqual(result.loc[2, "rolling_abs_speed"], 50)


class PipelineTests(unittest.TestCase):
    def test_repeat_publication_and_session_splits(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw, processed = root/"raw", root/"processed"
            generate(raw, seconds=1)
            prepare(raw, processed, POST, "synthetic")
            args = dict(raw=raw, processed=processed, source="synthetic", mode=POST,
                        data_root=root/"features", report_root=root/"reports")
            quality = run(**args)
            self.assertEqual(quality, run(**args))
            self.assertEqual(quality["behaviour"]["rows_by_split"], dict(train=8, validation=8, test=8))
            self.assertEqual(quality["cloning"]["rows_by_split"], dict(train=152, validation=152, test=152))
            data_dir = root/"features"/"synthetic"/POST
            clone = pd.read_csv(data_dir/"cloning_features.csv")
            session = pd.read_csv(data_dir/"behaviour_features.csv")
            mapping = session.set_index("session_id").split
            self.assertTrue(clone.session_id.map(mapping).eq(clone.split).all())
            self.assertFalse(set(cloning.FORMULAS) & set(cloning.META + ["steering", "throttle"]))
