import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import joblib
import numpy as np
import pandas as pd

from ml.clustering.__main__ import run
from ml.clustering.models import fit, predict, transform
from ml.clustering.profiles import build_profiles, lookup
from ml.features.behaviour import FORMULAS


def fixture():
    rng = np.random.default_rng(17)
    frame = pd.DataFrame(rng.normal(size=(24, len(FORMULAS))), columns=list(FORMULAS))
    frame = frame.assign(session_id=[f"s{i:02}" for i in range(24)], source="synthetic",
                         split=np.repeat(["train", "validation", "test"], 8),
                         track_id=["a", "b"] * 12, player_id=["p", "p", "q", "q"] * 6)
    frame.loc[0, "mean_abs_speed"] = np.nan
    frame["reverse_ratio"] = np.nan
    frame["median_abs_speed"] = frame.mean_abs_speed
    frame["neutral_throttle_ratio"] = 0
    return frame


class ClusteringTests(unittest.TestCase):
    def test_heldout_isolation_and_profiles(self):
        frame = fixture()
        model, metrics = fit(frame)
        fields = model["fields"]
        self.assertNotIn("reverse_ratio", fields)
        self.assertNotIn("neutral_throttle_ratio", fields)
        self.assertNotIn("median_abs_speed", fields)
        self.assertTrue(set(fields) <= FORMULAS.keys())
        profiles = build_profiles(model, frame)
        expected = frame.iloc[:8][fields].fillna(frame.iloc[:8][fields].median())
        for player, indices in frame.iloc[:8].groupby("player_id").indices.items():
            np.testing.assert_allclose(list(lookup(profiles, player).values()), expected.iloc[indices].mean())
        np.testing.assert_allclose(list(lookup(profiles, "unknown").values()), expected.mean())
        frame.loc[frame.split == "test", fields] = 700
        other, other_metrics = fit(frame)
        self.assertEqual(metrics, other_metrics)
        pd.testing.assert_frame_equal(predict(model, frame), predict(other, frame))
        frame.loc[frame.split == "validation", fields] = 300
        other, _ = fit(frame)
        self.assertEqual(profiles, build_profiles(other, frame))
        np.testing.assert_allclose(transform(other, frame), transform(model, frame))
        np.testing.assert_allclose(other["pca"].components_, model["pca"].components_)

    def test_round_trip_and_split_contract(self):
        frame = fixture()
        with TemporaryDirectory() as tmp:
            features, splits, out = (Path(tmp)/name for name in ("features.csv", "splits.json", "artifacts"))
            frame.to_csv(features, index=False)
            manifest = dict(source="synthetic", telemetry_format="pre_action", sessions=dict(zip(frame.session_id, frame.split)))
            splits.write_text(json.dumps(manifest))
            run(features, splits, out)
            run(features, splits, out)  # Publication compares every artifact byte-for-byte.
            stored = pd.read_csv(out/"assignments.csv")
            model = joblib.load(out/"models.joblib")
            predicted = predict(model, pd.read_csv(features))
            np.testing.assert_allclose(stored[predicted.columns], predicted)
            np.testing.assert_allclose(predicted.filter(like="prob_").sum(axis=1), 1)
            profiles = json.loads((out/"profiles.json").read_text())
            self.assertEqual(len(lookup(profiles, "p")), len(model["fields"]))
            manifest["sessions"]["s00"] = "test"
            splits.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                run(features, splits, out)
