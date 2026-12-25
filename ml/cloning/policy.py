"""Shared action encoding and 20 Hz inference for frozen cloning policies."""
from pathlib import Path

import joblib
import numpy as np

from game.session import Controls
from ml.clustering.profiles import lookup
from ml.features.cloning import CausalExtractor

ROOT = Path("data/processed/cloning/synthetic/pre_action")
REAL_ROOT = Path("data/processed/cloning/real/pre_action")


def decode(labels):
    labels = np.asarray(labels, dtype=int)
    return np.column_stack((labels // 3 - 1, labels % 3 - 1))


class Policy:
    def __init__(self, bundle, player=None):
        self.bundle = bundle
        self.profile = lookup(bundle["profiles"], player) if bundle["personalized"] else {}
        self.extractor = CausalExtractor()

    @classmethod
    def load(cls, name, player=None, directory=ROOT):
        return cls(joblib.load(Path(directory) / (name + ".joblib")), player)

    def act(self, observation, episode=0):
        state = self.extractor.step(observation, episode)
        inputs = [state[k] for k in self.bundle["state_fields"]] + list(self.profile.values())
        label = self.bundle["pipeline"].predict([inputs])[0]
        return Controls(int(label // 3) - 1, int(label % 3) - 1)
