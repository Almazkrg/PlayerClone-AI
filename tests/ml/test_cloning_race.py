from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import joblib
from sklearn.dummy import DummyClassifier
from game.session import Controls
from game.track import TRACKS
from ml.cloning.__main__ import session_profiles, scores
from ml.cloning.policy import Policy, decode
from ml.tournament.race import Lane


class CloningRaceTests(unittest.TestCase):
    def test_profiles_exclude_own_session_and_heldout(self):
        sessions = pd.DataFrame(dict(session_id=list("abcde"),player_id=["p","p","q","p","unknown"],
                                     split=["train","train","train","validation","test"],speed=[10,20,35,1e4,-1e4]))
        profiles = dict(fields=["speed"],players={"p":[15],"q":[35]},unknown=[65/3])
        values = session_profiles(sessions,profiles)
        self.assertEqual(values, dict(a=[20],b=[10],c=[15],d=[15],e=[65/3]))
        sessions.loc[0,"speed"] = 999
        sessions.loc[3:,"speed"] = 777
        self.assertEqual(session_profiles(sessions,profiles)["a"],[20])

    def test_action_encoding_and_metrics(self):
        y = decode(np.arange(9))
        self.assertEqual(y.tolist(), [[a,b] for a in (-1,0,1) for b in (-1,0,1)])
        self.assertEqual(scores(y,y)["steering"]["macro_f1"],1)
        self.assertEqual(scores(y,y[::-1])["action_distribution_similarity"],1)
        self.assertAlmostEqual(scores(y,y[::-1])["joint"],1/9)

    def test_reloaded_policy_and_game_sample_alignment(self):
        lane = Lane(TRACKS[0])
        recorded = []
        lane.session.logger.log = recorded.append
        model = DummyClassifier(strategy="constant",constant=5).fit([[0],[1]],[5,5])
        with TemporaryDirectory() as tmp:
            joblib.dump(dict(pipeline=model,state_fields=["speed"],personalized=False),
                        Path(tmp)/"driver.joblib")
            policy = Policy.load("driver",directory=Path(tmp))
            observations = []
            def decide(obs):
                observations.append(obs)
                return policy.act(obs)
            from types import SimpleNamespace
            for _ in range(10):
                command = lane.decision(SimpleNamespace(act=decide))
                self.assertEqual(command,Controls(0,1))
                lane.advance(command)
        self.assertEqual(lane.steps,30)
        self.assertEqual(len(recorded),10)
        for obs,row in zip(observations,recorded,strict=True):
            self.assertEqual(obs,{k:row[k] for k in obs})
