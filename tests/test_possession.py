"""Meaningful guards for external supervision, team fairness and period cuts."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mtah_2027.possession_features import control_features, event_labels
from mtah_2027.possession_models import decode


class PossessionTests(unittest.TestCase):
    def test_features_are_invariant_to_player_slot_order(self):
        rng = np.random.default_rng(4)
        xy = rng.uniform(.1, .9, (80, 8, 2)).astype(np.float32)
        ball = rng.uniform(.1, .9, (80, 2)).astype(np.float32)
        teams = np.array([0] * 4 + [1] * 4)
        a, _, _ = control_features(xy, ball, teams)
        permutation = np.array([3, 5, 2, 1, 7, 4, 6, 0])
        b, _, _ = control_features(xy[:, permutation], ball, teams[permutation])
        np.testing.assert_allclose(a, b, atol=1e-6)

    def test_team_swap_has_no_hidden_home_bias(self):
        rng = np.random.default_rng(9)
        xy = rng.uniform(.1, .9, (100, 8, 2)).astype(np.float32)
        ball = xy[:, 0] + .001
        teams = np.array([0] * 4 + [1] * 4)
        a, swap, _ = control_features(xy, ball, teams)
        b, _, _ = control_features(xy, ball, 1 - teams)
        np.testing.assert_allclose(a[:, swap], b, atol=1e-6)

    def test_ball_out_uses_end_frame_and_restart_resumes_play(self):
        events = pd.DataFrame([
            {"Period": 1, "Team": "Home", "Type": "PASS", "Subtype": "", "Start Frame": 1, "End Frame": 4},
            {"Period": 1, "Team": "Home", "Type": "BALL OUT", "Subtype": "", "Start Frame": 5, "End Frame": 10},
            {"Period": 1, "Team": "Away", "Type": "SET PIECE", "Subtype": "THROW IN", "Start Frame": 20, "End Frame": 20},
        ])
        periods = np.ones(30, int)
        periods[0] = 0
        labels = event_labels(events, periods)
        np.testing.assert_array_equal(labels[1:10], np.zeros(9))
        np.testing.assert_array_equal(labels[10:20], np.full(10, 2))
        np.testing.assert_array_equal(labels[20:], np.ones(10))
        self.assertEqual(labels[0], 3)

    def test_decoder_never_bridges_halftime(self):
        periods = np.r_[np.ones(20), np.zeros(10), np.full(20, 2)].astype(int)
        probability = np.tile([.99, .005, .005], (50, 1))
        probability[30:] = [.005, .99, .005]
        labels = decode(probability, periods, 3)
        self.assertTrue(np.all(labels[:20] == 0))
        self.assertTrue(np.all(labels[20:30] == 3))
        self.assertTrue(np.all(labels[30:] == 1))


if __name__ == "__main__":
    unittest.main()
