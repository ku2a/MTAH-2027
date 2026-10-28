"""Check missing-data semantics, period isolation and conservative fusion."""
import unittest

import numpy as np

from mtah_2027.dead_fusion import camera_view, decode_dead, dedupe, fuse_labels, player_features


class DeadFusionTests(unittest.TestCase):
    def test_features_are_team_symmetric_and_handle_absence(self):
        rng = np.random.default_rng(42)
        xy = rng.uniform(.2, .8, (60, 6, 2))
        xy[10:20] = np.nan
        teams = np.repeat([0, 1], 3)
        periods = np.ones(60, int)
        first = player_features(xy, teams, periods)
        second = player_features(xy, 1-teams, periods)
        self.assertTrue(np.isfinite(first).all())
        np.testing.assert_allclose(first, second)

    def test_feature_context_cannot_cross_halves(self):
        xy = np.full((60, 6, 2), .5)
        teams = np.repeat([0, 1], 3)
        periods = np.repeat([1, 2], 30)
        first = player_features(xy, teams, periods)
        xy[30:] = .9
        second = player_features(xy, teams, periods)
        np.testing.assert_allclose(first[:30], second[:30])

    def test_duplicate_detections_do_not_add_players(self):
        xy = np.array([[[.2, .3], [.2, .3], [.2, .3]]])
        result = dedupe(xy, np.array([0, 0, 1]))
        self.assertTrue(np.isnan(result[0, 1]).all())
        self.assertTrue(np.isfinite(result[0, 2]).all())

    def test_camera_augmentation_is_deterministic_and_spatial(self):
        xy = np.zeros((100, 22, 2))
        xy[:, :, 0] = np.linspace(0, 1, 22)
        first = camera_view(xy, np.array([12]), 8)
        np.testing.assert_equal(first, camera_view(xy, np.array([12]), 8))
        np.testing.assert_equal(np.isfinite(first).all(2).sum(1), 12)
        self.assertTrue(np.isnan(first[:, 0]).all())

    def test_short_dead_spike_does_not_become_an_episode(self):
        p = np.full(150, .01)
        p[40:43] = .99
        self.assertFalse(decode_dead(p, np.ones(150, int)).any())
        p[40:90] = .99
        result = decode_dead(p, np.ones(150, int))
        self.assertTrue(result[40:90].all())
        self.assertFalse(result[:35].any())
        self.assertFalse(result[95:].any())

    def test_decoder_does_not_bridge_period_zero(self):
        p = np.full(100, .99)
        periods = np.r_[np.ones(40), np.zeros(20), np.full(40, 2)]
        result = decode_dead(p, periods)
        self.assertFalse(result[40:60].any())

    def test_no_fusion_is_exact_and_live_teams_are_preserved(self):
        base = np.r_[np.zeros(50), np.ones(50)].astype(np.int8)
        p = np.tile([.4, .4, .2], (100, 1))
        periods = np.ones(100, int)
        boundary = np.zeros(100)
        specialist = np.full(100, .01)
        actual = fuse_labels(base, p, specialist, periods, boundary, 0, .3, -.5)
        np.testing.assert_array_equal(actual, base)
        actual = fuse_labels(base, p, specialist, periods, boundary, 1, .3, -.5)
        np.testing.assert_array_equal(actual, base)

    def test_extension_cannot_create_an_isolated_stop(self):
        base = np.zeros(200, np.int8)
        p = np.tile([.8, .1, .1], (200, 1))
        specialist = np.full(200, .01)
        specialist[50:90] = .99
        periods = np.ones(200, int)
        boundary = np.zeros(200)
        result = fuse_labels(base, p, specialist, periods, boundary, 1, .3, 0, "extend")
        self.assertFalse((result == 2).any())
        base[90:110] = 2
        result = fuse_labels(base, p, specialist, periods, boundary, 1, .3, 0, "extend")
        self.assertTrue((result[50:110] == 2).all())


if __name__ == "__main__":
    unittest.main()
