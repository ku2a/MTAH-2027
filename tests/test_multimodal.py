"""Checks for temporal boundaries, pixel masks and streaming I/O."""
import io
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mtah_2027.multimodal import viterbi
from mtah_2027.multimodal_features import field_weights, read_exact


class MultimodalTests(unittest.TestCase):
    def test_state_decoder_preserves_stoppage_and_resets_after_gap(self):
        labels = np.array([0] * 20 + [2] * 20 + [1] * 20 + [0] * 5 + [1] * 10)
        probabilities = np.full((len(labels), 3), 0.005)
        probabilities[np.arange(len(labels)), labels] = 0.99
        active = np.ones(len(labels), bool)
        active[60:65] = False
        decoded = viterbi(probabilities, active)
        self.assertEqual("".join(decoded), "H" * 20 + "D" * 20 + "A" * 20 + "X" * 5 + "A" * 10)

    def test_decoder_does_not_turn_a_single_noisy_frame_into_possession(self):
        probabilities = np.tile([0.99, 0.005, 0.005], (80, 1))
        probabilities[30] = [0.1, 0.89, 0.01]
        self.assertTrue(np.all(viterbi(probabilities, np.ones(80, bool)) == "H"))

    def test_field_mask_never_pools_black_letterbox_tokens(self):
        rgb = np.zeros((16, 224, 224, 3), np.uint8)
        rgb[:, 49:175, :, 1] = 180
        weights, coverage = field_weights([rgb])
        grid = weights.reshape(8, 14, 14)
        self.assertEqual(weights.shape, (1, 1568))
        self.assertTrue(np.all(grid[:, :3] == 0))
        self.assertTrue(np.all(grid[:, 11:] == 0))
        self.assertGreater(coverage[0], 0.4)

    def test_stream_reader_handles_partial_reads_and_eof(self):
        class SlowStream(io.BytesIO):
            def read(self, n=-1):
                return super().read(min(n, 2))
        stream = SlowStream(b"abcdef")
        self.assertEqual(read_exact(stream, 5), b"abcde")
        self.assertIsNone(read_exact(stream, 2))


if __name__ == "__main__":
    unittest.main()
