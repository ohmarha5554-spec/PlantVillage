"""Checks the hand parameter counts of the pretrained backbones against Keras (rubric 3.2)."""
import unittest

from src.utils.hand_counts import model_c_unfrozen_conv_params, summary_totals, verify_against_keras


class TestHandCounts(unittest.TestCase):
    """Hand-derived totals must equal the numbers reported in report/param_count.md and by Keras."""

    def test_documented_totals(self):
        t = summary_totals()
        self.assertEqual(t["model_b_resnet_total"], 24_656_294)
        self.assertEqual(t["model_b_resnet_trainable"], 1_068_582)
        self.assertEqual(t["model_c_trainable"], 11_038_246)
        self.assertEqual(t["model_b_vgg16_total"], 14_855_782)
        self.assertEqual(model_c_unfrozen_conv_params()["total"], 9_969_664)

    def test_hand_counts_match_keras(self):
        for name, (hand, keras_count, match) in verify_against_keras().items():
            self.assertTrue(match, f"{name}: hand {hand:,} != keras {keras_count:,}")


if __name__ == "__main__":
    unittest.main()
