"""Small CPU checks of scientific invariants; fixtures are never inference data."""
import unittest

import numpy as np

from protocol import (benjamini_hochberg, cluster_statistics, direction_metrics,
                      digest, effect_gate, node_id, pair_id, verify_splits)


class ProtocolTests(unittest.TestCase):
    def test_numpy_metadata_has_stable_seed_identity(self):
        self.assertEqual(digest([np.int64(2), np.float64(0.1)]), digest([2, 0.1]))

    def example(self, clean, patch, sample):
        e = dict(clean_prefix=clean, patch_prefix=patch, sample_id=sample)
        e["cluster_id"] = pair_id(e)
        return e

    def test_identity_includes_hook_layer_position_and_feature(self):
        ids = {node_id("resid_2", 2, 1, 8), node_id("mlp_2", 2, 1, 8),
               node_id("resid_3", 3, 1, 8), node_id("resid_2", 2, 0, 8)}
        self.assertEqual(len(ids), 4)

    def test_reverse_and_different_answers_cannot_be_new_subjects(self):
        a = self.example("The actor", "The actors", "a")
        b = self.example("The actors", "The actor", "b")
        self.assertEqual(pair_id(a), pair_id(b))
        with self.assertRaisesRegex(ValueError, "leakage"):
            verify_splits(dict(calibration=[a], confirmation=[b]), set())

    def test_original_prompt_exposure_is_excluded(self):
        a = self.example("The actor", "The actors", "a")
        with self.assertRaisesRegex(ValueError, "leakage"):
            verify_splits(dict(confirmation=[a]), {"The actors"})

    def test_cluster_bootstrap_keeps_number_orientations_together(self):
        # Both subject-cluster means are exactly 2 although individual values
        # vary widely. Row-wise resampling would incorrectly create uncertainty.
        result = cluster_statistics([0, 4, -2, 6], ["a", "a", "b", "b"],
                                    seed=7, key="paired", repeats=1000)
        self.assertEqual(result["n_clusters"], 2)
        self.assertEqual(result["ci_low"], 2)
        self.assertEqual(result["ci_high"], 2)
        self.assertEqual(result["mean"], 2)

    def test_incomplete_clusters_fail(self):
        with self.assertRaisesRegex(ValueError, "Unequal"):
            cluster_statistics([1, 2, 3], ["a", "a", "b"], seed=7, key="broken", repeats=1000)

    def test_fdr_and_zero_effect(self):
        np.testing.assert_allclose(benjamini_hochberg([0.01, 0.04, 0.03, 0.8]),
                                   [0.04, 0.0533333333333, 0.0533333333333, 0.8])
        result = cluster_statistics([0, 0, 0, 0], ["a", "a", "b", "b"],
                                    seed=7, key="zero", repeats=1000)
        self.assertEqual(result["p_value"], 1)

    def test_negative_effect_can_pass_without_agreeing_with_ie(self):
        metrics = direction_metrics([-0.2, -0.3, 0], 1, 0.001)
        self.assertEqual(metrics["expected_direction_consistency"], 0)
        self.assertEqual(metrics["direction_consistency_among_changed"], 1)
        row = dict(metrics, mean_delta_margin=-0.2, ci_low=-0.3, ci_high=-0.1, q_value=0.01)
        criteria = dict(min_abs_mean_effect=0.05, fdr=0.05,
                        min_direction_consistency=0.65, min_changed_fraction=0.1)
        self.assertTrue(effect_gate(row, criteria))


if __name__ == "__main__":
    unittest.main()
