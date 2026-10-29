"""CPU algorithm tests only. Synthetic arrays here are not experiment results."""
import unittest
import numpy as np
from prepare_rc_all17 import holm_adjust,analyze_family_differences,template_family


class ProtocolTests(unittest.TestCase):
    def test_holm_seventeen(self):
        p=np.array([.001,.01,.03]+[.5]*14)
        expected=np.array([.017,.16,.45]+[1.]*14)
        np.testing.assert_allclose(holm_adjust(p),expected)

    def test_holm_order_and_invalid(self):
        p=np.array([.3,.01,.2,.001])
        result=holm_adjust(p)
        np.testing.assert_allclose(result,[.4,.03,.4,.004])
        for invalid in [[np.nan],[-.1],[1.1]]:
            with self.assertRaises(ValueError):holm_adjust(invalid)

    def test_related_relative_templates(self):
        names=[template_family('The girls '+pronoun+' the guards know') for pronoun in ['that','who','whom','which']]
        self.assertEqual(len(set(names)),1)

    def test_no_degenerate_false_success(self):
        values=np.zeros((10,17));values[:,0]=.2;values[:,1]=-.2
        result=analyze_family_differences(values,draws=500)
        self.assertTrue(np.isnan(result['p_raw'][0]))
        self.assertEqual(result['p_holm'][0],1)
        self.assertFalse(result['success'].any())

    def test_clustered_resampling_and_reproducibility(self):
        rng=np.random.default_rng(5)
        values=rng.normal(.3,.1,(80,17))
        a=analyze_family_differences(values,seed=12,draws=1000)
        b=analyze_family_differences(values,seed=12,draws=1000)
        for key in a:np.testing.assert_array_equal(a[key],b[key])
        self.assertTrue(a['success'].all())
        # Reproduce the paired whole-family bootstrap independently.
        ids=np.random.default_rng(12).integers(0,80,(1000,80))
        means=np.array([values[ix].mean(axis=0) for ix in ids])
        lo,hi=np.quantile(means,[.025,.975],axis=0)
        np.testing.assert_allclose(a['ci95_low'],lo)
        np.testing.assert_allclose(a['ci95_high'],hi)

    def test_all_targets_required(self):
        with self.assertRaises(ValueError):analyze_family_differences(np.ones((20,16)))


if __name__=='__main__':unittest.main(verbosity=2)
