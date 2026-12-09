"""Summary regressions using synthetic cached predictions; no model or SAE run."""
import unittest

import numpy as np

from scripts import run_qk_diagnostic as D


class TestAgreementTargets(unittest.TestCase):
    def setUp(self):
        self.live = np.array([0., 1., 3., 2., 0.])
        self.pin = np.array([0., 2., 1., 4., 0.])
        effects = {name: [alpha * values for alpha in D.ALPHAS]
                   for name, values in (('live', self.live), ('pin', self.pin), ('pat', self.live - self.pin))}
        rows = [dict(T=5, roots={root: {} for root in D.ROOTS},
                     effects={root: effects for root in D.ROOTS},
                     deletion={root: self.live for root in D.ROOTS},
                     root_values={root: 1. for root in D.ROOTS}) for _ in range(3)]
        preds = lambda row, root: {'OV': ('ov', self.pin), 'Total': ('total', self.live),
                                  'QK': ('qk', self.live - self.pin)}
        self.tables = D.agreement_table(rows, preds)

    def test_ov_keeps_pinned_metrics_and_adds_live_metrics(self):
        for root in D.ROOTS:
            table = self.tables[root]['table']
            for alpha in D.ALPHAS:
                self.assertEqual(table['OV']['pin'][str(alpha)]['nae'], [0.] * 3)
                self.assertEqual(table['Total']['live'][str(alpha)]['nae'], [0.] * 3)
                for value in table['OV']['live'][str(alpha)]['nae']:
                    self.assertAlmostEqual(value, 5. / 6.)
            self.assertEqual(set(table['QK']), {'qk_pin', 'qk_pat'})

    def test_total_vs_ov_uses_the_same_live_target(self):
        for root in D.ROOTS:
            result = D.paired(self.tables[root]['table'], 'Total', 'OV', 'live', '1.0', 'nae')
            self.assertAlmostEqual(result['mean'], -5. / 6.)

    def test_missing_target_is_not_silently_substituted(self):
        with self.assertRaises(KeyError):
            D.paired(self.tables['concept']['table'], 'Total', 'OV', 'missing', '1.0', 'nae')


if __name__ == '__main__':
    unittest.main()
