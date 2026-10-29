import unittest
from sfc_alti.config import load_config
from sfc_alti.data_loader import fixture_data,validate_disjoint
from sfc_alti.compute_attributions import token_order
from sfc_alti.evaluate_comp_suff import perturbation_ids

class TestAlignment(unittest.TestCase):
    def test_special_tokens_order_and_stable_ties(self):
        ids=[2,10,11,12,13,3]
        order=token_order([99,1,1,3,2,99],[1,2,3,4])
        self.assertEqual(order,[3,4,1,2])
        self.assertEqual(perturbation_ids(ids,order,2,'comp'),[2,10,11,3])
        self.assertEqual(perturbation_ids(ids,order,2,'suff'),[2,12,13,3])
        self.assertEqual(perturbation_ids(ids,order,0,'suff'),[2,3])
    def test_split_leakage_detected(self):
        partitions=fixture_data(load_config())
        validate_disjoint(partitions)
        partitions['test'][0]['text']=partitions['train'][0]['text']
        with self.assertRaises(ValueError):validate_disjoint(partitions)
    def test_yelp_requires_real_checkpoint_for_hf(self):
        with self.assertRaisesRegex(ValueError,'checkpoint'):
            load_config({'dataset':'yelp','mode':'pilot','allow_large_run':True})
    def test_large_runs_need_explicit_opt_in(self):
        with self.assertRaisesRegex(ValueError,'allow_large_run'):
            load_config({'mode':'full','dataset':'sst2'})
