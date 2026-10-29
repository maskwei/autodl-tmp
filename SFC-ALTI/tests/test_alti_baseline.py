import unittest
from pathlib import Path
import torch
from sfc_alti.config import load_config,setup_environment
setup_environment()
from sfc_alti.model_loader import load_model,encode
from sfc_alti.data_loader import fixture_data
from sfc_alti.alti_baseline import compute_alti,official_modules

class TestAltiBaseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.config=load_config()
        cls.model,cls.tokenizer,cls.metadata=load_model(cls.config)
        cls.row=fixture_data(cls.config)['test'][0]
        cls.batch=encode(cls.tokenizer,cls.row['text'],cls.config,'cpu')
    def test_upstream_exact_parity_and_hook_semantics(self):
        cwd=Path.cwd()
        result=compute_alti(self.model,self.batch,self.config['alti_root'])
        core,utils=official_modules(self.config['alti_root'])
        wrapper=core.ModelWrapper(self.model)
        try:
            _,_,_,data=wrapper(self.batch)
            norm=data['resultants'].norm(p=1,dim=-1)
            expected=utils.compute_joint_attention(utils.normalize_contributions(
                data['contributions'],scaling='min_sum',resultant_norm=norm))[-1,0]
        finally:wrapper.clean_hooks()
        torch.testing.assert_close(result.scores,expected,atol=0,rtol=0)
        self.assertLess(result.decomposition_max_error,2e-5)
        self.assertEqual(Path.cwd(),cwd)
        self.assertFalse(any(m._forward_hooks for m in self.model.modules()))
    def test_reproducible_baseline(self):
        a=compute_alti(self.model,self.batch,self.config['alti_root'])
        b=compute_alti(self.model,self.batch,self.config['alti_root'])
        torch.testing.assert_close(a.scores,b.scores,atol=0,rtol=0)
