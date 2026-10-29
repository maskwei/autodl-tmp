import unittest
import torch
from sfc_alti.feature_ablation import validate_noop,ablate_nodes
from sfc_alti.sfc_attribution import feature_attribution
from sfc_alti.sae_hooks import capture,attention_module,output_hook,margin
from sfc_alti.io_utils import model_hash
from .helpers import fixture

class TestAblation(unittest.TestCase):
    def test_noop_and_actual_intervention_are_repeatable(self):
        config,model,tok,metadata,row,batch,sae=fixture()
        result=validate_noop(model,batch,sae,0)
        self.assertTrue(result['passed'])
        self.assertLessEqual(result['batched_noop_max_delta_margin'],2e-6)
        _,x=capture(model,batch,0)
        f=int(sae.encode(x)[0,0].argmax())
        first=ablate_nodes(model,batch,sae,0,[(0,f)],reference='zero')
        second=ablate_nodes(model,batch,sae,0,[(0,f)],reference='zero')
        self.assertEqual(first,second)
        self.assertEqual(first[0]['reference_activation'],0.)
        self.assertNotEqual(first[0]['feature_activation'],0.)
        self.assertEqual(model_hash(model),metadata['weights_sha256'])
        self.assertFalse(any(m._forward_hooks for m in model.modules()))
    def test_sfc_gradient_uses_decoder_and_detached_error(self):
        config,model,tok,metadata,row,batch,sae=fixture()
        result=feature_attribution(model,batch,sae,0)
        _,x=capture(model,batch,0)
        leaf=x.detach().requires_grad_(True)
        with output_hook(attention_module(model,0),lambda output:leaf):
            logits=model(**batch).logits
            gy=torch.autograd.grad(margin(logits,logits.argmax(-1)).sum(),leaf)[0]
        expected=gy@sae.decoder.weight.detach()
        torch.testing.assert_close(result['gradient'],expected,atol=2e-6,rtol=2e-5)
        torch.testing.assert_close(result['sfc_ie'],-result['attribution_drop'])
    def test_batch_matched_baseline_and_single_intervention_agree(self):
        config,model,tok,meta,row,batch,sae=fixture()
        _,x=capture(model,batch,0)
        ids=sae.encode(x)[0,0].topk(4).indices.tolist()
        nodes=[(0,f) for f in ids]
        single=ablate_nodes(model,batch,sae,0,nodes,batch_size=1)
        batched=ablate_nodes(model,batch,sae,0,nodes,batch_size=4)
        torch.testing.assert_close(torch.tensor([n['delta_margin'] for n in single]),
                                   torch.tensor([n['delta_margin'] for n in batched]),atol=2e-7,rtol=2e-4)
        null=ablate_nodes(model,batch,sae,0,nodes,batch_size=4,reference='noop')
        self.assertTrue(all(n['delta_margin']==0 for n in null))
    def test_mean_reference_is_explicit(self):
        config,model,tok,meta,row,batch,sae=fixture()
        means=[.1]*sae.dict_size
        result=ablate_nodes(model,batch,sae,0,[(0,1)],reference='mean',mean_reference=means)
        self.assertAlmostEqual(result[0]['reference_activation'],.1,places=6)
