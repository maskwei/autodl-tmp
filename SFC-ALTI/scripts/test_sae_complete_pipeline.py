"""Selection isolation and actual scalar/gradient equivalence of layer adapters."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).parent))
import sae_complete_pipeline as pipeline


class FrozenLayerChoiceTests(unittest.TestCase):
    def rows(self):
        return [dict(layer=l, method='selected', error_mode='default', group='overall',
                     faithfulness=f, completeness=c) for l, f, c in [(11,.62,.9),(3,.85,.4),(7,.9,.5)]]

    def test_incomplete_screening_never_freezes_a_test_method(self):
        with self.assertRaisesRegex(ValueError, 'before screening'):
            pipeline.choose_layers(dict(complete=False, selected_layers=[]), self.rows())

    def test_retain_every_qualified_layer(self):
        result=pipeline.choose_layers(dict(complete=True,selected_layers=[7,3]),self.rows())
        self.assertEqual(result['evaluation_layers'],[3,7])
        self.assertFalse(result['exploratory_fallback'])

    def test_no_passed_layer_remains_empty_with_separate_exploratory_choice(self):
        decision=dict(complete=True,selected_layers=[])
        result=pipeline.choose_layers(decision,self.rows())
        self.assertEqual(decision['selected_layers'],[])
        self.assertEqual(result['qualified_layers'],[])
        self.assertEqual(result['evaluation_layers'],[7])
        self.assertTrue(result['exploratory_fallback'])

    def test_development_ties_use_residual_then_layer(self):
        rows=self.rows()
        rows[0].update(faithfulness=.9,completeness=.5)
        self.assertEqual(pipeline.choose_layers(dict(complete=True,selected_layers=[]),rows)['evaluation_layers'],[7])
        rows[0]['completeness']=.1
        self.assertEqual(pipeline.choose_layers(dict(complete=True,selected_layers=[]),rows)['evaluation_layers'],[11])

    def test_missing_or_nonfinite_evidence_is_not_silently_used(self):
        rows=self.rows()
        for row in rows:row['faithfulness']='nan'
        with self.assertRaisesRegex(ValueError,'No numerically valid'):
            pipeline.choose_layers(dict(complete=True,selected_layers=[]),rows)


@unittest.skipUnless(importlib.util.find_spec('transformers') and importlib.util.find_spec('captum'),
                     'Run real scalar/gradient checks in the server environment')
class ActualConceptAdapterTests(unittest.TestCase):
    def setUp(self):
        import torch
        from transformers import BertConfig,BertForSequenceClassification
        from sfc_alti.concept_integrated_gradients import NUMERICS
        torch.manual_seed(42)
        cfg=BertConfig(vocab_size=32,hidden_size=8,num_hidden_layers=12,num_attention_heads=2,
            intermediate_size=16,num_labels=2,hidden_dropout_prob=0.,attention_probs_dropout_prob=0.)
        self.model=BertForSequenceClassification(cfg).eval()
        self.model.requires_grad_(False)
        class ToySAE(torch.nn.Module):
            def __init__(self):
                super().__init__();self.encoder=torch.nn.Linear(8,6);self.dict_size=6
                self.requires_grad_(False)
            def encode(self,x):return torch.relu(self.encoder(x))
        self.saes={l:ToySAE() for l in [0,7,11]}
        self.ctx=SimpleNamespace(model=self.model,tokenizer=SimpleNamespace(mask_token_id=4),saes=self.saes,
            sets={'selected':{str(l):[0,1] for l in self.saes},'activation_matched':{str(l):[2,3] for l in self.saes}},
            weights={str(l):{'coefficients':{'0':[.3,-.7],'1':[-.2,.8]}} for l in self.saes},
            numerics=NUMERICS,validation_layers=[0,7])
        self.word=self.model.get_input_embeddings()(torch.tensor([[1,6,9,2]])).detach().requires_grad_(True)

    def test_single_layer11_is_exact_existing_objective_and_gradient(self):
        import torch
        from sfc_alti.concept_integrated_gradients import ConceptIG
        self.ctx.validation_layers=[11]
        engine,_=pipeline.make_engine(self.ctx)
        original=ConceptIG(self.model,self.ctx.tokenizer,self.saes[11],[0,1],[2,3],self.ctx.weights['11'],self.ctx.numerics)
        a=engine.target(self.word,[0,1],[.3,-.7]);b=original.target(self.word,[0,1],[.3,-.7])
        self.assertTrue(torch.equal(a,b))
        self.assertTrue(torch.equal(torch.autograd.grad(a.sum(),self.word)[0],torch.autograd.grad(b.sum(),self.word)[0]))

    def test_joined_weighted_objective_and_gradient_match_mean_of_components(self):
        import torch
        engine,parts=pipeline.make_engine(self.ctx)
        for target in [0,1]:
            a=engine.target(self.word,engine.ids['selected'],engine.weights['coefficients'][str(target)])
            b=sum(p.target(self.word,p.ids['selected'],p.weights['coefficients'][str(target)]) for p in parts.values())/len(parts)
            torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-6)
            torch.testing.assert_close(torch.autograd.grad(a.sum(),self.word)[0],
                torch.autograd.grad(b.sum(),self.word)[0],atol=1e-6,rtol=1e-6)

    def test_joined_unweighted_and_matched_objectives_preserve_feature_order(self):
        import torch
        engine,parts=pipeline.make_engine(self.ctx)
        for kind in ['selected','matched']:
            a=engine.target(self.word,engine.ids[kind],[1.]*len(engine.ids[kind]))
            b=sum(p.target(self.word,p.ids[kind],[1.]*len(p.ids[kind])) for p in parts.values())
            torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-6)



if __name__=='__main__':unittest.main(verbosity=2)
