import types
import unittest
import torch
from dictionary_learning.dictionary import AutoEncoder
from sfc_alti.feature_conditioned_alti import local_feature_decomposition,feature_conditioned_alti
from sfc_alti.sfc_gated_alti import gated_alti

class TestFeatureConditioning(unittest.TestCase):
    def test_relu_bias_completeness_and_encoder_decoder_separation(self):
        sae=AutoEncoder(3,4).eval().requires_grad_(False)
        with torch.no_grad():
            sae.bias.copy_(torch.tensor([.2,-.1,.3]))
            sae.encoder.weight.copy_(torch.tensor([[1.,-2.,.5],[-.4,.2,1.1],[1.,0.,0.],[-1.,0.,0.]]))
            sae.encoder.bias.copy_(torch.tensor([-.8,.3,1.,-1.]))
        transformed=torch.tensor([[.2,.3,-.4],[-.1,.2,.5],[.4,-.2,.1]])
        bias=torch.tensor([.1,-.2,.3]);y=transformed.sum(0)+bias
        a=local_feature_decomposition(transformed,bias,y,sae,[0,1,2,3])
        torch.testing.assert_close(a['components'].sum(0)+a['bias_activation'],sae.encode(y))
        with torch.no_grad():sae.decoder.weight.copy_(torch.randn_like(sae.decoder.weight)*7)
        b=local_feature_decomposition(transformed,bias,y,sae,[0,1,2,3])
        torch.testing.assert_close(a['components'],b['components'],atol=0,rtol=0)
    def test_d1_is_not_cancelled_by_row_normalization(self):
        alti=types.SimpleNamespace(scores=torch.tensor([.6,.3,.1]),rollout=torch.eye(3).unsqueeze(0))
        nodes=[{'layer':0,'token_position':2,'feature_id':1,'delta_margin':2.}]
        result=gated_alti(alti,nodes,{'0':[1]},mix=.75)
        self.assertEqual(int(result['scores'].argmax()),2)
        scaled=gated_alti(alti,[nodes[0]|{'delta_margin':20.}],{'0':[1]},mix=.75)
        torch.testing.assert_close(result['scores'],scaled['scores'])
    def test_d2_signed_effect_allocation_scale_and_bias_bucket(self):
        sae=AutoEncoder(2,2).eval().requires_grad_(False)
        with torch.no_grad():
            sae.bias.zero_();sae.encoder.weight.copy_(torch.eye(2));sae.encoder.bias.fill_(.3)
        transformed=torch.tensor([[[[.2,.1],[.1,.3]],[[.3,.2],[.1,.4]]]])
        bias=torch.tensor([[[.1,.2],[.2,.1]]]);y=transformed.sum(2)+bias
        alti=types.SimpleNamespace(scores=torch.tensor([.7,.3]),rollout=torch.eye(2).unsqueeze(0),
                                  transformed=transformed,bias=bias,hook_activations=y)
        f=sae.encode(y[0,0])
        nodes=[{'layer':0,'token_position':0,'feature_id':0,'feature_activation':float(f[0]),
                'reference_activation':0.,'delta_margin':.2},
               {'layer':0,'token_position':0,'feature_id':1,'feature_activation':float(f[1]),
                'reference_activation':0.,'delta_margin':-.1}]
        result=feature_conditioned_alti(alti,{0:sae},nodes,{'0':[0,1]})
        self.assertNotIn('fallback',result)
        self.assertLess(result['effect_allocation_abs_error'],1e-6)
        self.assertAlmostEqual(float(result['signed_scores'].sum())+result['bias_effect_unassigned'],result['causal_effect_sum_normalized'],places=5)
        scaled=feature_conditioned_alti(alti,{0:sae},[n|{'delta_margin':n['delta_margin']*10} for n in nodes],{'0':[0,1]})
        torch.testing.assert_close(result['scores'],scaled['scores'],atol=2e-6,rtol=2e-5)

    def test_d2_previous_layer_propagation_orientation(self):
        sae=AutoEncoder(2,2).eval().requires_grad_(False)
        with torch.no_grad():
            sae.bias.zero_();sae.encoder.weight.copy_(torch.eye(2));sae.encoder.bias.fill_(.2)
        transformed=torch.tensor([[[[.3,.1],[.2,.4]],[[.1,.2],[.3,.2]]]])
        bias=torch.full((1,2,2),.1);y=transformed.sum(2)+bias
        local=types.SimpleNamespace(scores=torch.tensor([.5,.5]),rollout=torch.eye(2).unsqueeze(0),
                                    transformed=transformed,bias=bias,hook_activations=y)
        f=sae.encode(y[0,0])
        nodes=[{'layer':0,'token_position':0,'feature_id':0,'feature_activation':float(f[0]),
                'reference_activation':0.,'delta_margin':.3}]
        direct=feature_conditioned_alti(local,{0:sae},nodes,{'0':[0]})
        previous=torch.tensor([[.8,.2],[.3,.7]])
        multilayer=types.SimpleNamespace(scores=torch.tensor([.5,.5]),
            rollout=torch.stack([previous,previous]),transformed=transformed.expand(2,-1,-1,-1),
            bias=bias.expand(2,-1,-1),hook_activations=y.expand(2,-1,-1))
        upstream_nodes=[node|{'layer':1} for node in nodes]
        propagated=feature_conditioned_alti(multilayer,{1:sae},upstream_nodes,{'1':[0]})
        torch.testing.assert_close(propagated['signed_scores'],direct['signed_scores']@previous,atol=2e-6,rtol=2e-5)
        self.assertLess(propagated['effect_allocation_abs_error'],1e-6)
