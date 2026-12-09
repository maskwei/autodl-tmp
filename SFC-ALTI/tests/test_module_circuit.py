"""Module-aware circuit unit tests on the 2-layer fixture BERT with random SAEs.

These are SOFTWARE tests (synthetic random weights); they are not research
results.  Run from SFC-ALTI/:  python -m unittest tests.test_module_circuit -v
"""
import unittest
import torch
from dictionary_learning.dictionary import AutoEncoder
from sfc_alti.bert_module_graph import forward_gate,reference_states,zero_states
from sfc_alti.bert_module_attribution import choose_features,make_nodes,direct_edges
from sfc_alti import module_circuit_validation as V
from sfc_alti.edge_calibration import replay_edges
from .helpers import fixture


def setup():
    config,model,tok,meta,row,batch,_=fixture()
    torch.manual_seed(11)
    saes={l:AutoEncoder(model.config.hidden_size,64).eval().requires_grad_(False) for l in range(model.config.num_hidden_layers)}
    for s in saes.values():
        with torch.no_grad():s.encoder.bias.add_(.05)       # some active features
    graph,values,grads,gate=forward_gate(model,saes,batch,0)
    T=batch['input_ids'].shape[1];g=torch.Generator().manual_seed(3)
    refs=[]
    for _ in range(4):
        ids=batch['input_ids'].clone()
        ids[0,1:T-1]=torch.randint(5,model.config.vocab_size,(T-2,),generator=g)
        refs.append({'input_ids':ids,'attention_mask':torch.ones_like(ids)})
    reference=reference_states(model,saes,refs,0,graph.target)
    return model,saes,batch,graph,values,grads,gate,reference


class TestModuleCircuit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model,cls.saes,cls.batch,cls.graph,cls.values,cls.grads,cls.gate,cls.reference=setup()
        g=cls.graph
        cls.chosen=choose_features(g,cls.values,cls.grads,cls.reference,(),per_layer=4,per_position=1,upstream=3)
        cls.nodes,cls.by_site=make_nodes(g,cls.values,cls.grads,cls.reference,'fx',cls.chosen,'mean test')
        cls.edges,_,_=direct_edges(g,cls.values,cls.grads,cls.reference,cls.by_site,'mean test',keep_evidence=False)

    def test_forward_equivalence_and_noop(self):
        self.assertTrue(self.gate['passed'],{k:v for k,v in self.gate['comparisons'].items() if not v['passed']})

    def test_reference_shapes_and_clean_not_equal(self):
        for k,v in self.values.items():self.assertEqual(tuple(v.shape),tuple(self.reference[k].shape),k)
        self.assertGreater(float((self.reference['L0.attention_add']-self.values['L0.attention_add']).abs().max()),0)

    def test_zero_reference_reproduces_layernorm_degeneracy(self):
        zero=zero_states(self.values)
        nodes,by=make_nodes(self.graph,self.values,self.grads,zero,'fx',self.chosen,'zero')
        edges,_,_=direct_edges(self.graph,self.values,self.grads,zero,by,'zero',keep_evidence=False)
        ln=[e for e in edges if e['source_type']=='residual_add' and e['target_type']=='layernorm' and e['metric_sensitive_target']]
        self.assertTrue(ln)
        self.assertLess(max(abs(e['edge_ie_first_order']) for e in ln),1e-4)
        d=V.reference_diagnostics(self.graph,self.values,self.grads,zero,nodes,edges)
        self.assertFalse(d['residual_branches_not_cancelling'],d)

    def test_mean_reference_fixes_layernorm_and_residual(self):
        d=V.reference_diagnostics(self.graph,self.values,self.grads,self.reference,self.nodes,self.edges)
        # The random classifier sets an arbitrary margin/gradient scale. Test
        # removal of the radial degeneracy relative to the zero-reference
        # response; the production 1e-4 magnitude gate is a separate criterion.
        mean_response=d['configured_reference_max_abs_exact']
        zero_response=d['zero_reference_max_abs_first_order']
        self.assertIsNotNone(mean_response)
        self.assertIsNotNone(zero_response)
        self.assertTrue(torch.isfinite(torch.tensor([mean_response,zero_response])).all())
        self.assertGreater(mean_response,100*zero_response,d)
        self.assertEqual(d['layernorm_nondegenerate'],mean_response>1e-4)
        self.assertTrue(d['residual_additive'],d['residual_additivity_max_error'])
        self.assertTrue(d['residual_branches_not_cancelling'],d['residual_branch_cancellation_median'])

    def test_linear_edges_exact_equals_first_order(self):
        lin=[e for e in self.edges if e['operator_linear_in_parent']]
        self.assertTrue(lin)
        self.assertTrue(all(e['edge_ie_signed']==e['edge_ie_first_order'] for e in lin))
        nonlin=[e for e in self.edges if not e['operator_linear_in_parent'] and e['edge_ie_abs']>1e-6]
        self.assertTrue(any(abs(e['linearization_gap'])>0 for e in nonlin))

    def test_structural_dependencies(self):
        cross={(e['source_type'],e['target_type']) for e in self.edges
               if e['source_position'] is not None and e['target_position'] is not None and e['source_position']!=e['target_position']}
        self.assertEqual(cross,{('attention_key','attention_scores'),('attention_value','attention_head')})
        heads=[e for e in self.edges if e['source_head'] is not None and e['target_head'] is not None]
        self.assertTrue(all(e['source_head']==e['target_head'] for e in heads))
        order={o.name:i for i,o in enumerate(self.graph.operations)}
        self.assertTrue(all(e['source_site'] in self.graph.by_name[e['target_site']].parents and
                            order[e['source_site']]<order[e['target_site']] for e in self.edges))

    def test_local_numerical_checks(self):
        r=V.local_edge_checks(self.graph,self.values,self.grads,self.reference,self.nodes,self.edges,ig_steps=32)
        bad=[c for c in r['checks'] if not c['passed']]
        self.assertFalse(bad,bad[:2])
        for f in ['attention','mlp','residual','layernorm']:self.assertIn(f,r['families_covered'])

    def test_node_interventions(self):
        r=V.node_interventions(self.graph,self.values,self.grads,self.reference,self.nodes,self.batch)
        bad=[c for c in r['checks'] if not c['passed']]
        self.assertFalse(bad,bad[:2])

    def test_edge_replay_semantics(self):
        clean=float(self.values['margin'])
        self.assertAlmostEqual(float(replay_edges(self.graph,self.reference,[],self.nodes)['margin']),clean,places=5)
        # Blocking the single classifier->margin path edge equals evaluating margin on reference logits.
        e=[x for x in self.edges if x['target_site']=='margin'][0]
        v=replay_edges(self.graph,self.reference,[e],self.nodes)
        ref=self.reference['logits'][0];t=self.graph.target
        self.assertAlmostEqual(float(v['margin']),float(ref[t]-ref[1-t]),places=5)

    def test_edge_level_faithfulness_bounds(self):
        r=V.edge_circuit_faithfulness(self.graph,self.values,self.nodes,self.edges,self.reference,fractions=(1.,),random_repeats=1)
        top=r['budgets'][0]['top']
        # Keeping every nonzero sensitive edge; blocked zero-IE edges may still move
        # the target slice orthogonally to the clean gradient (second order).
        if top['normalization_valid']:self.assertLess(abs(top['faithfulness']-1.),.05)

    def test_single_edge_interventions_run(self):
        r=V.edge_interventions(self.graph,self.values,self.nodes,self.edges,self.reference,per_family=2)
        self.assertTrue(r['single_edge'])


if __name__=='__main__':
    unittest.main()
