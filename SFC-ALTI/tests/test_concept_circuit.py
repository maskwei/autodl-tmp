"""Concept-circuit and v2 faithfulness unit tests (2-layer fixture BERT, random SAEs).

SOFTWARE tests on synthetic weights, not research results.
Run from SFC-ALTI/:  python -m unittest tests.test_concept_circuit -v
"""
import unittest
import torch
from dictionary_learning.dictionary import AutoEncoder
from sfc_alti.bert_module_graph import forward_gate,reference_states
from sfc_alti.bert_module_attribution import choose_features,make_nodes,direct_edges
from sfc_alti import module_circuit_validation as V
from sfc_alti import concept_circuit as C
from .helpers import fixture


class TestConceptCircuit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config,model,tok,meta,row,batch,_=fixture()
        torch.manual_seed(11)
        saes={l:AutoEncoder(model.config.hidden_size,64).eval().requires_grad_(False) for l in range(model.config.num_hidden_layers)}
        for s in saes.values():
            with torch.no_grad():s.encoder.bias.add_(.05)
        g,values,grads,gate=forward_gate(model,saes,batch,0)
        T=batch['input_ids'].shape[1];gen=torch.Generator().manual_seed(3);refs=[]
        for _ in range(4):
            ids=batch['input_ids'].clone();ids[0,1:T-1]=torch.randint(5,model.config.vocab_size,(T-2,),generator=gen)
            refs.append({'input_ids':ids,'attention_mask':torch.ones_like(ids)})
        ref=reference_states(model,saes,refs,0,g.target)
        last=g.last;z=values[f'L{last}.features'].detach()[0,0]
        cls.active=int(z.argmax());cls.inactive=int((z==0).nonzero()[0]) if bool((z==0).any()) else None
        force=[(last,0,cls.active)]+([(last,0,cls.inactive)] if cls.inactive is not None else [])
        chosen=choose_features(g,values,grads,ref,(),per_layer=3,per_position=1,upstream=2,force=force)
        nodes,by=make_nodes(g,values,grads,ref,'fx',chosen,'mean test')
        edges,_,_=direct_edges(g,values,grads,ref,by,'mean test',keep_evidence=False)
        # A class __dict__ is a read-only mappingproxy: assign attributes explicitly.
        for k,v in dict(g=g,values=values,grads=grads,ref=ref,nodes=nodes,by=by,edges=edges,last=last).items():
            setattr(cls,k,v)
        cls.concept=C.concept_node(nodes,cls.active,last,0)

    def test_forced_nodes_exist_even_inactive(self):
        self.assertIsNotNone(self.concept)
        self.assertIn('forced_target',self.concept['selection_reasons'])
        if self.inactive is not None:
            n=C.concept_node(self.nodes,self.inactive,self.last,0)
            self.assertIsNotNone(n);self.assertEqual(n['activation_norm'],0.)

    def test_edge_classes(self):
        cls={(e['source_type'],e['target_type']):V.edge_class(e) for e in self.edges}
        self.assertIsNone(cls[('residual_add','layernorm')])
        self.assertIsNone(cls[('mlp_dense','mlp_gelu')])
        self.assertEqual(cls[('error','reconstruction')],'sae_error')
        self.assertTrue(all(V.edge_class(e) is None for e in self.edges if e['target_site'] in V.OUTPUT_CHAIN))
        skips={V.edge_class(e) for e in self.edges if e['source_type']=='residual_skip'}
        self.assertEqual(skips,{'residual_skip_attention','residual_skip_mlp'})

    def test_invariants(self):
        inv=V.faithfulness_invariants(self.g,self.values,self.nodes,self.edges,self.ref,[self.concept])
        self.assertTrue(inv['passed'],inv)

    def test_v2_full_budget_sanity_and_complement(self):
        sel=[e['edge_id'] for e in self.edges if V.edge_class(e) and e['metric_sensitive_target']]
        r=V.edge_circuit_faithfulness_v2(self.g,self.values,self.nodes,self.edges,self.ref,{'any':sel},(1.,),2,0,[self.concept])
        row=r['rankings']['any'][0];top=row['top']
        if top['normalization_valid']:
            self.assertAlmostEqual(top['faithfulness'],1.,places=4)
            self.assertAlmostEqual(top['complement_retained_fraction'],0.,places=4)
            self.assertAlmostEqual(row['random_mean_faithfulness'],1.,places=4)
        self.assertTrue(row['random_exact_stratum_match'])

    def test_v2_random_matches_composition(self):
        sel=[e['edge_id'] for e in sorted([e for e in self.edges if V.edge_class(e) and e['metric_sensitive_target']],key=lambda e:-e['edge_ie_abs'])]
        r=V.edge_circuit_faithfulness_v2(self.g,self.values,self.nodes,self.edges,self.ref,{'top':sel},(.1,),2,0,[self.concept])
        row=r['rankings']['top'][0]
        for x in row['random']:self.assertEqual(x['composition'],row['top']['composition'])

    def test_legacy_zero_mechanism(self):
        d=V.diagnose_legacy_faithfulness(self.g,self.values,self.nodes,self.edges,self.ref,None,(.01,.05),3,0)
        self.assertTrue(d['blocking_one_output_edge_equals_empty'])
        for b in d['budgets']:
            for r in b['random']:
                if not r['contains_logits_to_margin_edge']:self.assertTrue(r['equals_empty_exactly'])
            if b['top_contains_logits_to_margin_edge']:self.assertTrue(b['complement_equals_empty_exactly'])

    def test_concept_edges_paths_and_path_patching(self):
        ie,gc,_=C.concept_edges(self.g,self.values,self.ref,self.by,self.edges,self.concept,'mean test')
        self.assertTrue(ie)
        order={o.name:i for i,o in enumerate(self.g.operations)}
        paths=C.widest_paths(self.nodes,self.edges,ie,self.concept['node_id'],order,self.last,5)
        byid={e['edge_id']:e for e in self.edges};lookup={n['node_id']:n for n in self.nodes}
        for p in paths:
            es=[byid[i] for i in p['path_edge_ids']]
            self.assertEqual(es[-1]['target_node_id'],self.concept['node_id'])
            self.assertTrue(all(a['target_node_id']==b['source_node_id'] for a,b in zip(es,es[1:])))
        # single-edge path LN -> concept: path patching == exact-local concept IE of that edge
        e=next(e for e in self.edges if e['target_node_id']==self.concept['node_id'])
        r=C.path_specific_effect(self.g,self.values,self.ref,lookup,[e],self.concept,self.grads)
        self.assertAlmostEqual(r['concept_patch_minus_clean'],ie.get(e['edge_id'],0.),places=5)

    def test_readout_cut_is_flagged(self):
        ro=V.readout_edges(self.edges,self.g,0)
        self.assertEqual({V.edge_class(e) for e in ro},{'residual_main_mlp','residual_skip_mlp'})
        sel=[e['edge_id'] for e in self.edges if V.edge_class(e) and e['metric_sensitive_target']]
        r=V.edge_circuit_faithfulness_v2(self.g,self.values,self.nodes,self.edges,self.ref,{'any':sel},(1.,),1,0,[self.concept])
        top=r['rankings']['any'][0]['top']
        self.assertTrue(top['complement_cuts_readout']);self.assertTrue(top['complement_equals_empty_exactly'])
        self.assertFalse(top['kept_cuts_readout'])
        self.assertGreaterEqual(r['normalization_minimum_denominator'],.1)

    def test_pick_fraction_never_full_budget(self):
        from sfc_alti.concept_circuit_report import pick_fraction
        row=lambda f,m:{'fraction':f,'top':{'mean':m}}
        agg={'curves':{'concept_top':[row(.1,.2),row(.5,.4),row(1.,1.)]}}
        self.assertEqual(pick_fraction(agg,[.1,.5,1.],.8),.5)
        agg={'curves':{'concept_top':[row(.1,.9),row(.5,.95),row(1.,1.)]}}
        self.assertEqual(pick_fraction(agg,[.1,.5,1.],.8),.1)

    def test_summary_graph_is_not_adjacency(self):
        s=C.concept_total_effects(self.g,self.values,self.ref,self.by,self.concept,[0])
        self.assertTrue(all(not r['is_direct_dependency'] for r in s))


if __name__=='__main__':
    unittest.main()
