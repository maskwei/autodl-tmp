"""Adaptive (lazy) concept tracing: software tests on the 2-layer fixture BERT with
random 64-coordinate SAEs.  NOT research results.

Run from SFC-ALTI/:  python -m unittest tests.test_adaptive_tracing -v
"""
import unittest
import torch
from dictionary_learning.dictionary import AutoEncoder
from sfc_alti.bert_module_graph import forward_gate, reference_states
from sfc_alti.bert_module_attribution import make_nodes, direct_edges, depends
from sfc_alti import adaptive_tracing as A
from .helpers import fixture


def grid_index(node):
    if node['layout'] == 'global':
        return (0,)
    if node['layout'] == 'head':
        return (node['head_id'], node['position'])
    if node['node_type'] == 'feature':
        return (node['position'], node['feature_id'])
    return (node['position'],)


class TestAdaptiveTracing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config, model, tok, meta, row, batch, _ = fixture()
        torch.manual_seed(11)
        L = model.config.num_hidden_layers
        saes = {l: AutoEncoder(model.config.hidden_size, 64).eval().requires_grad_(False) for l in range(L)}
        for s in saes.values():
            with torch.no_grad():
                s.encoder.bias.add_(.05)
        g, values, grads, gate = forward_gate(model, saes, batch, 0)
        T = batch['input_ids'].shape[1]
        gen = torch.Generator().manual_seed(3); refs = []
        for _ in range(4):
            ids = batch['input_ids'].clone(); ids[0, 1:T - 1] = torch.randint(5, model.config.vocab_size, (T - 2,), generator=gen)
            refs.append({'input_ids': ids, 'attention_mask': torch.ones_like(ids)})
        ref = reference_states(model, saes, refs, 0, g.target)
        last = g.last
        z = values[f'L{last}.features'].detach()[0, 0]
        ids = [int(i) for i in z.topk(3).indices]
        concepts = A.select_concepts(values, grads, ref, ids, last, 0, 'grad')
        assert concepts, 'fixture has no active concept at CLS'
        metric = A.concept_metric(values, concepts, last)
        mg = A.metric_gradients(values, metric)
        gold = A.trace(g, values, ref, mg, concepts, A.TraceConfig.gold('native'), 'fx')
        frozen = A.trace(g, values, ref, mg, concepts, A.TraceConfig.gold('frozen'), 'fx')
        adaptive = A.trace(g, values, ref, mg, concepts,
                           A.TraceConfig(tau_site=.9, tau_feat=.6, k_site=6, k_feat=2, k_feat_site=6, min_influence=1e-3), 'fx')
        everything = {l: [{'position': p, 'feature_id': f, 'reasons': []} for p in range(T) for f in range(64)] for l in g.layers}
        nodes, by_site = make_nodes(g, values, mg, ref, 'fx', everything, 'mean test')
        for k, v in dict(g=g, values=values, grads=grads, ref=ref, last=last, concepts=concepts, mg=mg, gold=gold,
                         frozen=frozen, adaptive=adaptive, nodes=nodes, by_site=by_site, T=T).items():
            setattr(cls, k, v)

    def test_source_mask_matches_depends(self):
        g = self.g
        checked = 0
        for op in g.operations:
            if not op.parents:
                continue
            targets = [n for n in self.by_site[op.name] if n['node_type'] != 'feature_group'][:40]
            for p in op.parents:
                pop = g.by_name[p]
                shape = A.grid_shape(pop, self.values[p])
                sources = [n for n in self.by_site[p] if n['node_type'] != 'feature_group']
                for t in targets:
                    m = A.source_mask(op, p, pop.layout, shape, op.layout, grid_index(t), 'cpu')
                    for s in sources:
                        self.assertEqual(bool(m[grid_index(s)]), depends(op, p, s, t), (op.name, p, s['node_id'], t['node_id']))
                        checked += 1
        self.assertGreater(checked, 1000)

    def test_exhaustive_edges_equal_direct_edges(self):
        """Every traced edge value = direct_edges' exact-local value under the same metric."""
        edges, _, _ = direct_edges(self.g, self.values, self.mg, self.ref, self.by_site, 'mean test', keep_evidence=False)
        direct = {(e['source_node_id'], e['target_node_id']): e['edge_ie_signed'] for e in edges}
        rec = A.circuit_records(self.gold, self.g, self.values, self.mg, self.ref)
        kept = {n['node_id'] for n in rec['nodes']}
        self.assertTrue(rec['edges'])
        for e in rec['edges']:
            key = (e['source_node_id'], e['target_node_id'])
            self.assertIn(key, direct)
            self.assertAlmostEqual(e['edge_ie_signed'], direct[key], delta=1e-5 + 1e-4 * abs(direct[key]))
            if e['operator_linear_in_parent'] and e['edge_ie_first_order'] is not None:
                self.assertAlmostEqual(e['edge_ie_first_order'], e['edge_ie_signed'], places=6)
        traced = {(e['source_node_id'], e['target_node_id']) for e in rec['edges']}
        missing = [k for k, v in direct.items() if k[1] in kept and abs(v) > 1e-6 and k not in traced]
        self.assertEqual(missing, [], 'nonzero direct edges into kept targets missing from the exhaustive trace')

    def test_conservation(self):
        for res in (self.gold, self.frozen):
            self.assertLess(abs(res['conservation_residual']), 1e-6, res['label'])
            self.assertGreater(res['boundary_influence'], 0.)

    def test_frozen_traces_only_ov(self):
        qk = ('.q', '.k', '.scores', '.masked_scores', '.probabilities')
        self.assertTrue(any(s.endswith(qk) for s in self.gold['influence']))
        self.assertFalse(any(s.endswith(qk) for s in self.frozen['influence']))

    def test_adaptive_is_bounded_by_gold(self):
        cmp = A.compare_to_gold(self.adaptive, self.gold)
        for v in cmp['sites'].values():
            self.assertGreaterEqual(v['recall'], -1e-12); self.assertLessEqual(v['recall'], 1 + 1e-9)
        for site, tidx in self.adaptive['kept'].items():
            if not tidx.numel() or site == self.gold['seed_site']:
                continue
            gold_vals = self.gold['influence'][site][tuple(tidx.t())]
            # same normalised weights, subset of the targets -> never more influence (fp tolerance only)
            self.assertTrue(bool((self.adaptive['kept_influence'][site] <= gold_vals * (1 + 1e-5) + 1e-12).all()), site)
            self.assertTrue(bool((gold_vals > 0).all()), site)
        self.assertLessEqual(self.adaptive['cost']['local_backward'], self.gold['cost']['local_backward'])
        self.assertLessEqual(self.adaptive['boundary_influence'], self.gold['boundary_influence'] + 1e-12)
        s = A.summary(self.adaptive)
        for l, k in s['kept_features_by_layer'].items():
            self.assertLessEqual(k, 6)

    def test_faithfulness_endpoints(self):
        lower = [l for l in self.g.layers if l < self.last]
        every_feature = {l: {p: list(range(64)) for p in range(self.T)} for l in lower}
        for err in (None, {l: set(range(self.T)) for l in lower}):
            res = A.evaluate_circuits(self.g, self.values, self.ref, self.concepts, {'all': every_feature, 'none': {}}, lower, err)
            self.assertAlmostEqual(res['full']['M_C'], res['clean']['M_C'], places=5)
            for key in ('M_C', 'margin'):
                self.assertAlmostEqual(res['circuits']['all'][key], res['full'][key], places=5)
                if err is None:
                    self.assertAlmostEqual(res['circuits']['none'][key], res['empty'][key], places=5)
                if res['normalization_valid'][key]:
                    F = 'F_C' if key == 'M_C' else 'F_margin'
                    self.assertAlmostEqual(res['circuits']['all'][F], 1., places=4)
                    if err is None:
                        self.assertAlmostEqual(res['circuits']['none'][F], 0., places=4)
        clean = A.run_feature_circuit(self.g, self.values, self.ref, self.g.layers,
                                      {l: {p: list(range(64)) for p in range(self.T)} for l in self.g.layers})
        self.assertTrue(torch.allclose(clean['margin'], self.values['margin'].detach(), atol=1e-6))

    def test_baselines_respect_budget(self):
        lower = [l for l in self.g.layers if l < self.last]
        keep = A.keep_from_trace(self.adaptive, lower)
        budget = {l: {p: len(fs) for p, fs in m.items()} for l, m in keep.items()}
        keeps = A.baseline_keeps(self.values, self.ref, self.grads, self.mg, budget, lower, self.gold, seed=0, repeats=2)
        for name in ['top_ie_concept', 'top_ie_margin', 'gold_budget']:
            for l, m in keeps[name].items():
                for p, fs in m.items():
                    self.assertEqual(len(fs), budget[l][p], (name, l, p))
        for l, m in keeps['top_ie_margin_layer'].items():
            self.assertEqual(sum(map(len, m.values())), sum(budget[l].values()))
        res = A.evaluate_circuits(self.g, self.values, self.ref, self.concepts, {'traced': keep} | keeps, lower,
                                  A.errors_from_trace(self.adaptive, self.g.layers))
        self.assertIn('traced', res['circuits'])

    def test_record_ids_match_make_nodes(self):
        ids = {n['node_id'] for n in self.nodes}
        rec = A.circuit_records(self.adaptive, self.g, self.values, self.mg, self.ref)
        self.assertTrue(rec['nodes'])
        for n in rec['nodes']:
            self.assertIn(n['node_id'], ids)


if __name__ == '__main__':
    unittest.main()
