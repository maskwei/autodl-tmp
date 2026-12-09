#!/usr/bin/env python3
"""Part 2: top-down, concept-rooted feature circuits on the TopK SAE stack.

Ideas from "Circuit Tracing" (attribution graphs with a frozen local replacement model,
error nodes, influence pruning, interventions, inactive features) adapted to BERT + per-layer
SAEs; circuit QUALITY = SFC faithfulness / completeness (real model, mean ablation, Figure-3
normalisation), the Circuit-Tracing structural scores are secondary diagnostics.

Stages
  build   development rows (concept_pipeline/<run>/dev_samples.json), per sample:
          frozen-model exactness, attribution graph (exact additive edges), influence,
          pruning sweep, structural scores, module routes of the kept edges, three-level
          interventions (graph-linear / local replacement / real model), attention-pattern
          (QK) importance and QK feature attribution, inactive-concept explanations,
          SFC faithfulness / completeness of the graph circuits vs equal-budget baselines and
          the Part-1 per-layer concept sets, official-implementation cross-check.
          Cross-layer spans mask SAE layers s..10 for the concept root (the Layer-11 read-out
          is never masked; A.span_layers) and s..11 for the margin root.  Runs before v2
          masked s..11 for both, which made the concept-root F/C trivial.
  tokens  official SST-2 test first 1000 (the ALTI / Concept-IG rows): token scores from the
          graph (exact frozen total, all feature paths, pruned circuit paths) evaluated with
          the official ALTI Comp/Suff evaluator.
  report  tables, figures, summary.md (+ paired comparison with ALTI and Concept IG).

Inputs (Part 1, unchanged): results/bert_topk/bert_sst2/<set>/concept_pipeline/<pipeline-run>/
  layers/layer_11/causal_selection.json (concepts), concept_ig/frozen_causal_weights.json
  (class-conditional weights), layers/layer_XX/reference.pt (position/role means),
  layers/layer_XX/causal_selection.json (Part-1 per-layer sets), dev_samples.json.
Outputs: results/bert_topk/bert_sst2/<set>/circuit_graphs/<run-id>/

Run from the workspace root:
    python SFC-ALTI/scripts/run_circuit_graph.py --sae-set topk_k64_x16 --stage build --samples 32
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sfc_concept_ig_workflow as wf          # noqa: E402  (offline env, official evaluator adapter)
import bert_figure3_validation as figure3     # noqa: E402
import numpy as np                            # noqa: E402
import torch                                  # noqa: E402
from sfc_alti.io_utils import read_json, write_json, canonical_hash, bootstrap_ci   # noqa: E402
from sfc_alti.model_loader import load_model, encode                                # noqa: E402
from sfc_alti.data_loader import text_hash                                          # noqa: E402
from sfc_alti.topk_sae import load_any_sae, sae_set_root, completion_path           # noqa: E402
from sfc_alti import attribution_graph as A                                         # noqa: E402

BASE = ROOT / 'results' / 'bert' / 'bert_sst2'
STAGES = ['build', 'tokens', 'report']
CODE = ['scripts/run_circuit_graph.py', 'sfc_alti/attribution_graph.py', 'sfc_alti/topk_sae.py']
TOKEN_METHODS = ['graph_total', 'graph_feature_paths', 'graph_circuit']


def say(x):
    print(time.strftime('%H:%M:%S ') + str(x), flush=True)


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


class Runner:
    def __init__(self, args):
        self.args = args
        manifest = read_json(BASE / 'manifest.json')
        cfg = dict(manifest['config'])
        cfg['activation_floor'] = float(cfg['activation_floor'])
        cfg['revision'] = manifest['model']['resolved_revision']
        cfg['device'] = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
        self.cfg = cfg
        self.model, self.tokenizer, self.metadata = load_model(cfg)
        if self.metadata['model_fingerprint'] != manifest['model']['model_fingerprint']:
            raise ValueError('frozen classifier differs from the manifest')
        self.set_dir = sae_set_root(BASE, args.sae_set)
        self.pipe = self.set_dir / 'concept_pipeline' / args.pipeline_run
        if not self.pipe.exists():
            raise FileNotFoundError(f'Part-1 pipeline run not found: {self.pipe}')
        self.completions = {l: read_json(completion_path(BASE, cfg, l, args.sae_set)) for l in range(12)}
        self.saes = {l: load_any_sae(c, self.metadata, cfg['device']) for l, c in self.completions.items()}
        weights = read_json(self.pipe / 'concept_ig' / 'frozen_causal_weights.json')
        sel = read_json(self.pipe / 'layers' / 'layer_11' / 'causal_selection.json')['feature_sets']['selected']['11']
        if [int(f) for f in weights['feature_ids']] != [int(f) for f in sel]:
            raise ValueError('frozen weights and Layer-11 selection disagree')
        self.weights = weights
        self.part1 = {}
        for l in range(12):
            p = self.pipe / 'layers' / f'layer_{l:02d}' / 'causal_selection.json'
            if p.exists():
                self.part1[l] = [int(f) for f in read_json(p)['feature_sets']['selected'][str(l)]]
        self.reference = {'layers': {}}
        for l in range(12):
            p = self.pipe / 'layers' / f'layer_{l:02d}' / 'reference.pt'
            if not p.exists():
                raise FileNotFoundError(f'{p} missing (run the Part-1 screen stage for all layers)')
            ref = torch.load(p, map_location='cpu', weights_only=True)
            self.reference['layers'][l] = ref['layers'][l]
        self.dev = read_json(self.pipe / 'dev_samples.json')
        self.out = self.set_dir / 'circuit_graphs' / args.run_id
        self.out.mkdir(parents=True, exist_ok=True)
        identity = dict(sae_set=args.sae_set, pipeline_run=args.pipeline_run, root=args.root,
                        model=self.metadata['model_fingerprint'],
                        sae_hashes={str(l): c['checkpoint_sha256'] for l, c in self.completions.items()},
                        weights_sha256=wf.file_hash(self.pipe / 'concept_ig' / 'frozen_causal_weights.json'),
                        node_thresholds=args.node_thresholds, edge_threshold=args.edge_threshold, span_starts=args.span_starts,
                        single_layers=args.single_layers, interventions=args.interventions, seed=args.seed,
                        token_node_threshold=args.token_node_threshold)
        path = self.out / 'identity.json'
        if path.exists() and read_json(path) != identity:
            raise SystemExit(f'{path} differs (SAE set, Part-1 run or method settings changed): use a new --run-id')
        write_json(path, identity)

    # ------------------------------------------------------------------ helpers
    def frozen(self, text):
        batch = encode(self.tokenizer, text, self.cfg, self.cfg['device'])
        with torch.no_grad():
            target = int(self.model(**batch).logits.argmax(-1))
        concepts = None
        if self.args.root == 'concept':
            concepts = list(zip([int(f) for f in self.weights['feature_ids']], self.weights['coefficients'][str(target)]))
        fb = A.FrozenBert(self.model, self.saes, batch, concepts)
        assert fb.target == target
        return fb, batch

    def tokens_of(self, batch):
        return self.tokenizer.convert_ids_to_tokens(batch['input_ids'][0].tolist())

    # ------------------------------------------------------------------ build
    def baseline_sets(self, fb, effects, layers, budget, rng):
        """Equal-budget (per layer) node sets: top |graph-linear total effect|, top activation, random."""
        out = {'top_effect': {}, 'top_activation': {}, 'random': {}}
        for l in layers:
            n = budget.get(l, 0)
            pos, feat, act = fb.feats[l]
            if n == 0 or len(pos) == 0:
                for k in out:
                    out[k][l] = []
                continue
            pairs = list(zip(pos.tolist(), feat.tolist()))
            eff = effects['feature'][l].abs().cpu()
            out['top_effect'][l] = [pairs[i] for i in eff.argsort(descending=True, stable=True)[:n].tolist()]
            out['top_activation'][l] = [pairs[i] for i in act.cpu().argsort(descending=True, stable=True)[:n].tolist()]
            out['random'][l] = rng.sample(pairs, min(n, len(pairs)))
        return out

    def sfc_block(self, fb, refs, layers, sets):
        """{method: {error_mode: conditions}} on the given intervened layers."""
        res = {}
        for name, chosen in sets.items():
            res[name] = {mode: A.circuit_conditions(fb, layers, chosen, refs, mode) for mode in ('default', 'keep')}
        return res

    def build_one(self, row, rng):
        a = self.args
        t0 = time.time()
        fb, batch = self.frozen(row['text'])
        toks = self.tokens_of(batch)
        rec = dict(sample_id=row['sample_id'], text_hash=row['text_hash'], tokens=toks, T=fb.T, target_class=fb.target,
                   margin=fb.margin, root_kind=a.root, root_value=float(fb.root),
                   active_concepts=None if fb.concepts is None else [c for c, _ in fb.concepts],
                   inactive_concepts=None if fb.concepts is None else [c for c, _ in fb.all_concepts if c not in dict(fb.concepts)])
        rec['exactness'] = fb.exactness()
        if rec['exactness']['max'] > a.exactness_tolerance:
            raise RuntimeError(f"frozen model not exact: {rec['exactness']}")
        if fb.concepts is not None and not fb.concepts:
            rec['skipped'] = 'no active concept at CLS'
            return rec
        g = A.build_graph(fb, a.batch)
        rec['graph'] = dict(n_features=g.n_feat, max_edge_residual=max(g.residual), out_residual=g.out_residual)
        infl = A.influence(g)
        effects_all = A.graph_effects(g, fb)
        rec['structural_full'] = A.structural_scores(g, infl)
        refs = A.references_for(fb, self.reference, self.tokenizer, self.cfg['max_length'], range(fb.L))
        # ---- pruning sweep, graph circuits, SFC F/C (span = A.span_layers: start..10 for the
        #      concept root, whose read-out layer 11 is never masked; start..11 for the margin root)
        sweep, keep_main, kept_main = [], None, None
        for nt in a.node_thresholds:
            keep, kept = A.prune(g, infl, nt, a.edge_threshold)
            if abs(nt - a.main_threshold) < 1e-9:
                keep_main, kept_main = keep, kept
            entry = dict(node_threshold=nt, nodes_per_layer=[int(k.sum()) for k in keep], edges=len(kept),
                         structural=A.structural_scores(g, A.influence(g, keep), keep), span={})
            for s in a.span_starts:
                layers = A.span_layers(fb, s)
                chosen = {l: [(int(fb.feats[l][0][i]), int(fb.feats[l][1][i])) for i in keep[l].nonzero().squeeze(1).tolist()] for l in layers}
                budget = {l: len(chosen[l]) for l in layers}
                sets = {'graph_circuit': chosen, **self.baseline_sets(fb, effects_all, layers, budget, rng)}
                entry['span'][str(s)] = self.sfc_block(fb, refs, layers, sets)
            sweep.append(entry)
        rec['sweep'] = sweep
        if keep_main is None:
            raise ValueError('--main-threshold must be one of --node-thresholds')
        # ---- single-layer comparison with the Part-1 concept sets (same layer, same protocol)
        single = {}
        for l in a.single_layers:
            chosen = {l: [(int(fb.feats[l][0][i]), int(fb.feats[l][1][i])) for i in keep_main[l].nonzero().squeeze(1).tolist()]}
            sets = {'graph_circuit': chosen, **self.baseline_sets(fb, effects_all, [l], {l: len(chosen[l])}, rng)}
            if l in self.part1:
                sets['part1_selected_all_positions'] = {l: self.part1[l]}
                sets['part1_selected_cls'] = {l: [(0, f) for f in self.part1[l]]}
            single[str(l)] = dict(budget=len(chosen[l]), results=self.sfc_block(fb, refs, [l], sets))
        rec['single_layer'] = single
        # ---- module routes of the kept edges (main threshold)
        top_edges = kept_main[:a.route_edges]            # kept_main is sorted by edge score
        routes = A.route_decomposition(fb, g, top_edges, a.batch)
        bad = []
        for i, (_, l, t, s, w) in enumerate(top_edges):
            tot = sum(routes.get(i, {}).values())
            if abs(tot - w) > a.route_tolerance * max(1., abs(w)):
                bad.append(dict(edge=i, weight=w, route_sum=tot))
        rec['routes'] = dict(summary=A.route_summary(top_edges, routes), route_sum_violations=bad[:20], n_violations=len(bad),
                             edges_decomposed=len(top_edges), edges_kept=len(kept_main))
        # ---- three-level interventions
        nodes = [(l, i) for l in range(fb.L) for i in range(g.n_feat[l])]
        flat = torch.cat([f.cpu() for f in infl['feature']])
        top = flat.argsort(descending=True, stable=True)[:a.interventions].tolist()
        offs = np.cumsum([0] + g.n_feat)
        picks = [('top_influence', int(np.searchsorted(offs, j, 'right') - 1), j) for j in top]
        picks = [(k, l, j - int(offs[l])) for k, l, j in picks]
        picks += [('random', l, i) for l, i in rng.sample(nodes, min(a.interventions, len(nodes)))]
        inter = []
        for kind, l, i in picks:
            p, f = int(fb.feats[l][0][i]), int(fb.feats[l][1][i])
            inter.append(dict(kind=kind, layer=l, position=p, feature_id=f, activation=float(fb.feats[l][2][i]),
                              influence=float(infl['feature'][l][i]), graph=float(effects_all['feature'][l][i]),
                              local=A.local_ablation(fb, l, p, f), real=A.real_ablation(fb, l, p, f)))
        rec['interventions'] = inter
        # ---- attention patterns (QK)
        hp = A.head_pattern_importance(fb)
        order = hp.abs().flatten().argsort(descending=True)[:a.qk_heads].tolist()
        heads = [(j // fb.H, j % fb.H) for j in order]
        rec['qk'] = dict(frozen_uniform_pattern=hp.tolist(), real_uniform_pattern=A.real_head_pattern_importance(fb, heads),
                         attribution=[A.qk_feature_attribution(fb, m, k, a.qk_top) for m, k in heads])
        # ---- inactive concepts
        if fb.concepts is not None and rec['inactive_concepts']:
            rec['inactive'] = A.inactive_explanations(fb, rec['inactive_concepts'][:a.inactive_max])
        # ---- graph export (main threshold) and token scores (diagnostic on dev rows)
        effects_keep = A.graph_effects(g, fb, keep_main)
        infl_keep = A.influence(g, keep_main)
        rec['graph_export'] = dict(node_threshold=a.main_threshold, nodes=A.node_table(g, fb, infl_keep, keep_main, toks, effects_keep),
                                   edges=A.edge_table(g, fb, kept_main[:a.export_edges], routes),
                                   edges_total=len(kept_main))
        rec['token_scores'] = dict(total=A.total_frozen_token_scores(fb).tolist(),
                                   feature_paths=(-effects_all['embedding']).tolist(),
                                   circuit=(-effects_keep['embedding']).tolist(),
                                   replacement_check=float((A.replacement_token_scores(fb) + effects_all['embedding']).abs().max()))
        rec['seconds'] = time.time() - t0
        return rec

    def official_crosscheck(self, rows):
        """Our position-masked mean ablation vs the official feature-circuits run_with_ablations
        (bert_figure3_validation.BertBridge), Part-1 Layer-11 set, margin, default error mode."""
        if 11 not in self.part1:
            return {'skipped': 'no Part-1 layer-11 set'}
        reference = {'layers': {11: self.reference['layers'][11]}}
        bridge = figure3.BertBridge(self.model, self.tokenizer, {11: self.saes[11]}, reference, self.cfg,
                                    figure3.official_functions(Path(self.cfg['sfc_root'])))
        diffs = []
        for row in rows:
            fb, batch = self.frozen(row['text'])
            refs = A.references_for(fb, self.reference, self.tokenizer, self.cfg['max_length'], [11])
            tgt = torch.tensor([fb.target], device=self.cfg['device'])
            for comp in (False, True):
                nodes = bridge.masks({'11': self.part1[11]}, 11)
                off = float(bridge.evaluate(batch, tgt, nodes, comp)[0])
                C = A.feature_mask(fb, [11], {11: self.part1[11]})
                keepf = {11: ~C[11]} if comp else C
                keepe = {11: torch.ones(fb.T, dtype=torch.bool, device=fb.x0.device) if comp else torch.zeros(fb.T, dtype=torch.bool, device=fb.x0.device)}
                ours = A.masked_root(fb, [11], keepf, keepe, refs, True)['margin']
                diffs.append(dict(sample_id=row['sample_id'], complement=comp, official=off, ours=ours, abs_diff=abs(off - ours)))
        self.model, self.tokenizer, md = load_model(self.cfg)      # nnsight wrapped the model: reload
        if md['model_fingerprint'] != self.metadata['model_fingerprint']:
            raise ValueError('classifier changed')
        return {'rows': diffs, 'max_abs_diff': max(d['abs_diff'] for d in diffs)}

    def stage_build(self):
        a = self.args
        d = self.out / 'build'
        d.mkdir(exist_ok=True)
        rows = self.dev[a.sample_offset:a.sample_offset + a.samples]
        for n, row in enumerate(rows, 1):
            path = d / f"{row['sample_id'].replace(':', '_')}.json"
            if path.exists():
                continue
            rng = random.Random(int(hashlib.sha256(f"{a.seed}:{row['sample_id']}".encode()).hexdigest()[:8], 16))
            try:
                rec = self.build_one(row, rng)
            except Exception:
                write_json(self.out / 'logs' / f"failure_build_{row['sample_id'].replace(':', '_')}.json",
                           dict(sample_id=row['sample_id'], traceback=traceback.format_exc()))
                raise
            write_json(path, rec)
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            msg = 'skipped' if rec.get('skipped') else (f"exact {rec['exactness']['max']:.1e} edge-res {rec['graph']['max_edge_residual']:.1e} "
                                                        f"kept {sum(rec['sweep'][a.node_thresholds.index(a.main_threshold)]['nodes_per_layer'])} "
                                                        f"{rec['seconds']:.0f}s")
            say(f'BUILD {n}/{len(rows)} {row["sample_id"]} T={rec["T"]} {msg}')
        cpath = self.out / 'official_crosscheck.json'
        if not cpath.exists() and a.crosscheck > 0:
            say('official run_with_ablations cross-check ...')
            res = self.official_crosscheck(rows[:a.crosscheck])
            write_json(cpath, res)
            say(f"CROSSCHECK max |official - ours| = {res.get('max_abs_diff')}")
        say('BUILD_COMPLETE')

    # ------------------------------------------------------------------ tokens
    def test_rows(self):
        from datasets import Dataset
        cache = ROOT / 'cache' / 'datasets' / 'glue' / 'sst2'
        test = Dataset.from_file(str(next(cache.rglob('glue-test.arrow'))))
        L = self.cfg['max_length']
        rows = []
        for i in range(1000):
            s = test[i]['sentence']
            if len(self.tokenizer(s)['input_ids']) <= L:
                rows.append(dict(sample_id=f'sst2:official_test:{i}', original_index=i, text=s, text_hash=text_hash(s)))
        old = read_json(wf.OLD / 'sample_alignment.json')
        if [r['sample_id'] for r in rows] != [r['sample_id'] for r in old['included']]:
            raise ValueError('test rows differ from the ALTI baseline alignment')
        return rows[:self.args.formal_limit] if self.args.formal_limit else rows

    def stage_tokens(self):
        from types import SimpleNamespace
        a = self.args
        ctx = SimpleNamespace(cfg=self.cfg, model=self.model, tokenizer=self.tokenizer)
        rows = self.test_rows()
        for n, row in enumerate(rows, 1):
            case = self.out / 'tokens' / f"sample_{row['original_index']:05d}"
            mpath = case / 'official_metrics.json'
            if mpath.exists():
                continue
            old = read_json(wf.OLD / 'attributions' / f"sample_{row['original_index']:05d}.json")
            spath = case / 'scores.json'
            if spath.exists():
                saved = read_json(spath)
                if saved['checksum'] != canonical_hash(saved['methods']):
                    raise ValueError(f'score cache corrupted: {spath}')
            else:
                fb, batch = self.frozen(row['text'])
                ids = batch['input_ids'][0].tolist()
                if fb.forward_error > a.exactness_tolerance:
                    raise RuntimeError(f"frozen forward differs from the model ({fb.forward_error:.2e}) for {row['sample_id']}")
                if ids != old['input_ids'] or fb.target != old['target_class']:
                    raise ValueError(f"input ids / target differ from the ALTI baseline for {row['sample_id']}")
                methods = {'graph_total': A.total_frozen_token_scores(fb).tolist()}
                if fb.concepts is not None and not fb.concepts:          # no active concept: no feature paths
                    methods['graph_feature_paths'] = [0.] * fb.T
                    methods['graph_circuit'] = [0.] * fb.T
                else:
                    methods['graph_feature_paths'] = A.replacement_token_scores(fb).tolist()
                    g = A.build_graph(fb, a.batch)
                    keep, _ = A.prune(g, A.influence(g), a.token_node_threshold, a.edge_threshold)
                    methods['graph_circuit'] = A.replacement_token_scores(fb, keep).tolist()
                    del g
                methods = {k: {'scores': v} for k, v in methods.items()}
                saved = dict(sample_id=row['sample_id'], input_ids=ids, target_class=fb.target, root=a.root,
                             active_concepts=None if fb.concepts is None else len(fb.concepts), methods=methods,
                             checksum=canonical_hash(methods))
                write_json(spath, saved)
            ev = wf.official_evaluate(ctx, row, saved['methods'], case / 'official')
            write_json(mpath, dict(sample_id=row['sample_id'], evaluation=ev, checksum=canonical_hash(ev)))
            write_json(self.out / 'tokens_progress.json', dict(completed=n, expected=len(rows), last=row['sample_id']))
            if n == 1 or n % 10 == 0:
                say(f'TOKENS {n}/{len(rows)}')
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        say('TOKENS_COMPLETE')

    # ------------------------------------------------------------------ report
    def ratio_ci(self, records, key, rng, reps=1000):
        """Paired bootstrap 95% CIs of F, C and retention = mean(circuit) / mean(full) (0 baseline,
        no empty graph), all from the same resamples: (f_lo, f_hi, c_lo, c_hi, r_lo, r_hi)."""
        rec = [r for r in records if r['full'][key] is not None]
        if len(rec) < 2:
            return None, None, None, None, None, None
        den = np.array([r['full'][key] - r['empty'][key] for r in rec])
        f = np.array([r['circuit'][key] - r['empty'][key] for r in rec])
        c = np.array([r['complement'][key] - r['empty'][key] for r in rec])
        full = np.array([r['full'][key] for r in rec])
        circ = np.array([r['circuit'][key] for r in rec])
        rs = []
        for _ in range(reps):
            ix = rng.integers(0, len(rec), len(rec))
            dd = den[ix].mean()
            rs.append([f[ix].mean() / dd, c[ix].mean() / dd, circ[ix].mean() / full[ix].mean()])
        lo, hi = np.quantile(rs, [.025, .975], axis=0)
        return float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1]), float(lo[2]), float(hi[2])

    @staticmethod
    def retention(records, key):
        rec = [r for r in records if r['full'][key] is not None]
        return float(np.mean([r['circuit'][key] for r in rec]) / np.mean([r['full'][key] for r in rec])) if rec else None

    def span_end(self, n_layers=12):
        """Last masked SAE layer of a cross-layer span (same rule as A.span_layers)."""
        return n_layers - 2 if self.args.root == 'concept' else n_layers - 1

    def stage_report(self):
        a = self.args
        recs = [read_json(p) for p in sorted((self.out / 'build').glob('*.json'))] if (self.out / 'build').exists() else []
        recs = [r for r in recs if not r.get('skipped')]
        rep = self.out / 'report'
        rep.mkdir(exist_ok=True)
        lines = [f'# Concept-rooted feature circuits ({a.sae_set}, root = {a.root})', '',
                 f'Development rows with a graph: {len(recs)}.  Primary circuit metric: SFC faithfulness F and completeness C',
                 '(real model, position-matched mean ablation, Figure-3 normalisation on sample means, 95% bootstrap CI);',
                 'structural scores are Circuit-Tracing style diagnostics.', '']
        rng = np.random.default_rng(42)
        fc_rows = []
        if recs:
            ex = max(r['exactness']['max'] for r in recs)
            er = max(r['graph']['max_edge_residual'] for r in recs)
            rc = max(r['token_scores']['replacement_check'] for r in recs)
            nv = sum(r['routes']['n_violations'] for r in recs)
            lines += ['## Exactness', f'- frozen model vs real forward, max |diff|: {ex:.2e}',
                      f'- edge completeness (pre = sum edges + bias), max residual: {er:.2e}',
                      f'- one-pass replacement token scores vs graph paths, max |diff|: {rc:.2e}',
                      f'- route-sum violations (sum of module routes != edge): {nv}', '']
            # --- F/C tables (span label uses the real last masked layer: -10 concept root, -11 margin root)
            end = self.span_end(len(recs[0]['sweep'][0]['nodes_per_layer']))
            for key in ('concept', 'margin'):
                if key == 'concept' and a.root != 'concept':
                    continue
                for ti, nt in enumerate(a.node_thresholds):
                    for s in a.span_starts:
                        for meth in recs[0]['sweep'][ti]['span'][str(s)]:
                            for mode in ('default', 'keep'):
                                rr = [r['sweep'][ti]['span'][str(s)][meth][mode] for r in recs]
                                sc = A.sfc_scores(rr, key)
                                ci = self.ratio_ci(rr, key, rng)
                                fc_rows.append(dict(metric=key, scope=f'span_L{s}-{end}', node_threshold=nt, method=meth, error_mode=mode,
                                                    nodes=float(np.mean([sum(r['sweep'][ti]['nodes_per_layer'][s:end + 1]) for r in recs])),
                                                    faithfulness=sc['faithfulness'], f_ci_low=ci[0], f_ci_high=ci[1],
                                                    completeness=sc['completeness'], c_ci_low=ci[2], c_ci_high=ci[3],
                                                    retention=self.retention(rr, key), r_ci_low=ci[4], r_ci_high=ci[5],
                                                    denominator=sc.get('denominator'), n=sc['n']))
                for l in a.single_layers:
                    for meth in recs[0]['single_layer'][str(l)]['results']:
                        for mode in ('default', 'keep'):
                            rr = [r['single_layer'][str(l)]['results'][meth][mode] for r in recs]
                            sc = A.sfc_scores(rr, key); ci = self.ratio_ci(rr, key, rng)
                            nodes = (float(np.mean([r['single_layer'][str(l)]['budget'] for r in recs])) if not meth.startswith('part1')
                                     else len(self.part1.get(l, [])) * (1 if meth.endswith('cls') else float(np.mean([r['T'] for r in recs]))))
                            fc_rows.append(dict(metric=key, scope=f'single_L{l}', node_threshold=a.main_threshold, method=meth, error_mode=mode,
                                                nodes=nodes, faithfulness=sc['faithfulness'], f_ci_low=ci[0], f_ci_high=ci[1],
                                                completeness=sc['completeness'], c_ci_low=ci[2], c_ci_high=ci[3],
                                                retention=self.retention(rr, key), r_ci_low=ci[4], r_ci_high=ci[5],
                                                denominator=sc.get('denominator'), n=sc['n']))
            wf.csv_write(rep / 'faithfulness_completeness.csv', fc_rows)
            fmt = lambda v: '—' if v is None else f'{v:.3f}'
            key = 'concept' if a.root == 'concept' else 'margin'
            lines += [f'## Faithfulness / completeness (metric = {key}, error mode default, node threshold {a.main_threshold})', '',
                      '| scope | method | nodes | F [95% CI] | C [95% CI] | retention [95% CI] |', '|---|---|---:|---|---|---|']
            for r in fc_rows:
                if r['metric'] == key and r['error_mode'] == 'default' and abs(r['node_threshold'] - a.main_threshold) < 1e-9:
                    lines.append(f"| {r['scope']} | {r['method']} | {r['nodes']:.0f} | {fmt(r['faithfulness'])} [{fmt(r['f_ci_low'])}, {fmt(r['f_ci_high'])}] "
                                 f"| {fmt(r['completeness'])} [{fmt(r['c_ci_low'])}, {fmt(r['c_ci_high'])}] "
                                 f"| {fmt(r['retention'])} [{fmt(r['r_ci_low'])}, {fmt(r['r_ci_high'])}] |")
            lines += ['', 'F high and C low is a good circuit; baselines use the same number of nodes per layer.',
                      'retention = mean m(circuit) / mean m(full) (0 baseline, independent of the empty graph).',
                      f'Cross-layer spans mask SAE layers s..{end}' + (' (the Layer-11 concept read-out is never masked: every condition '
                      'recomputes the concepts from the real model).' if a.root == 'concept' else '.'),
                      'All other thresholds, the keep error mode and the margin metric: report/faithfulness_completeness.csv.', '']
            # --- structural scores and size
            st = []
            for ti, nt in enumerate(a.node_thresholds):
                st.append(dict(node_threshold=nt, nodes=float(np.mean([sum(r['sweep'][ti]['nodes_per_layer']) for r in recs])),
                               edges=float(np.mean([r['sweep'][ti]['edges'] for r in recs])),
                               replacement_share=float(np.mean([r['sweep'][ti]['structural']['replacement_share'] or 0 for r in recs])),
                               nonerror_input_share=float(np.mean([r['sweep'][ti]['structural']['nonerror_input_share'] or 0 for r in recs])),
                               **{f'nodes_L{l}': float(np.mean([r['sweep'][ti]['nodes_per_layer'][l] for r in recs])) for l in range(12)}))
            st.append(dict(node_threshold='unpruned', nodes=float(np.mean([sum(r['graph']['n_features']) for r in recs])), edges=None,
                           replacement_share=float(np.mean([r['structural_full']['replacement_share'] or 0 for r in recs])),
                           nonerror_input_share=float(np.mean([r['structural_full']['nonerror_input_share'] or 0 for r in recs]))))
            wf.csv_write(rep / 'structural_scores.csv', st)
            lines += ['## Size and structural diagnostics (means over samples)', '',
                      '| node threshold | nodes | edges | replacement share | non-error input share |', '|---|---:|---:|---:|---:|']
            for r in st:
                edges = '—' if r['edges'] is None else f"{r['edges']:.0f}"
                lines.append(f"| {r['node_threshold']} | {r['nodes']:.0f} | {edges} "
                             f"| {r['replacement_share']:.3f} | {r['nonerror_input_share']:.3f} |")
            lines.append('')
            # --- routes
            agg = {}
            for r in recs:
                for l, v in r['routes']['summary'].items():
                    b = agg.setdefault(l, {k: [] for k in ('mlp', 'mlp_stage_residual', 'attention', 'attention_stage_residual')} | {'heads': {}})
                    for k in ('mlp', 'mlp_stage_residual', 'attention', 'attention_stage_residual'):
                        b[k].append(v[k])
                    for h, w in v['heads'].items():
                        b['heads'][h] = b['heads'].get(h, 0.) + w / len(recs)
            route_rows = []
            for l in sorted(agg, key=lambda x: 99 if x == 'out' else int(x)):
                b = agg[l]
                route_rows.append(dict(target_layer=l, mlp=float(np.mean(b['mlp'])), mlp_stage_residual=float(np.mean(b['mlp_stage_residual'])),
                                       attention=float(np.mean(b['attention'])), attention_stage_residual=float(np.mean(b['attention_stage_residual'])),
                                       top_heads=', '.join(f'{h}:{w:.2f}' for h, w in sorted(b['heads'].items(), key=lambda x: -x[1])[:3])))
            wf.csv_write(rep / 'module_routes.csv', route_rows)
            lines += ['## Module routes of the kept edges (mean |share| per stage)', '',
                      '| into layer | MLP | residual (MLP stage) | attention | residual (attn stage) | top heads |', '|---|---:|---:|---:|---:|---|']
            for r in route_rows:
                lines.append(f"| {r['target_layer']} | {r['mlp']:.2f} | {r['mlp_stage_residual']:.2f} | {r['attention']:.2f} | "
                             f"{r['attention_stage_residual']:.2f} | {r['top_heads']} |")
            lines.append('')
            # --- interventions
            inter = [dict(sample_id=r['sample_id'], **i) for r in recs for i in r['interventions']]
            wf.csv_write(rep / 'interventions.csv', inter)
            lines += ['## Three-level interventions (single-feature ablation, root change)', '',
                      '| nodes | n | r(graph, local) | r(graph, real) | r(local, real) |', '|---|---:|---:|---:|---:|']
            for kind in ('top_influence', 'random'):
                sub = [i for i in inter if i['kind'] == kind]
                g_, l_, r_ = [i['graph'] for i in sub], [i['local'] for i in sub], [i['real'] for i in sub]
                lines.append(f"| {kind} | {len(sub)} | {fmt(pearson(g_, l_))} | {fmt(pearson(g_, r_))} | {fmt(pearson(l_, r_))} |")
            lines.append('')
            # --- QK
            hp = np.mean([np.abs(np.array(r['qk']['frozen_uniform_pattern'])) for r in recs], axis=0)
            order = np.argsort(-hp.ravel())[:10]
            lines += ['## Attention patterns (QK): mean |root change| when a head\'s pattern is made uniform (frozen model)', '',
                      ', '.join(f'L{j // 12}.h{j % 12}: {hp.ravel()[j]:.3f}' for j in order), '']
            qk_rows = [dict(sample_id=r['sample_id'], head=f"L{q['layer']}.h{q['head']}", error_share=q['error_share'],
                            top=json.dumps(q['top'][:3])) for r in recs for q in r['qk']['attribution']]
            wf.csv_write(rep / 'qk_attribution.csv', qk_rows)
            # --- inactive
            ina = [dict(sample_id=r['sample_id'], **{k: v for k, v in i.items() if k not in ('most_suppressing', 'most_supporting')},
                        top_suppressor=json.dumps(i['most_suppressing'][0])) for r in recs for i in r.get('inactive', [])]
            wf.csv_write(rep / 'inactive_concepts.csv', ina)
            if ina:
                lines += ['## Inactive concepts', f'{len(ina)} (sample, concept) pairs; mean gap to the TopK threshold '
                          f"{np.mean([i['gap_to_fire'] for i in ina]):.3f}, mean error share of the input {np.mean([i['error_share'] for i in ina]):.3f}. "
                          'See report/inactive_concepts.csv.', '']
            cc = self.out / 'official_crosscheck.json'
            if cc.exists():
                lines += ['## Official implementation cross-check',
                          f"max |official run_with_ablations - ours| (Part-1 L11 set, margin): {read_json(cc).get('max_abs_diff')}", '']
            self.figures(recs, fc_rows, st, rep)
        lines += self.token_report(rep)
        (rep / 'summary.md').write_text('\n'.join(lines), encoding='utf-8')
        say(f'REPORT {rep / "summary.md"}')
        print('\n'.join(lines))

    def token_report(self, rep):
        tdir = self.out / 'tokens'
        if not tdir.exists():
            return ['## Token attribution', 'tokens stage not run yet.']
        align = read_json(wf.OLD / 'sample_alignment.json')
        pos = {r['sample_id']: i for i, r in enumerate(align['included'])}
        old = read_json(wf.OLD / 'per_sample_metrics.json')
        vals = {m: {'comp': [], 'suff': []} for m in TOKEN_METHODS + ['original_alti', 'sfc_concept_ig']}
        n_missing_ig = 0
        for row in self.test_rows():
            p = tdir / f"sample_{row['original_index']:05d}" / 'official_metrics.json'
            if not p.exists():
                continue
            ig = self.pipe / 'concept_ig' / 'formal' / f"sample_{row['original_index']:05d}" / 'official_metrics.json'
            if not ig.exists():
                n_missing_ig += 1
                continue
            ev = read_json(p)['evaluation']['metrics']
            igm = read_json(ig)['evaluation']['metrics']['sfc_concept_ig']
            j = pos[row['sample_id']]
            for kind in ('comp', 'suff'):
                for m in TOKEN_METHODS:
                    vals[m][kind].append(ev[m][kind])
                vals['original_alti'][kind].append(old['ours'][kind]['per_sample'][j])
                vals['sfc_concept_ig'][kind].append(igm[kind])
        N = len(vals['original_alti']['comp'])
        rows = []
        for m, v in vals.items():
            r = dict(method=m, N=N)
            for kind in ('comp', 'suff'):
                own = bootstrap_ci(v[kind]); r.update({kind: own['mean'], f'{kind}_ci_low': own['ci_low'], f'{kind}_ci_high': own['ci_high']})
                for ref in ('original_alti', 'sfc_concept_ig'):
                    if m != ref and N:
                        d = bootstrap_ci(np.asarray(v[kind]) - np.asarray(vals[ref][kind]))
                        r.update({f'delta_{kind}_vs_{ref}': d['mean'], f'delta_{kind}_vs_{ref}_ci_low': d['ci_low'],
                                  f'delta_{kind}_vs_{ref}_ci_high': d['ci_high']})
            rows.append(r)
        wf.csv_write(rep / 'token_comp_suff.csv', rows)
        fmt = lambda v: '—' if v is None else f'{v:.4f}'
        out = ['## Token attribution: official ALTI Comp (higher better) / Suff (lower better)', '',
               f'N = {N} test rows (paired; {n_missing_ig} rows without a Concept-IG result skipped).', '',
               '| method | Comp | Suff | ΔComp vs ALTI [CI] | ΔSuff vs ALTI [CI] |', '|---|---:|---:|---|---|']
        for r in rows:
            dc = '' if r['method'] == 'original_alti' or not N else f"{fmt(r['delta_comp_vs_original_alti'])} [{fmt(r['delta_comp_vs_original_alti_ci_low'])}, {fmt(r['delta_comp_vs_original_alti_ci_high'])}]"
            ds = '' if r['method'] == 'original_alti' or not N else f"{fmt(r['delta_suff_vs_original_alti'])} [{fmt(r['delta_suff_vs_original_alti_ci_low'])}, {fmt(r['delta_suff_vs_original_alti_ci_high'])}]"
            out.append(f"| {r['method']} | {fmt(r['comp'])} | {fmt(r['suff'])} | {dc} | {ds} |")
        out += ['', 'Deltas vs Concept IG: report/token_comp_suff.csv.']
        return out

    def figures(self, recs, fc_rows, st, rep):
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
        except Exception as exc:          # figures are optional
            say(f'figures skipped: {exc}'); return
        a = self.args
        key = 'concept' if a.root == 'concept' else 'margin'
        end = self.span_end(len(recs[0]['sweep'][0]['nodes_per_layer']))
        fig, axes = plt.subplots(1, len(a.span_starts), figsize=(4.5 * len(a.span_starts), 3.6), squeeze=False)
        for ax, s in zip(axes[0], a.span_starts):
            for meth in ('graph_circuit', 'top_effect', 'top_activation', 'random'):
                pts = sorted((r['nodes'], r['faithfulness'], r['completeness']) for r in fc_rows if r['metric'] == key and
                             r['scope'] == f'span_L{s}-{end}' and r['method'] == meth and r['error_mode'] == 'default' and r['faithfulness'] is not None)
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], 'o-', label=f'{meth} F')
                    ax.plot([p[0] for p in pts], [p[2] for p in pts], 'x--', alpha=.6, label=f'{meth} C')
            ax.set_title(f'layers {s}-{end}'); ax.set_xlabel('nodes'); ax.set_xscale('log'); ax.axhline(1, c='k', lw=.5); ax.axhline(0, c='k', lw=.5)
        axes[0][0].set_ylabel(f'F / C ({key})'); axes[0][-1].legend(fontsize=6)
        fig.tight_layout(); fig.savefig(rep / 'faithfulness_completeness_vs_size.png', dpi=150); plt.close(fig)
        fig, ax = plt.subplots(figsize=(7, 3.2))
        ti = a.node_thresholds.index(a.main_threshold)
        ax.bar(range(12), [st[ti][f'nodes_L{l}'] for l in range(12)])
        ax.set_xlabel('layer'); ax.set_ylabel('kept nodes (mean)'); ax.set_title(f'graph circuit size per layer (node threshold {a.main_threshold})')
        fig.tight_layout(); fig.savefig(rep / 'nodes_per_layer.png', dpi=150); plt.close(fig)
        inter = [i for r in recs for i in r['interventions']]
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
        for ax, other in zip(axes, ('local', 'real')):
            for kind, c in (('top_influence', 'C0'), ('random', 'C1')):
                sub = [i for i in inter if i['kind'] == kind]
                ax.scatter([i['graph'] for i in sub], [i[other] for i in sub], s=8, c=c, label=kind, alpha=.7)
            lim = max([abs(i['graph']) for i in inter] + [abs(i[other]) for i in inter] + [1e-6])
            ax.plot([-lim, lim], [-lim, lim], 'k-', lw=.5); ax.set_xlabel('graph-linear prediction'); ax.set_ylabel(other); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(rep / 'interventions.png', dpi=150); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--sae-set', default='topk_k64_x16')
    p.add_argument('--pipeline-run', default='v1', help='Part-1 concept_pipeline run id')
    p.add_argument('--run-id', default='v1')
    p.add_argument('--stage', choices=STAGES + ['all'], default='build')
    p.add_argument('--root', choices=['concept', 'margin'], default='concept')
    p.add_argument('--samples', type=int, default=32)
    p.add_argument('--sample-offset', type=int, default=0)
    p.add_argument('--node-thresholds', type=float, nargs='+', default=[.5, .7, .8, .9, .95])
    p.add_argument('--main-threshold', type=float, default=.8)
    p.add_argument('--edge-threshold', type=float, default=.98)
    p.add_argument('--span-starts', type=int, nargs='+', default=[0, 7, 9])
    p.add_argument('--single-layers', type=int, nargs='+', default=[7, 8, 9, 10, 11])
    p.add_argument('--interventions', type=int, default=10)
    p.add_argument('--qk-heads', type=int, default=3)
    p.add_argument('--qk-top', type=int, default=10)
    p.add_argument('--inactive-max', type=int, default=8)
    p.add_argument('--crosscheck', type=int, default=2, help='rows for the official run_with_ablations cross-check (0: off)')
    p.add_argument('--route-edges', type=int, default=2000, help='strongest kept edges split into module routes')
    p.add_argument('--export-edges', type=int, default=3000, help='strongest kept edges written to the graph export')
    p.add_argument('--token-node-threshold', type=float, default=.8)
    p.add_argument('--formal-limit', type=int, default=0, help='first N test rows only (0: all 1000)')
    p.add_argument('--batch', type=int, default=256, help='VJP batch (targets)')
    p.add_argument('--exactness-tolerance', type=float, default=1e-3)
    p.add_argument('--route-tolerance', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='auto')
    args = p.parse_args()
    runner = Runner(args)
    # one writer per run directory: a second build/tokens process (e.g. foreground + background)
    # would race on the same cache files.  report only reads.
    if args.stage != 'report':
        import fcntl
        lock = open(runner.out / '.writer.lock', 'a+')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit(f'another build/tokens process is already writing {runner.out}; wait for it or stop it first')
    status_path = runner.out / 'status.json'
    status = read_json(status_path) if status_path.exists() else {}
    for stage in (STAGES if args.stage == 'all' else [args.stage]):
        began = time.time()
        status[stage] = {'state': 'running', 'started_unix': began, 'code_sha256': {c: wf.file_hash(ROOT / c) for c in CODE}}
        write_json(status_path, status)
        say(f'===== stage {stage} =====')
        try:
            getattr(runner, f'stage_{stage}')()
        except BaseException as exc:
            status[stage].update(state='failed', error=f'{type(exc).__name__}: {exc}', seconds=time.time() - began)
            write_json(status_path, status)
            write_json(runner.out / 'logs' / f'failure_{stage}_{int(began)}.json', dict(stage=stage, traceback=traceback.format_exc()))
            raise
        status[stage].update(state='complete', seconds=time.time() - began)
        write_json(status_path, status)


if __name__ == '__main__':
    main()
