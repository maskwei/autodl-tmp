#!/usr/bin/env python3
"""Challenge 1: module-aware ADAPTIVE concept circuits on the TopK SAE stack (BERT-SST2).

Built on the v0 frozen local model (sfc_alti/attribution_graph.py); method in
sfc_alti/adaptive_circuit.py.  Circuit quality = SFC faithfulness F / completeness C (real model,
position/role mean ablation, Figure-3 normalisation), as in Part 1 and v0.

Stages
  refs     module mean references: every head's context slice and every MLP output, position/role
           means over the SAME reference rows as the Part-1 SAE references -> module_reference.pt
  build    per development row: frozen-model and module exactness; v0 graph (timed); exhaustive
           trace and edges (timed; structural consistency with v0); adaptive traces for the
           configuration grid (timed) with exact accounting, edge checks (intrinsic bias two ways,
           flow conservation), node / edge recall against the exhaustive trace and overlap with
           v0; nested prefix sets; SFC F/C (features / modules / joint; error modes default/keep)
           against equal-budget baselines (one-shot, top-activation, random, v0); token coverage;
           export of the main circuit.  F/C spans mask SAE layers s..10 (A.span_layers): the
           Layer-11 concept read-out is never masked, so every condition recomputes the concepts.
  gap     per row: single-node and per-layer group interventions on the main circuit:
           graph-linear predictions, frozen / spliced / single-live-factor / all-live chains, real
           model, first-order QK correction and real-pattern plug-in (same intervention).
  scaling  cost against sentence length: concatenated development sentences up to max_length.
  report   tables, figures and summary.md for rows --sample-offset .. --sample-offset + --samples.

Inputs (read only): Part-1 concept_pipeline/<pipeline-run>/ (concepts, frozen weights, SAE
references, dev rows), results/bert/bert_sst2/data_partitions.json (reference rows).
Outputs: results/bert_topk/bert_sst2/<set>/adaptive_circuits/<run-id>/

Run from the workspace root:
    python SFC-ALTI/scripts/run_adaptive_circuit.py --stage refs
    python SFC-ALTI/scripts/run_adaptive_circuit.py --stage build --samples 32
"""
import argparse
import hashlib
import os
from pathlib import Path
import random
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sfc_concept_ig_workflow as wf          # noqa: E402
import bert_figure3_validation as figure3     # noqa: E402
import numpy as np                            # noqa: E402
import torch                                  # noqa: E402
from sfc_alti.io_utils import read_json, write_json, canonical_hash   # noqa: E402
from sfc_alti.model_loader import load_model, encode                  # noqa: E402
from sfc_alti.topk_sae import load_any_sae, sae_set_root, completion_path   # noqa: E402
from sfc_alti import attribution_graph as A                           # noqa: E402
from sfc_alti import adaptive_circuit as C                            # noqa: E402

BASE = ROOT / 'results' / 'bert' / 'bert_sst2'
STAGES = ['refs', 'build', 'gap', 'scaling', 'report']
DIAG_STAGES = ['gap_diag', 'joint_diag', 'diag_report']     # read --source-run, write --run-id (not part of 'all')
DIAG2_STAGES = ['select_diag', 'graph_diag', 'diag2_report']  # same contract, own identity (v1_diag2)
CODE = ['scripts/run_adaptive_circuit.py', 'sfc_alti/adaptive_circuit.py', 'sfc_alti/attribution_graph.py', 'sfc_alti/topk_sae.py']
BANDS = {'L0-6': range(0, 7), 'L7-8': range(7, 9), 'L9-10': range(9, 11)}


def say(x):
    print(time.strftime('%H:%M:%S ') + str(x), flush=True)


def fname(sample_id):
    return sample_id.replace(':', '_') + '.json'


class Meter:
    """GPU time (synchronised) and peak memory of one block."""
    def __init__(self, dev):
        self.dev = dev

    def __enter__(self):
        if self.dev.type == 'cuda':
            torch.cuda.synchronize(self.dev)
            torch.cuda.reset_peak_memory_stats(self.dev)
            self.base = torch.cuda.memory_allocated(self.dev)
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if self.dev.type == 'cuda':
            torch.cuda.synchronize(self.dev)
            self.peak_mb = (torch.cuda.max_memory_allocated(self.dev) - self.base) / 2 ** 20
        else:
            self.peak_mb = None
        self.seconds = time.perf_counter() - self.t0
        return False


class Runner:
    def __init__(self, args):
        self.args = args
        manifest = read_json(BASE / 'manifest.json')
        cfg = dict(manifest['config'])
        cfg['activation_floor'] = float(cfg['activation_floor'])
        cfg['revision'] = manifest['model']['resolved_revision']
        cfg['device'] = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
        self.cfg = cfg
        self.dev = torch.device(cfg['device'])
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
        self.reference = {'layers': {}}
        for l in range(12):
            p = self.pipe / 'layers' / f'layer_{l:02d}' / 'reference.pt'
            if not p.exists():
                raise FileNotFoundError(f'{p} missing (run the Part-1 screen stage for all layers)')
            self.reference['layers'][l] = torch.load(p, map_location='cpu', weights_only=True)['layers'][l]
        self.dev_rows = read_json(self.pipe / 'dev_samples.json')
        self.out = self.set_dir / 'adaptive_circuits' / args.run_id
        if f'{args.main_tau:g}' not in [f'{t:g}' for t in args.taus]:
            raise SystemExit('--main-tau must be one of --taus')
        identity = dict(sae_set=args.sae_set, pipeline_run=args.pipeline_run, model=self.metadata['model_fingerprint'],
                        sae_hashes={str(l): c['checkpoint_sha256'] for l, c in self.completions.items()},
                        weights_sha256=wf.file_hash(self.pipe / 'concept_ig' / 'frozen_causal_weights.json'),
                        taus=args.taus, budgets=args.budgets, budget_module_tau=args.main_tau, main_tau=args.main_tau,
                        prefix_from=args.prefix_from, span_starts=args.span_starts, seed=args.seed,
                        gap=[args.gap_features, args.gap_modules, args.gap_random, args.gap_group_layers])
        self.diag = args.stage in DIAG_STAGES + DIAG2_STAGES
        self.mref_dir = self.out
        if self.diag:
            # diagnostics: read the circuits of --source-run (never written), write to --run-id only
            if args.run_id == args.source_run:
                raise SystemExit('diagnostic stages need their own --run-id (e.g. v1_diag), not the source run')
            self.src = self.set_dir / 'adaptive_circuits' / args.source_run
            if not (self.src / 'identity.json').exists():
                raise FileNotFoundError(f'source run not found: {self.src}')
            self.src_identity = read_json(self.src / 'identity.json')
            for k in ('sae_set', 'pipeline_run', 'model', 'sae_hashes', 'weights_sha256'):
                if self.src_identity[k] != identity[k]:
                    raise SystemExit(f'source run {args.source_run} was built with a different {k}')
            self.mref_dir = self.src
            common = dict({k: identity[k] for k in ('sae_set', 'pipeline_run', 'model', 'sae_hashes', 'weights_sha256')},
                          source_run=args.source_run, source_identity=canonical_hash(self.src_identity))
            if args.stage in DIAG_STAGES:
                identity = dict(common, diag_configs=args.diag_configs, diag_spans=args.diag_spans, ln_layers=args.ln_layers,
                                closure_tau=args.closure_tau, dev_limit=args.dev_limit)
            else:
                identity = dict(common, diag='v1_diag2', select_spans=args.select_spans, closure_tau=args.closure_tau,
                                selection_rules=C.SELECTION_RULES, graph_variants=list(C.GRAPH_VARIANTS), dev_limit=args.dev_limit)
        self.out.mkdir(parents=True, exist_ok=True)
        path = self.out / 'identity.json'
        if path.exists() and read_json(path) != identity:
            raise SystemExit(f'{path} differs (SAE set, Part-1 run or method settings changed): use a new --run-id')
        write_json(path, identity)
        self.mref = None

    # ------------------------------------------------------------------ helpers
    def frozen(self, text, root='concept'):
        batch = encode(self.tokenizer, text, self.cfg, self.cfg['device'])
        with torch.no_grad():
            target = int(self.model(**batch).logits.argmax(-1))
        concepts = None
        if root == 'concept':
            concepts = list(zip([int(f) for f in self.weights['feature_ids']], self.weights['coefficients'][str(target)]))
        fb = A.FrozenBert(self.model, self.saes, batch, concepts)
        assert fb.target == target
        return fb, batch

    def configs(self):
        a = self.args
        out = [C.Config(name=f'tau{t:g}', tau_feat=t, tau_head=t, tau_mlp=t) for t in a.taus]
        out += [C.Config(name=f'B{b}', tau_feat=1., tau_head=a.main_tau, tau_mlp=a.main_tau, k_feat_layer=b) for b in a.budgets]
        out.append(C.Config(name=f'tau{a.main_tau:g}_feature_only', tau_feat=a.main_tau, module_nodes=False))
        return out

    def main_name(self):
        return f'tau{self.args.main_tau:g}'

    def rng_for(self, sample_id, salt=''):
        return random.Random(int(hashlib.sha256(f'{self.args.seed}:{salt}:{sample_id}'.encode()).hexdigest()[:8], 16))

    def load_mref(self):
        if self.mref is None:
            p = self.mref_dir / 'module_reference.pt'
            if not p.exists():
                raise FileNotFoundError(f'{p} missing: run --stage refs first')
            self.mref = torch.load(p, map_location='cpu', weights_only=True)
        return self.mref

    def rows(self):
        a = self.args
        if self.diag and a.sample_offset + a.samples > a.dev_limit:
            raise SystemExit(f'diagnostics use the development rows 0..{a.dev_limit - 1} only (held-out rows untouched)')
        return self.dev_rows[a.sample_offset:a.sample_offset + a.samples]

    # ------------------------------------------------------------------ refs
    def stage_refs(self):
        p = self.out / 'module_reference.pt'
        if p.exists():
            say(f'{p} exists'); return
        ident = read_json(self.pipe / 'identity.json')
        parts = read_json(BASE / 'data_partitions.json')
        L = self.cfg['max_length']
        fits = lambda t: len(self.tokenizer(t)['input_ids']) <= L
        rows = [r for r in parts['validation'] if fits(r['text'])][:int(ident['reference_samples'])]
        if canonical_hash([r['text_hash'] for r in rows]) != ident['rows']['reference']:
            raise ValueError('reference rows differ from the Part-1 pipeline reference rows')
        ref = C.module_reference(self.model, self.tokenizer, rows, self.cfg, figure3.roles_for, 4)
        ref['rows_hash'] = ident['rows']['reference']
        torch.save(ref, p.with_suffix('.pt.tmp')); p.with_suffix('.pt.tmp').replace(p)
        say(f'REFS {len(rows)} rows -> {p}')

    # ------------------------------------------------------------------ build
    def build_one(self, row):
        a = self.args
        t_start = time.time()
        fb, batch = self.frozen(row['text'])
        toks = self.tokenizer.convert_ids_to_tokens(batch['input_ids'][0].tolist())
        rec = dict(sample_id=row['sample_id'], text_hash=row['text_hash'], tokens=toks, T=fb.T, target_class=fb.target,
                   margin=fb.margin, root_value=float(fb.root), active_concepts=[c for c, _ in fb.concepts],
                   exactness=fb.exactness())
        if rec['exactness']['max'] > a.exactness_tolerance:
            raise RuntimeError(f"frozen model not exact: {rec['exactness']}")
        if not fb.concepts:
            rec['skipped'] = 'no active concept at CLS'
            return rec
        mods = A.module_outputs(fb)
        me = 0.
        for m in range(fb.L):
            layer = fb.model.bert.encoder.layer[m]
            me = max(me, float((mods['O'][m].sum(0) + layer.attention.output.dense.bias - fb._attn_out(layer, mods['X'][m], fb.P[m])).abs().max()))
        rec['module_exactness'] = me
        # ---- v0 full graph (reference cost and structural check)
        with Meter(self.dev) as mt:
            g = A.build_graph(fb, a.batch)
        infl = A.influence(g)
        eff = A.graph_effects(g, fb)
        rec['v0'] = dict(seconds=mt.seconds, peak_mb=mt.peak_mb, edges=int(sum(W.numel() for W in g.W) + g.out_w.numel()),
                         targets=int(sum(g.n_feat)), max_edge_residual=max(g.residual), n_features=g.n_feat)
        # ---- exhaustive trace
        with Meter(self.dev) as mt:
            gold = C.trace(fb, C.Config.gold())
            ge = C.circuit_edges(fb, gold, emit=False, batch=a.edge_batch)
        rec['exhaustive'] = dict(seconds=mt.seconds, peak_mb=mt.peak_mb, seconds_trace=gold['seconds'], seconds_edges=ge['stats']['seconds'],
                                 edge_stats=ge['stats'], summary=C.summary(fb, gold))
        rec['structural_consistency'] = dict(
            feature_score_vs_v0=max(float((gold['feat'][l]['score'] + eff['feature'][l]).abs().max()) if len(eff['feature'][l]) else 0.
                                    for l in range(fb.L)),
            token_score_vs_v0=float((gold['token'] + eff['embedding']).abs().max()))
        # ---- adaptive configurations
        traces, rec['configs'] = {}, {}
        prune_cache = {}

        def v0_keep(thr):
            if thr not in prune_cache:
                prune_cache[thr] = A.prune(g, infl, thr, .98)[0]
            return prune_cache[thr]
        for cfg in self.configs():
            with Meter(self.dev) as mt:
                tr = C.trace(fb, cfg)
                es = C.circuit_edges(fb, tr, emit=False, batch=a.edge_batch)
            traces[cfg.name] = tr
            thr = cfg.tau_feat if cfg.name.startswith('tau') and not cfg.name.endswith('feature_only') else a.main_tau
            rec['configs'][cfg.name] = dict(summary=C.summary(fb, tr), edge_stats=es['stats'],
                                            cost=dict(seconds=mt.seconds, peak_mb=mt.peak_mb, seconds_trace=tr['seconds'],
                                                      seconds_edges=es['stats']['seconds'], targets=es['stats']['targets'],
                                                      edges=es['stats']['edges']),
                                            recall=C.node_recall(fb, tr, gold),
                                            v0_overlap=dict(node_threshold=thr, layers=C.v0_overlap(fb, C.sets_of(tr), v0_keep(thr), infl)))
        # ---- nested prefix sets of the largest trace
        big = traces.get(f'tau{a.prefix_from:g}')
        prefix = {}
        if big is not None:
            for t in a.taus:
                if t < a.prefix_from:
                    s = C.prefix_sets(fb, big, t)
                    prefix[f'prefix{t:g}'] = s
                    rec['configs'][f'prefix{t:g}'] = dict(sizes=C.set_sizes(s), recall=C.node_recall(fb, big, gold, sets=s),
                                                          v0_overlap=dict(node_threshold=t, layers=C.v0_overlap(fb, s, v0_keep(t), infl)))
        # ---- edge-influence recall against the exhaustive graph (one extra exhaustive pass)
        all_sets = {n: C.sets_of(tr) for n, tr in traces.items()} | prefix
        names = list(all_sets)
        er = C.circuit_edges(fb, gold, emit=False, recall_sets=[all_sets[n] for n in names], batch=a.edge_batch)['stats']['edge_flow_recall']
        for n, v in zip(names, er):
            rec['configs'][n]['edge_flow_recall'] = v
        # ---- SFC faithfulness / completeness
        refs = A.references_for(fb, self.reference, self.tokenizer, self.cfg['max_length'], range(fb.L))
        mrefs = C.module_refs_for(fb, self.load_mref(), self.tokenizer, self.cfg['max_length'])
        rng = self.rng_for(row['sample_id'], 'baselines')
        empty = {}

        def cond(s, sets, mode, em):
            key = (s, mode, em)
            c = C.fc_conditions(fb, s, sets, refs, mrefs, mode, em, empty.get(key))
            empty[key] = c['empty']
            return c
        fc = {}
        with_baselines = [f'tau{t:g}' for t in a.taus] + [f'B{b}' for b in a.budgets]
        for name, sets in all_sets.items():
            methods = {'adaptive': sets}
            if name in with_baselines:
                methods.update(C.baseline_sets(fb, gold, sets, rng, infl))
            modes = ['features'] if name.endswith('feature_only') else ['features', 'modules', 'joint']
            fc[name] = {}
            for s in a.span_starts:
                fc[name][str(s)] = {}
                for mode in modes:
                    fc[name][str(s)][mode] = {}
                    for em in (('default', 'keep') if mode != 'modules' else ('default',)):
                        fc[name][str(s)][mode][em] = {meth: cond(s, ms, mode, em) for meth, ms in methods.items()
                                                       if not (meth == 'v0' and mode != 'features')}
            # span = A.span_layers: SAE layers s..10 for the concept root (read-out layer 11 never masked)
            rec['configs'][name]['span_sizes'] = {str(s): dict(
                end=A.span_layers(fb, s)[-1],
                features=sum(len(sets['feat'].get(l, [])) for l in A.span_layers(fb, s)),
                heads=sum(int(sets['head'][m].sum()) for m in C.span_module_layers(fb, s)[0] if m in sets['head']),
                mlps=sum(int(sets['mlp'][l].sum()) for l in C.span_module_layers(fb, s)[1] if l in sets['mlp'])) for s in a.span_starts}
        rec['fc'] = fc
        # ---- token coverage and export of the main circuit
        main = traces[self.main_name()]
        rec['coverage'] = C.token_coverage(fb, main, gold, a.coverage_k)
        ex = C.circuit_edges(fb, main, emit=True, batch=a.edge_batch)
        nodes = C.kept_nodes(fb, main, gold)
        L1 = fb.L - 1
        for i in main['feat'][L1]['idx'].tolist():                      # concept seeds (the root's inputs)
            nodes.append(dict(kind='feature', seed=True, layer=L1, position=int(fb.feats[L1][0][i]), feature_id=int(fb.feats[L1][1][i]),
                              activation=float(fb.feats[L1][2][i]), circuit_score=float(main['feat'][L1]['score'][i]),
                              gold_score=float(gold['feat'][L1]['score'][i]),
                              id=f'F{L1}_{int(fb.feats[L1][0][i])}_{int(fb.feats[L1][1][i])}'))
        nodes += [dict(kind='token', id=f'E{q}', position=q, token=toks[q], circuit_score=float(main['token'][q]),
                       gold_score=float(gold['token'][q])) for q in range(fb.T)]
        edges = sorted(ex['edges'], key=lambda e: -abs(e[3]))[:a.export_edges]
        rec['export'] = dict(config=self.main_name(), nodes=nodes, edges=[dict(source=s, target=t, local=lo, flow=fl) for s, t, lo, fl in edges],
                             edges_total=len(ex['edges']), targets=ex['targets'])
        rec['seconds'] = time.time() - t_start
        return rec

    def stage_build(self):
        d = self.out / 'build'
        d.mkdir(exist_ok=True)
        self.load_mref()
        rows = self.rows()
        for n, row in enumerate(rows, 1):
            path = d / fname(row['sample_id'])
            if path.exists():
                continue
            try:
                rec = self.build_one(row)
            except Exception:
                write_json(self.out / 'logs' / f"failure_build_{fname(row['sample_id'])}",
                           dict(sample_id=row['sample_id'], traceback=traceback.format_exc()))
                raise
            write_json(path, rec)
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            if rec.get('skipped'):
                msg = 'skipped: ' + rec['skipped']
            else:
                mc = rec['configs'][self.main_name()]
                msg = (f"exact {rec['exactness']['max']:.1e} v0-consistency {rec['structural_consistency']['feature_score_vs_v0']:.1e} "
                       f"acc {mc['summary']['accounting_max_rel_residual']:.1e} bias {mc['edge_stats']['bias_gap_abs']:.1e} "
                       f"outflow {mc['edge_stats']['outflow_gap_abs']:.1e} | nodes {mc['summary']['nodes_total']} "
                       f"t {mc['cost']['seconds']:.2f}s vs exh {rec['exhaustive']['seconds']:.2f}s v0 {rec['v0']['seconds']:.2f}s | {rec['seconds']:.0f}s")
            say(f'BUILD {n}/{len(rows)} {row["sample_id"]} T={rec["T"]} {msg}')
        say('BUILD_COMPLETE')

    # ------------------------------------------------------------------ gap
    def gap_one(self, row):
        a = self.args
        fb, _ = self.frozen(row['text'])
        rec = dict(sample_id=row['sample_id'], T=fb.T, root_value=float(fb.root), margin=fb.margin)
        if not fb.concepts:
            rec['skipped'] = 'no active concept at CLS'
            return rec
        main_cfg = next(c for c in self.configs() if c.name == self.main_name())
        main, gold = C.trace(fb, main_cfg), C.trace(fb, C.Config.gold())
        GP = A.pattern_gradients(fb)
        base = C.gap_baseline(fb)
        rec['baseline_drift'] = {k: {r: v[r] - (fb.margin if r == 'margin' else base['real']['concept']) for r in ('margin', 'concept')}
                                 for k, v in base.items()}
        rng = self.rng_for(row['sample_id'], 'gap')
        rec['nodes'] = []
        for n in C.gap_picks(fb, main, gold, rng, a.gap_features, a.gap_modules, a.gap_random):
            r = C.gap_measure(fb, C.edits_of([n]), base, GP)
            rec['nodes'].append(dict(n, linear_gold=-n['gold_score'], linear_circuit=-n['circuit_score'], **r))
        rec['groups'] = []
        for grp in C.gap_groups(fb, main, gold, rng, a.gap_group_layers):
            r = C.gap_measure(fb, C.edits_of(grp['nodes']), base, GP)
            rec['groups'].append(dict({k: v for k, v in grp.items() if k != 'nodes'}, size=len(grp['nodes']),
                                      linear_gold=-grp['gold_sum'],
                                      linear_circuit=None if grp['circuit_sum'] is None else -grp['circuit_sum'], **r))
        return rec

    def stage_gap(self):
        d = self.out / 'gap'
        d.mkdir(exist_ok=True)
        rows = self.rows()
        for n, row in enumerate(rows, 1):
            path = d / fname(row['sample_id'])
            if path.exists():
                continue
            t0 = time.time()
            try:
                rec = self.gap_one(row)
            except Exception:
                write_json(self.out / 'logs' / f"failure_gap_{fname(row['sample_id'])}",
                           dict(sample_id=row['sample_id'], traceback=traceback.format_exc()))
                raise
            write_json(path, rec)
            say(f'GAP {n}/{len(rows)} {row["sample_id"]} {len(rec.get("nodes", []))} nodes {len(rec.get("groups", []))} groups '
                f'{time.time() - t0:.0f}s')
        say('GAP_COMPLETE')

    # ------------------------------------------------------------------ diagnostics (v1_diag)
    NODE_META = ('id', 'kind', 'layer', 'position', 'head', 'feature_id', 'activation', 'pick', 'circuit_score', 'gold_score',
                 'linear_gold', 'linear_circuit')

    def source(self, sub, row):
        p = self.src / sub / fname(row['sample_id'])
        if not p.exists():
            raise FileNotFoundError(f'{p} missing: run --stage {sub} of the source run first')
        rec = read_json(p)
        if 'text_hash' in rec and rec['text_hash'] != row['text_hash']:
            raise ValueError(f'{p} belongs to a different text')
        return rec

    def saved_sets(self, fb, build):
        """Main-tau circuit exactly as saved by the source build (export nodes), checked against the
        saved per-site sizes; returns (kept non-seed nodes in kept_nodes order, sets)."""
        main = f"tau{self.src_identity['main_tau']:g}"
        if build['export']['config'] != main:
            raise ValueError(f"export holds {build['export']['config']}, expected {main}")
        nodes = [n for n in build['export']['nodes'] if n['kind'] in ('feature', 'head', 'mlp')]
        S = C.sets_from_nodes(fb, nodes)
        if C.set_sizes(S) != build['configs'][main]['summary']['sizes']:
            raise ValueError('saved export does not reproduce the saved circuit sizes')
        return [n for n in nodes if not n.get('seed')], S

    def interventions(self, row, fb, build, gap, rec):
        """The source gap stage's interventions on the saved circuit: replay of its random stream; if the
        replay does not match, the random single nodes / groups are redrawn with the fixed seed 'gap_diag'
        (top nodes and kept-head / kept-MLP groups are fixed by the circuit).  Writes the replay flags to rec."""
        si = self.src_identity
        kept, S = self.saved_sets(fb, build)
        n_feat, n_mod, n_rand, layers = si['gap']
        rng_of = lambda salt: random.Random(int(hashlib.sha256(f"{si['seed']}:{salt}:{row['sample_id']}".encode()).hexdigest()[:8], 16))
        rng = rng_of('gap')                                    # the source gap stage's random stream
        picks = C.picks_from_nodes(kept, rng, n_feat, n_mod, n_rand)
        groups = C.group_members(fb, S, rng, layers)
        v1_ids = [n['id'] for n in gap['nodes']]
        same = ([p['id'] for p in picks] == v1_ids and
                [(g['group'], len(g['nodes'])) for g in groups] == [(g['group'], g['size']) for g in gap['groups']])
        if not same:
            rng = rng_of('gap_diag')
            picks = C.picks_from_nodes(kept, rng, n_feat, n_mod, n_rand)
            groups = C.group_members(fb, S, rng, layers)
        rec['replay_exact'] = same
        rec['replay'] = ('v1 random nodes / groups replayed exactly' if same else
                         '随机组与 v1 不同: random nodes / groups redrawn with the fixed seed "gap_diag"')
        rec['pick_id_overlap_with_v1'] = len({p['id'] for p in picks} & set(v1_ids)) / max(len(v1_ids), 1)
        return kept, S, picks, groups, same

    def gap_diag_one(self, row):
        a = self.args
        build, gap = self.source('build', row), self.source('gap', row)
        rec = dict(sample_id=row['sample_id'], source_run=a.source_run)
        if build.get('skipped') or gap.get('skipped'):
            rec['skipped'] = build.get('skipped') or gap.get('skipped')
            return rec
        fb, _ = self.frozen(row['text'])
        rec.update(T=fb.T, root_value=float(fb.root), margin=fb.margin)
        kept, S, picks, groups, same = self.interventions(row, fb, build, gap, rec)
        GP = A.pattern_gradients(fb)
        base = C.gap_baseline(fb)
        base_diag = C.gap_baseline_diag(fb, a.ln_layers)
        keys = ['margin', 'concept']
        score = {n['id']: n for n in kept}
        v1n, v1g = {n['id']: n for n in gap['nodes']}, {g['group']: g for g in gap['groups']}
        rec['nodes'], rec['groups'] = [], []
        drift = 0.
        for p in picks:
            r = C.gap_measure_diag(fb, C.edits_of([p]), base, base_diag, GP, a.ln_layers)
            if p['id'] in v1n:
                drift = max([drift] + [abs(r[v][k] - v1n[p['id']][v][k]) for v in ('frozen', 'real') for k in keys])
            meta = dict({k: p[k] for k in self.NODE_META if k in p}, linear_gold=-p['gold_score'], linear_circuit=-p['circuit_score'])
            rec['nodes'].append(dict(meta, **r))
        for g in groups:
            r = C.gap_measure_diag(fb, C.edits_of(g['nodes']), base, base_diag, GP, a.ln_layers)
            members = [dict(n, id=C.node_id(n)) for n in g['nodes']]          # saved for reproduction
            ids = [n['id'] for n in members]
            known = all(i in score for i in ids)
            sg = v1g.get(g['group'])
            if sg is not None and sg['size'] == len(ids) and (same or not g['random']):
                drift = max([drift] + [abs(r[v][k] - sg[v][k]) for v in ('frozen', 'real') for k in keys])
            rec['groups'].append(dict(group=g['group'], kind=g['kind'], layer=g['layer'], size=len(ids), random=g['random'],
                                      linear_gold=-sum(score[i]['gold_score'] for i in ids) if known else None,
                                      linear_circuit=None if g['random'] or not known else -sum(score[i]['circuit_score'] for i in ids),
                                      nodes=members, **r))
        rec['max_abs_diff_vs_source'] = drift          # frozen / real changes vs the saved source gap (shared interventions)
        return rec

    def joint_sets(self, fb, build):
        """Diagnostic circuits.  Main tau: the saved export (sizes checked; node-id Jaccard against a fresh
        re-trace reported as a determinism check).  prefixT: not saved by the source run, recomputed from the
        prefix-from trace; sizes checked against the source build (the source saved no prefix node ids, so the
        main re-trace Jaccard is the id-level check of the same tracing code).  All circuits are saved here."""
        si = self.src_identity
        t_main = float(si['main_tau'])
        main = f'tau{t_main:g}'
        out, checks, big = {}, {}, None
        saved = self.saved_sets(fb, build)[1]
        retrace = C.trace(fb, C.Config(name=main, tau_feat=t_main, tau_head=t_main, tau_mlp=t_main))
        jac = C.id_jaccard(fb, saved, C.sets_of(retrace))
        for name in self.args.diag_configs:
            if name == main:
                out[name] = saved
                checks[name] = dict(source='saved export', sizes_match=True, id_jaccard=jac, id_jaccard_against='fresh re-trace')
            elif name.startswith('prefix'):
                if big is None:
                    t = float(si['prefix_from'])
                    big = C.trace(fb, C.Config(name=f'tau{t:g}', tau_feat=t, tau_head=t, tau_mlp=t))
                s = C.prefix_sets(fb, big, float(name[len('prefix'):]))
                out[name] = s
                checks[name] = dict(source=f"recomputed from tau{float(si['prefix_from']):g}",
                                    sizes_match=C.set_sizes(s) == build['configs'].get(name, {}).get('sizes'),
                                    id_jaccard=jac, id_jaccard_against=f'{main} saved export vs re-trace (prefix ids not saved in source)')
            else:
                raise SystemExit(f'unsupported --diag-configs entry {name} (use {main} or prefixT)')
        return out, checks

    def joint_diag_one(self, row):
        a = self.args
        build = self.source('build', row)
        rec = dict(sample_id=row['sample_id'], source_run=a.source_run)
        if build.get('skipped'):
            rec['skipped'] = build['skipped']
            return rec
        fb, _ = self.frozen(row['text'])
        rec.update(T=fb.T, root_value=float(fb.root), margin=fb.margin)
        sets, rec['set_checks'] = self.joint_sets(fb, build)
        rec['circuits'] = {n: C.nodes_of_sets(fb, S) for n, S in sets.items()}       # saved for reproduction
        refs = A.references_for(fb, self.reference, self.tokenizer, self.cfg['max_length'], range(fb.L))
        mrefs = C.module_refs_for(fb, self.load_mref(), self.tokenizer, self.cfg['max_length'])
        rec['configs'] = {n: {str(s): C.joint_diag(fb, s, S, refs, mrefs, a.closure_tau) for s in a.diag_spans} for n, S in sets.items()}
        return rec

    def select_diag_one(self, row):
        """v1_diag2 part 1: module-selection rules with the saved feature set fixed."""
        a, si = self.args, self.src_identity
        build = self.source('build', row)
        rec = dict(sample_id=row['sample_id'], source_run=a.source_run)
        if build.get('skipped'):
            rec['skipped'] = build['skipped']
            return rec
        fb, _ = self.frozen(row['text'])
        rec.update(T=fb.T, root_value=float(fb.root), margin=fb.margin)
        _, S = self.saved_sets(fb, build)
        t = float(si['main_tau'])
        tr = C.trace(fb, C.Config(name=f'tau{t:g}', tau_feat=t, tau_head=t, tau_mlp=t))     # G of rule A (and C)
        rec['retrace_id_jaccard'] = C.id_jaccard(fb, S, C.sets_of(tr))
        refs = A.references_for(fb, self.reference, self.tokenizer, self.cfg['max_length'], range(fb.L))
        mrefs = C.module_refs_for(fb, self.load_mref(), self.tokenizer, self.cfg['max_length'])
        scores = C.module_scores(fb, tr, mrefs, S)
        rng = random.Random(int(hashlib.sha256(f"{si['seed']}:select_diag:{row['sample_id']}".encode()).hexdigest()[:8], 16))
        rec['spans'] = {str(s): C.selection_diag(fb, s, S, scores, refs, mrefs, rng, a.closure_tau) for s in a.select_spans}
        rec['note'] = f"re-trace id Jaccard {rec['retrace_id_jaccard']:.3f}"
        return rec

    def graph_diag_one(self, row):
        """v1_diag2 part 2: graph-level predictors with LN corrections on the gap interventions."""
        a = self.args
        build, gap = self.source('build', row), self.source('gap', row)
        rec = dict(sample_id=row['sample_id'], source_run=a.source_run)
        if build.get('skipped') or gap.get('skipped'):
            rec['skipped'] = build.get('skipped') or gap.get('skipped')
            return rec
        fb, _ = self.frozen(row['text'])
        rec.update(T=fb.T, root_value=float(fb.root), margin=fb.margin)
        kept, S, picks, groups, same = self.interventions(row, fb, build, gap, rec)
        base = C.graph_baseline(fb)
        score = {n['id']: n for n in kept}
        rec['nodes'], rec['groups'] = [], []
        lin_gap = chk = 0.
        for p in picks:
            r = C.graph_measure(fb, C.edits_of([p]), base)
            lin_gap = max(lin_gap, abs(r['graph_linear']['concept'] + p['gold_score']))
            chk = max([chk] + [abs(r['spliced_live_all'][k] - r['real_spliced'][k]) for k in ('margin', 'concept')])
            rec['nodes'].append(dict({k: p[k] for k in self.NODE_META if k in p}, linear_gold=-p['gold_score'],
                                     linear_circuit=-p['circuit_score'], **r))
        for g in groups:
            r = C.graph_measure(fb, C.edits_of(g['nodes']), base)
            chk = max([chk] + [abs(r['spliced_live_all'][k] - r['real_spliced'][k]) for k in ('margin', 'concept')])
            members = [dict(n, id=C.node_id(n)) for n in g['nodes']]
            ids = [n['id'] for n in members]
            known = all(i in score for i in ids)
            rec['groups'].append(dict(group=g['group'], kind=g['kind'], layer=g['layer'], size=len(ids), random=g['random'],
                                      linear_gold=-sum(score[i]['gold_score'] for i in ids) if known else None, nodes=members, **r))
        rec['graph_linear_vs_linear_gold'] = lin_gap          # graph_linear (frozen LN) must reproduce -gold score
        rec['spliced_live_all_vs_real_spliced'] = chk
        rec['note'] = f"{rec['replay']}; graph_linear vs -gold {lin_gap:.1e}; spliced live-all vs real spliced {chk:.1e}"
        return rec

    def stage_select_diag(self):
        self.diag_loop('select_diag', self.select_diag_one, 'SELECT_DIAG')

    def stage_graph_diag(self):
        self.diag_loop('graph_diag', self.graph_diag_one, 'GRAPH_DIAG')

    def diag_loop(self, sub, fn, label):
        d = self.out / sub
        d.mkdir(exist_ok=True)
        self.load_mref()
        rows = self.rows()
        for n, row in enumerate(rows, 1):
            path = d / fname(row['sample_id'])
            if path.exists():
                continue
            t0 = time.time()
            try:
                rec = fn(row)
            except Exception:
                write_json(self.out / 'logs' / f"failure_{sub}_{fname(row['sample_id'])}",
                           dict(sample_id=row['sample_id'], traceback=traceback.format_exc()))
                raise
            rec['seconds'] = time.time() - t0
            write_json(path, rec)
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            extra = rec.get('skipped') or rec.get('note') or (f"{rec['replay']}, id overlap {rec['pick_id_overlap_with_v1']:.2f}, "
                                           f"diff vs source {rec['max_abs_diff_vs_source']:.1e}" if 'max_abs_diff_vs_source' in rec
                                           else ', '.join(f"{k}: sizes {'ok' if v['sizes_match'] else 'DIFFER'}, id Jaccard {v['id_jaccard']:.3f}"
                                                          for k, v in rec.get('set_checks', {}).items()))
            say(f'{label} {n}/{len(rows)} {row["sample_id"]} {extra} {rec["seconds"]:.0f}s')
        say(f'{label}_COMPLETE')

    def stage_gap_diag(self):
        self.diag_loop('gap_diag', self.gap_diag_one, 'GAP_DIAG')

    def stage_joint_diag(self):
        self.diag_loop('joint_diag', self.joint_diag_one, 'JOINT_DIAG')

    # ------------------------------------------------------------------ scaling
    def stage_scaling(self):
        a = self.args
        d = self.out / 'scaling'
        d.mkdir(exist_ok=True)
        pool = [r['text'] for r in self.dev_rows]
        M = self.cfg['max_length']
        main_cfg = next(c for c in self.configs() if c.name == self.main_name())
        for target in [t for t in a.scaling_lengths if t <= M]:
            for i in range(a.scaling_per_length):
                path = d / f'len{target:03d}_{i}.json'
                if path.exists():
                    continue
                text, j = '', (i * 37) % len(pool)
                while True:
                    cand = (text + ' ' + pool[j % len(pool)]).strip()
                    if len(self.tokenizer(cand)['input_ids']) > target:
                        break
                    text, j = cand, j + 1
                if not text:
                    continue
                fb, _ = self.frozen(text)
                root = 'concept'
                if not fb.concepts:
                    fb, _ = self.frozen(text, 'margin'); root = 'margin'
                rec = dict(target_length=target, T=fb.T, root=root, text_hash=hashlib.sha256(text.encode()).hexdigest())
                with Meter(self.dev) as mt:
                    tr = C.trace(fb, main_cfg)
                    es = C.circuit_edges(fb, tr, emit=False, batch=a.edge_batch)
                rec['adaptive'] = dict(seconds=mt.seconds, peak_mb=mt.peak_mb, nodes=C.summary(fb, tr)['nodes_total'],
                                       targets=es['stats']['targets'], edges=es['stats']['edges'])
                del tr
                with Meter(self.dev) as mt:
                    gold = C.trace(fb, C.Config.gold())
                    ge = C.circuit_edges(fb, gold, emit=False, batch=a.edge_batch)
                rec['exhaustive'] = dict(seconds=mt.seconds, peak_mb=mt.peak_mb, targets=ge['stats']['targets'], edges=ge['stats']['edges'])
                del gold
                with Meter(self.dev) as mt:
                    g = A.build_graph(fb, a.batch)
                rec['v0'] = dict(seconds=mt.seconds, peak_mb=mt.peak_mb, targets=int(sum(g.n_feat)),
                                 edges=int(sum(W.numel() for W in g.W) + g.out_w.numel()))
                del g
                write_json(path, rec)
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                say(f"SCALING T={fb.T} adaptive {rec['adaptive']['seconds']:.2f}s exhaustive {rec['exhaustive']['seconds']:.2f}s "
                    f"v0 {rec['v0']['seconds']:.2f}s")
        say('SCALING_COMPLETE')

    # ------------------------------------------------------------------ report
    @staticmethod
    def ratio_ci(records, key, rng, reps=1000):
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

    @staticmethod
    def span_label(recs, n, s):
        """'L{s}-{end}' with the real last masked SAE layer (10 for the concept root)."""
        return f"L{s}-{recs[0]['configs'][n]['span_sizes'][s]['end']}"

    def load(self, sub):
        ids = {r['sample_id'] for r in self.rows()}
        d = self.out / sub
        if not d.exists():
            return []
        recs = [read_json(p) for p in sorted(d.glob('*.json'))]
        return [r for r in recs if r.get('sample_id') in ids and not r.get('skipped')]

    def stage_report(self):
        a = self.args
        rep = self.out / f'report_{a.sample_offset}_{a.samples}'
        rep.mkdir(exist_ok=True)
        fmt = lambda v, n=3: '—' if v is None else f'{v:.{n}f}'
        mean = lambda xs: float(np.mean(xs)) if len(xs) else None
        recs = self.load('build')
        lines = [f'# Module-aware adaptive concept circuits ({a.sae_set}, run {a.run_id})', '',
                 f'Rows {a.sample_offset}..{a.sample_offset + a.samples - 1} of the concept-development set; with a circuit: {len(recs)}.',
                 'Circuit quality: SFC faithfulness F / completeness C (real model, position/role mean ablation, Figure-3',
                 'normalisation on sample means, 95% bootstrap CI). Main configuration: ' + self.main_name() + '.', '']
        if recs:
            names = list(recs[0]['configs'])
            # ---------------- checks
            chk = dict(frozen_exactness=max(r['exactness']['max'] for r in recs), module_exactness=max(r['module_exactness'] for r in recs),
                       exhaustive_vs_v0_features=max(r['structural_consistency']['feature_score_vs_v0'] for r in recs),
                       exhaustive_vs_v0_tokens=max(r['structural_consistency']['token_score_vs_v0'] for r in recs),
                       accounting_rel=max([r['exhaustive']['summary']['accounting_max_rel_residual'] for r in recs] +
                                          [r['configs'][n]['summary']['accounting_max_rel_residual'] for r in recs for n in names
                                           if 'summary' in r['configs'][n]]),
                       intrinsic_bias_gap=max([r['exhaustive']['edge_stats']['bias_gap_abs'] for r in recs] +
                                              [r['configs'][n]['edge_stats']['bias_gap_abs'] for r in recs for n in names if 'edge_stats' in r['configs'][n]]),
                       outflow_gap=max([r['exhaustive']['edge_stats']['outflow_gap_abs'] for r in recs] +
                                       [r['configs'][n]['edge_stats']['outflow_gap_abs'] for r in recs for n in names if 'edge_stats' in r['configs'][n]]))
            lines += ['## Exactness and consistency (max over rows and configurations)', '']
            lines += [f'- {k}: {v:.2e}' for k, v in chk.items()]
            lines += ['', 'Structural consistency: the exhaustive trace (no pruning, no QK, same frozen rules) must reproduce v0.', '']
            # ---------------- size, recall, cost
            rows_c = []
            for n in names:
                rc = [r['configs'][n] for r in recs]
                fam = {k: mean([c['recall']['family_weighted'][k] for c in rc if c['recall']['family_weighted'][k] is not None])
                       for k in ('feature', 'head', 'mlp')}
                band = {}
                for b, ls in BANDS.items():
                    v = [c['recall']['feature'][str(l)]['weighted'] for c in rc for l in ls
                         if str(l) in c['recall']['feature'] and c['recall']['feature'][str(l)]['weighted'] is not None]
                    band[f'feature_recall_{b}'] = mean(v)
                atsize = mean([v['at_size'] for c in rc for v in c['recall']['feature'].values() if v['at_size'] is not None])
                jac = mean([v['jaccard'] for c in rc for v in c['v0_overlap']['layers'].values() if v['jaccard'] is not None])
                sizes = [c['summary']['sizes'] if 'summary' in c else c['sizes'] for c in rc]
                row = dict(config=n, features=mean([sum(s['feat'].values()) for s in sizes]), heads=mean([sum(s['head'].values()) for s in sizes]),
                           mlps=mean([sum(s['mlp'].values()) for s in sizes]), **{f'recall_{k}': v for k, v in fam.items()}, **band,
                           feature_recall_at_size=atsize, edge_flow_recall=mean([c['edge_flow_recall'] for c in rc if c.get('edge_flow_recall') is not None]),
                           v0_jaccard=jac)
                if 'cost' in rc[0]:
                    row.update(seconds=mean([c['cost']['seconds'] for c in rc]), peak_mb=mean([c['cost']['peak_mb'] for c in rc if c['cost']['peak_mb'] is not None]),
                               targets=mean([c['cost']['targets'] for c in rc]), edges=mean([c['cost']['edges'] for c in rc]))
                rows_c.append(row)
            ex = dict(config='exhaustive', seconds=mean([r['exhaustive']['seconds'] for r in recs]),
                      peak_mb=mean([r['exhaustive']['peak_mb'] for r in recs if r['exhaustive']['peak_mb'] is not None]),
                      targets=mean([r['exhaustive']['edge_stats']['targets'] for r in recs]), edges=mean([r['exhaustive']['edge_stats']['edges'] for r in recs]))
            v0 = dict(config='v0_full_graph', seconds=mean([r['v0']['seconds'] for r in recs]),
                      peak_mb=mean([r['v0']['peak_mb'] for r in recs if r['v0']['peak_mb'] is not None]),
                      targets=mean([r['v0']['targets'] for r in recs]), edges=mean([r['v0']['edges'] for r in recs]))
            wf.csv_write(rep / 'size_recall_cost.csv', rows_c + [ex, v0])
            lines += ['## Size, recall against the exhaustive trace, overlap with v0', '',
                      '| config | features | heads | MLPs | recall feat | recall head | recall MLP | feat recall L7-8 | L9-10 | at size | edge-flow recall | v0 Jaccard |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            for r in rows_c:
                lines.append(f"| {r['config']} | {fmt(r['features'], 0)} | {fmt(r['heads'], 0)} | {fmt(r['mlps'], 0)} | {fmt(r['recall_feature'])} | "
                             f"{fmt(r['recall_head'])} | {fmt(r['recall_mlp'])} | {fmt(r['feature_recall_L7-8'])} | {fmt(r['feature_recall_L9-10'])} | "
                             f"{fmt(r['feature_recall_at_size'])} | {fmt(r['edge_flow_recall'])} | {fmt(r['v0_jaccard'])} |")
            lines += ['', 'Recall = share of the exhaustive |score| (unrestricted gradient) covered by the kept nodes; edge-flow recall = share of',
                      'the exhaustive graph\'s |flow| on edges between kept nodes.  prefix* = nested sets of the largest trace.', '',
                      '## Measured cost per row (GPU, synchronised; trace + edges with both weights)', '',
                      '| config | seconds | x exhaustive | x v0 | peak MB | targets | edges |', '|---|---:|---:|---:|---:|---:|---:|']
            for r in [x for x in rows_c if 'seconds' in x] + [ex, v0]:
                lines.append(f"| {r['config']} | {fmt(r['seconds'])} | {fmt(r['seconds'] / ex['seconds'] if ex['seconds'] else None, 2)} | "
                             f"{fmt(r['seconds'] / v0['seconds'] if v0['seconds'] else None, 2)} | {fmt(r['peak_mb'], 0)} | {fmt(r['targets'], 0)} | {fmt(r['edges'], 0)} |")
            lines.append('')
            # ---------------- F/C
            rng = np.random.default_rng(42)
            fc_rows = []
            for n in names:
                if n not in recs[0]['fc']:
                    continue
                for s, by_mode in recs[0]['fc'][n].items():
                    for mode, by_em in by_mode.items():
                        for em, by_meth in by_em.items():
                            for meth in by_meth:
                                rr = [r['fc'][n][s][mode][em][meth] for r in recs]
                                for key in ('concept', 'margin'):
                                    sc = A.sfc_scores(rr, key)
                                    ci = self.ratio_ci(rr, key, rng)
                                    sz = mean([r['configs'][n]['span_sizes'][s]['features'] for r in recs])
                                    fc_rows.append(dict(config=n, span=self.span_label(recs, n, s), mode=mode, error_mode=em, method=meth, metric=key,
                                                        features=sz, faithfulness=sc['faithfulness'], f_ci_low=ci[0], f_ci_high=ci[1],
                                                        completeness=sc['completeness'], c_ci_low=ci[2], c_ci_high=ci[3],
                                                        retention=self.retention(rr, key), r_ci_low=ci[4], r_ci_high=ci[5],
                                                        denominator=sc.get('denominator'), n=sc['n']))
            wf.csv_write(rep / 'faithfulness_completeness.csv', fc_rows)
            for key in ('margin', 'concept'):
                lines += [f'## F/C, main configuration, metric = {key}, error mode default', '',
                          '| span | mode | method | F [95% CI] | C [95% CI] | retention [95% CI] |', '|---|---|---|---|---|---|']
                for r in fc_rows:
                    if r['config'] == self.main_name() and r['metric'] == key and r['error_mode'] == 'default':
                        lines.append(f"| {r['span']} | {r['mode']} | {r['method']} | {fmt(r['faithfulness'])} [{fmt(r['f_ci_low'])}, {fmt(r['f_ci_high'])}] | "
                                     f"{fmt(r['completeness'])} [{fmt(r['c_ci_low'])}, {fmt(r['c_ci_high'])}] | "
                                     f"{fmt(r['retention'])} [{fmt(r['r_ci_low'])}, {fmt(r['r_ci_high'])}] |")
                lines.append('')
            lines += ['Spans mask the SAE layers s..10 (concept root): the Layer-11 concept read-out and the heads feeding it are never',
                      'masked, so every condition recomputes the concepts from the real model; both read-outs use the same conditions.',
                      'retention = mean m(circuit) / mean m(full) (0 baseline, independent of the empty graph).',
                      'All configurations, keep mode and prefix sets: faithfulness_completeness.csv.', '']
            # ---------------- coverage
            cov = [r['coverage'] for r in recs]
            kk = [k for k in cov[0] if k.startswith('top') and k.endswith('overlap_with_frozen_total')][0]
            kc = [k for k in cov[0] if k.endswith('_connected')][0]
            lines += ['## Input-token coverage (main circuit)', '',
                      f"- abs token share of the root mass (tokens / (tokens + errors + decoder biases + pruned + intrinsic biases)): "
                      f"{fmt(mean([c['abs_token_share'] for c in cov if c['abs_token_share'] is not None]))}",
                      f"- {kk}: {fmt(mean([c[kk] for c in cov]))};  {kc}: {fmt(mean([c[kc] for c in cov]))}",
                      f"- Spearman(circuit token scores, frozen total): {fmt(mean([c['spearman_vs_frozen_total'] for c in cov if c['spearman_vs_frozen_total'] is not None]))}", '']
            self.figures(recs, rows_c, ex, v0, fc_rows, rep)
        lines += self.gap_report(rep)
        lines += self.scaling_report(rep, recs)
        (rep / 'summary.md').write_text('\n'.join(lines), encoding='utf-8')
        say(f'REPORT {rep / "summary.md"}')
        print('\n'.join(lines))

    def gap_report(self, rep):
        recs = self.load('gap')
        if not recs:
            return ['## Interventions', 'gap stage not run yet.', '']
        fmt = lambda v: '—' if v is None else f'{v:.3f}'
        nodes = [dict(n, sample_id=r['sample_id']) for r in recs for n in r['nodes']]
        groups = [dict(g, sample_id=r['sample_id']) for r in recs for g in r['groups']]
        variants = ['frozen', 'spliced', 'live_attn', 'live_ln', 'live_gates', 'qk_first_order', 'plug_real_patterns', 'live_all']
        flat = []
        for n in nodes:
            row = {k: n.get(k) for k in ('sample_id', 'id', 'kind', 'layer', 'pick', 'circuit_score', 'gold_score', 'pattern_change_l1')}
            for key in ('concept', 'margin'):
                row[f'real_{key}'] = n['real'][key]
                for v in variants:
                    row[f'{v}_{key}'] = n[v][key]
                row[f'interaction_{key}'] = n['interaction'][key]
            row['linear_gold_concept'], row['linear_circuit_concept'] = n['linear_gold'], n['linear_circuit']
            flat.append(row)
        wf.csv_write(rep / 'interventions_nodes.csv', flat)
        out = ['## Interventions: predicted vs real effect (single nodes of the main circuit)', '',
               'MAE / median absolute error / Spearman against the real-model change; lower MAE is better.  linear_* = graph-linear',
               'prediction (exhaustive / circuit score); qk_first_order = frozen + <dR/dP, P_real - P_clean>; plug = frozen chain with',
               'the real intervened patterns; live_all must equal real (check).', '']
        from sfc_alti.adaptive_circuit import spearman
        for key in ('concept', 'margin'):
            out += [f'### read-out: {key}', '', '| nodes | predictor | n | MAE | median AE | Spearman |', '|---|---|---:|---:|---:|---:|']
            preds = variants + (['linear_gold', 'linear_circuit'] if key == 'concept' else [])
            stats = []
            for kind in ('feature', 'mlp', 'head', 'all'):
                sub = [r for r in flat if kind == 'all' or r['kind'] == kind]
                if not sub:
                    continue
                real = np.array([r[f'real_{key}'] for r in sub])
                for p in preds:
                    col = f'{p}_{key}' if not p.startswith('linear') else f'{p}_concept'
                    pr = np.array([r[col] for r in sub])
                    err = np.abs(pr - real)
                    st = dict(read_out=key, nodes=kind, predictor=p, n=len(sub), mae=float(err.mean()), median_ae=float(np.median(err)),
                              spearman=spearman(pr.tolist(), real.tolist()))
                    stats.append(st)
                    out.append(f"| {kind} | {p} | {st['n']} | {fmt(st['mae'])} | {fmt(st['median_ae'])} | {fmt(st['spearman'])} |")
            wf.csv_write(rep / f'interventions_error_{key}.csv', stats)
            sens = {v: float(np.mean([abs(r[f'{v}_{key}'] - r[f'frozen_{key}']) for r in flat])) for v in ('live_attn', 'live_ln', 'live_gates', 'live_all')}
            out += ['', f"Factor sensitivity (mean |change - frozen change|): attention {fmt(sens['live_attn'])}, LN {fmt(sens['live_ln'])}, "
                    f"gates {fmt(sens['live_gates'])}, all {fmt(sens['live_all'])}; mean |interaction| "
                    f"{fmt(float(np.mean([abs(r[f'interaction_{key}']) for r in flat])))} (not an additive decomposition).", '']
        grows = []
        for g in groups:
            row = {k: g.get(k) for k in ('sample_id', 'group', 'kind', 'layer', 'size', 'linear_gold', 'linear_circuit')}
            for key in ('concept', 'margin'):
                row[f'real_{key}'] = g['real'][key]
                for v in ('frozen', 'qk_first_order', 'plug_real_patterns', 'live_all'):
                    row[f'{v}_{key}'] = g[v][key]
            grows.append(row)
        wf.csv_write(rep / 'interventions_groups.csv', grows)
        out += ['### Module groups (all kept heads / MLPs of one layer vs a random group of the same size; read-out margin)', '',
                '| group type | n | mean |real| | MAE frozen | MAE QK first order | MAE plug |', '|---|---:|---:|---:|---:|---:|']
        for gt in ('kept_heads', 'random_heads', 'kept_mlps', 'random_mlps'):
            sub = [r for r in grows if r['group'].startswith(gt)]
            if sub:
                real = np.array([r['real_margin'] for r in sub])
                mae = lambda c: float(np.mean(np.abs(np.array([r[c] for r in sub]) - real)))
                out.append(f"| {gt} | {len(sub)} | {fmt(float(np.mean(np.abs(real))))} | {fmt(mae('frozen_margin'))} | "
                           f"{fmt(mae('qk_first_order_margin'))} | {fmt(mae('plug_real_patterns_margin'))} |")
        out.append('')
        return out

    def scaling_report(self, rep, recs):
        d = self.out / 'scaling'
        rows = [dict(source='dev', T=r['T'], adaptive=r['configs'][self.main_name()]['cost']['seconds'], exhaustive=r['exhaustive']['seconds'],
                     v0=r['v0']['seconds']) for r in recs]
        if d.exists():
            for p in sorted(d.glob('*.json')):
                s = read_json(p)
                rows.append(dict(source='concatenated', T=s['T'], adaptive=s['adaptive']['seconds'], exhaustive=s['exhaustive']['seconds'],
                                 v0=s['v0']['seconds']))
        if not rows:
            return ['## Cost vs length', 'no data.', '']
        wf.csv_write(rep / 'scaling.csv', rows)
        out = ['## Cost vs sentence length (seconds per row; dev rows + concatenated rows)', '',
               '| T bucket | n | adaptive | exhaustive | v0 |', '|---|---:|---:|---:|---:|']
        for lo, hi in ((0, 16), (16, 32), (32, 64), (64, 96), (96, 129)):
            sub = [r for r in rows if lo < r['T'] <= hi]
            if sub:
                out.append(f"| {lo + 1}-{hi} | {len(sub)} | {np.mean([r['adaptive'] for r in sub]):.3f} | "
                           f"{np.mean([r['exhaustive'] for r in sub]):.3f} | {np.mean([r['v0'] for r in sub]):.3f} |")
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(5, 3.6))
            for k in ('adaptive', 'exhaustive', 'v0'):
                ax.scatter([r['T'] for r in rows], [r[k] for r in rows], s=10, label=k)
            ax.set_xlabel('tokens T'); ax.set_ylabel('seconds per row'); ax.set_yscale('log'); ax.legend(fontsize=7)
            fig.tight_layout(); fig.savefig(rep / 'cost_vs_length.png', dpi=150); plt.close(fig)
        except Exception as exc:
            say(f'scaling figure skipped: {exc}')
        out.append('')
        return out

    def figures(self, recs, rows_c, ex, v0, fc_rows, rep):
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
        except Exception as exc:
            say(f'figures skipped: {exc}'); return
        a = self.args
        taus = [f'tau{t:g}' for t in a.taus]
        fig, axes = plt.subplots(1, len(a.span_starts), figsize=(4.5 * len(a.span_starts), 3.6), squeeze=False)
        main = self.main_name()
        for ax, s in zip(axes[0], a.span_starts):
            span = self.span_label(recs, main, str(s))
            for meth in ('adaptive', 'oneshot', 'top_activation', 'random', 'v0'):
                pts = sorted((r['features'], r['faithfulness'], r['completeness']) for r in fc_rows if r['config'] in taus and
                             r['span'] == span and r['method'] == meth and r['mode'] == 'features' and r['error_mode'] == 'default'
                             and r['metric'] == 'margin' and r['faithfulness'] is not None)
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], 'o-', label=f'{meth} F')
                    ax.plot([p[0] for p in pts], [p[2] for p in pts], 'x--', alpha=.6, label=f'{meth} C')
            ax.set_title(f'layers {span[1:]} (features, margin)'); ax.set_xlabel('features in span'); ax.set_xscale('log')
            ax.axhline(1, c='k', lw=.5); ax.axhline(0, c='k', lw=.5)
        axes[0][-1].legend(fontsize=6)
        fig.tight_layout(); fig.savefig(rep / 'fc_vs_size.png', dpi=150); plt.close(fig)
        fig, ax = plt.subplots(figsize=(5, 3.6))
        span = self.span_label(recs, main, str(a.span_starts[-1]))
        for r in rows_c:
            if 'seconds' not in r:
                continue
            f = [x['faithfulness'] for x in fc_rows if x['config'] == r['config'] and x['span'] == span and x['mode'] == 'joint'
                 and x['error_mode'] == 'default' and x['method'] == 'adaptive' and x['metric'] == 'margin']
            if f and f[0] is not None:
                ax.scatter(r['seconds'], f[0]); ax.annotate(r['config'], (r['seconds'], f[0]), fontsize=6)
        ax.axvline(ex['seconds'], c='k', ls='--', lw=.6, label='exhaustive'); ax.axvline(v0['seconds'], c='r', ls=':', lw=.6, label='v0')
        ax.set_xscale('log'); ax.set_xlabel('seconds per row (trace + edges)'); ax.set_ylabel(f'F (joint, {span}, margin)'); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(rep / 'quality_vs_cost.png', dpi=150); plt.close(fig)

    # ------------------------------------------------------------------ diagnostic report (v1_diag)
    LN_MAIN = ['frozen', 'live_attn', 'live_ln', 'live_gates', 'qk_first_order', 'plug_real_patterns', 'ln_first_order',
               'ln_real_sigma', 'ln_first_order+qk_first_order', 'live_ln_attn', 'live_ln_gates', 'ln_real_sigma_patterns',
               'ln_real_sigma_patterns_gates', 'live_all']
    INTERACTIONS = ['interaction', 'interaction_ln_attn', 'interaction_ln_gates']
    JOINT_CONDS = ['features|default', 'features|keep', 'modules|default', 'joint|default', 'joint|keep',
                   'joint_closure|default', 'joint_closure|keep', 'upper_features|default', 'upper_modules|default', 'upper_joint|default']

    @staticmethod
    def csv_rows(path, rows):
        """csv_write with the union of the keys (rows of different sections in one file)."""
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        wf.csv_write(path, [{k: r.get(k) for k in keys} for r in rows])

    def diag_load(self, sub):
        ids = {r['sample_id'] for r in self.rows()}
        d = self.out / sub
        recs = [read_json(p) for p in sorted(d.glob('*.json'))] if d.exists() else []
        return [r for r in recs if r.get('sample_id') in ids and not r.get('skipped')]

    def stage_diag_report(self):
        a = self.args
        rep = self.out / f'report_{a.sample_offset}_{a.samples}'
        rep.mkdir(exist_ok=True)
        lines = [f'# Challenge 1 diagnostics: LayerNorm correction and joint ablation ({a.sae_set}, {a.source_run} -> {a.run_id})', '',
                 f'Development rows {a.sample_offset}..{a.sample_offset + a.samples - 1} only (held-out rows untouched).  Circuits are read',
                 f'from {a.source_run} (main circuit: saved export; prefix sets: recomputed and checked against the saved sizes), not rebuilt.', '']
        lines += self.ln_report(rep)
        lines += self.joint_report(rep)
        (rep / 'summary.md').write_text('\n'.join(lines), encoding='utf-8')
        say(f'REPORT {rep / "summary.md"}')
        print('\n'.join(lines))

    def ln_report(self, rep):
        from sfc_alti.adaptive_circuit import spearman
        recs = self.diag_load('gap_diag')
        if not recs:
            return ['## 1. LayerNorm correction', 'gap_diag not run yet.', '']
        fmt = lambda v: '—' if v is None else f'{v:.3f}'
        nodes = [n for r in recs for n in r['nodes']]
        groups = [g for r in recs for g in r['groups']]
        units = {'single': nodes, 'single_feature': [n for n in nodes if n['kind'] == 'feature'],
                 'single_head': [n for n in nodes if n['kind'] == 'head'], 'single_mlp': [n for n in nodes if n['kind'] == 'mlp'],
                 'head_groups': [g for g in groups if g['kind'] == 'head'], 'mlp_groups': [g for g in groups if g['kind'] == 'mlp']}
        decomp = ['live_ln1', 'live_ln2'] + sorted([k for k in nodes[0] if k.startswith('live_ln_L')], key=lambda k: int(k[9:]))
        preds = self.LN_MAIN + decomp
        rows, irows, table = [], [], {}
        for unit, items in units.items():
            if not items:
                continue
            for key in ('concept', 'margin'):
                real = np.array([x['real'][key] for x in items])
                for p in preds:
                    pr = np.array([x[p][key] for x in items])
                    err = np.abs(pr - real)
                    row = dict(unit=unit, read_out=key, predictor=p, n=len(items), mae=float(err.mean()), median_ae=float(np.median(err)),
                               spearman=spearman(pr.tolist(), real.tolist()))
                    rows.append(row); table[(unit, key, p)] = row
                for ik in self.INTERACTIONS:
                    irows.append(dict(unit=unit, read_out=key, interaction=ik, n=len(items),
                                      mean_abs=float(np.mean([abs(x[ik][key]) for x in items])), mean_abs_real=float(np.abs(real).mean())))
        wf.csv_write(rep / 'diag_ln_predictors.csv', rows)
        wf.csv_write(rep / 'diag_ln_interactions.csv', irows)
        chk = max(abs(x['ln_real_sigma_patterns_gates'][k] - x['real'][k]) for x in nodes + groups for k in ('concept', 'margin'))
        src = max(r['max_abs_diff_vs_source'] for r in recs)
        n_exact = sum(1 for r in recs if r['replay_exact'])
        out = ['## 1. LayerNorm correction of the frozen-chain predictions (gap_diag)', '',
               f'{len(recs)} rows, {len(nodes)} single nodes, {len(units["head_groups"])} head groups, {len(units["mlp_groups"])} MLP groups.',
               f'Interventions: v1 random nodes / groups replayed exactly in {n_exact}/{len(recs)} rows'
               + ('' if n_exact == len(recs) else f'; **随机组与 v1 不同** in {len(recs) - n_exact} rows (random nodes / groups redrawn with a'
                  ' new fixed seed; top nodes and kept-head / kept-MLP groups are fixed by the circuit; every predictor recomputed)')
               + f".  Mean node-id overlap of the single nodes with v1: {np.mean([r['pick_id_overlap_with_v1'] for r in recs]):.3f}.",
               f'Checks: |ln_real_sigma + real patterns + live gates - real| max {chk:.1e} (must be ~0); frozen / real changes vs the saved',
               f'{self.args.source_run} gap max |diff| {src:.1e}.', '',
               'Predictors: ln_first_order = clean-point full LN Jacobian on the increment (deployable, no real forward; prediction only,',
               'never used for graph edges: J(x) x = 0 for LN); ln_real_sigma = real sigma of the same intervention (diagnostic);',
               '+_patterns / +_patterns_gates also plug the real patterns / live gates; live_* = chain with those factors recomputed.', '']
        for key in ('concept', 'margin'):
            out += [f'### read-out: {key} (MAE / median AE / Spearman vs the real change)', '',
                    '| predictor | single MAE | med | ρ | head groups MAE | med | ρ | MLP groups MAE | med | ρ |',
                    '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            for p in self.LN_MAIN:
                cells = []
                for unit in ('single', 'head_groups', 'mlp_groups'):
                    r = table.get((unit, key, p))
                    cells += [fmt(r['mae']), fmt(r['median_ae']), fmt(r['spearman'])] if r else ['—'] * 3
                out.append(f'| {p} | ' + ' | '.join(cells) + ' |')
            out.append('')
        out += ['### Interaction terms (mean |term|; sensitivity analysis, NOT an additive decomposition)', '',
                '| unit | read-out | all factors | LN x attention | LN x gates | mean |real| |', '|---|---|---:|---:|---:|---:|']
        for unit in ('single', 'head_groups', 'mlp_groups'):
            for key in ('concept', 'margin'):
                ir = {r['interaction']: r for r in irows if r['unit'] == unit and r['read_out'] == key}
                if ir:
                    out.append(f"| {unit} | {key} | {fmt(ir['interaction']['mean_abs'])} | {fmt(ir['interaction_ln_attn']['mean_abs'])} | "
                               f"{fmt(ir['interaction_ln_gates']['mean_abs'])} | {fmt(ir['interaction']['mean_abs_real'])} |")
        out += ['', '### LN decomposition (MAE, single nodes): which LN sites carry the frozen-chain gap', '',
                '| read-out | frozen | live LN (all) | LN1 only | LN2 only | ' + ' | '.join(d[5:].replace('_', ' ') for d in decomp[2:]) + ' |',
                '|---|' + '---:|' * (4 + len(decomp) - 2)]
        for key in ('concept', 'margin'):
            out.append(f'| {key} | ' + ' | '.join(fmt(table[('single', key, p)]['mae']) for p in ['frozen', 'live_ln'] + decomp) + ' |')
        m = {p: table[('single', 'concept', p)]['mae'] for p in ('frozen', 'live_attn', 'live_ln', 'live_ln_attn', 'ln_first_order', 'ln_real_sigma')}
        # stale-LN hypothesis: making attention live HURTS with frozen LN, but (almost) not once LN is live
        d_frozen_ln = m['live_attn'] - m['frozen']           # MAE change from live attention, LN frozen
        d_live_ln = m['live_ln_attn'] - m['live_ln']         # MAE change from live attention, LN live
        stale = d_frozen_ln > 0 and abs(d_live_ln) < .25 * d_frozen_ln
        out += ['', 'Automatic reading (concept, single nodes; check against the tables): '
                f"ln_first_order MAE {m['ln_first_order']:.3f} vs frozen {m['frozen']:.3f} -> "
                + ('the deployable LN correction helps' if m['ln_first_order'] < m['frozen'] else 'the deployable LN correction does not help')
                + f"; making attention live changes the MAE by {d_frozen_ln:+.3f} with frozen LN and by {d_live_ln:+.3f} with live LN -> "
                + ('consistent with "attention alone is worse because LN keeps the old denominators"' if stale
                   else 'the stale-LN explanation of the live-attention result is not supported')
                + '.', '']
        self.ln_figure(rep, table, decomp)
        return out

    def ln_figure(self, rep, table, decomp):
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
        except Exception as exc:
            say(f'figure skipped: {exc}'); return
        names = ['frozen', 'live_ln'] + decomp
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
        for ax, key in zip(axes, ('concept', 'margin')):
            for j, unit in enumerate(('single', 'head_groups', 'mlp_groups')):
                v = [table[(unit, key, p)]['mae'] if (unit, key, p) in table else np.nan for p in names]
                ax.bar(np.arange(len(names)) + (j - 1) * .27, v, width=.27, label=unit)
            ax.set_xticks(range(len(names))); ax.set_xticklabels([n.replace('live_', '') for n in names], rotation=45, fontsize=7)
            ax.set_ylabel('MAE vs real'); ax.set_title(f'LN decomposition ({key})')
        axes[-1].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(rep / 'ln_decomposition.png', dpi=150); plt.close(fig)

    def harm_interaction(self, rf, rm, rj, key, rng, reps=1000):
        """D3: harm = 1 - F per mode (Figure-3 F on sample means); interaction = harm_joint -
        harm_features - harm_modules with a paired bootstrap 95% CI (same resamples for all modes)."""
        arr = lambda rr: {k: np.array([r[k][key] for r in rr]) for k in ('full', 'empty', 'circuit')}
        d = [arr(x) for x in (rf, rm, rj)]
        F = lambda x, ix: (x['circuit'][ix].mean() - x['empty'][ix].mean()) / (x['full'][ix].mean() - x['empty'][ix].mean())
        n = len(rf)
        val = lambda ix: (1 - F(d[2], ix)) - (1 - F(d[0], ix)) - (1 - F(d[1], ix))
        ix0 = np.arange(n)
        bs = [val(rng.integers(0, n, n)) for _ in range(reps)] if n > 1 else [np.nan]
        lo, hi = np.nanquantile(bs, [.025, .975])
        return dict(harm_features=float(1 - F(d[0], ix0)), harm_modules=float(1 - F(d[1], ix0)), harm_joint=float(1 - F(d[2], ix0)),
                    interaction=float(val(ix0)), ci_low=float(lo), ci_high=float(hi))

    def joint_report(self, rep):
        recs = self.diag_load('joint_diag')
        if not recs:
            return ['## 2. Joint-mode diagnosis', 'joint_diag not run yet.', '']
        fmt = lambda v: '—' if v is None else f'{v:.3f}'
        mean = lambda xs: float(np.mean(xs)) if len(xs) else None
        end = self.model.config.num_hidden_layers - 2                  # concept root: spans end at L10
        rng = np.random.default_rng(42)
        rows, drows, verdicts = [], [], []
        out = ['## 2. Joint-mode diagnosis (joint_diag)', '', f'{len(recs)} rows.  Circuits (saved in joint_diag/<sample>.json -> circuits):', '']
        for n in recs[0]['set_checks']:
            cs = [r['set_checks'][n] for r in recs]
            out.append(f"- {n}: {cs[0]['source']}; per-site sizes match the source build in {sum(c['sizes_match'] for c in cs)}/{len(cs)} rows; "
                       f"node-id Jaccard ({cs[0]['id_jaccard_against']}) mean {np.mean([c['id_jaccard'] for c in cs]):.4f}, "
                       f"min {min(c['id_jaccard'] for c in cs):.4f}")
        out += ['', 'Implementation checks (hook order, empty complements, all-node circuit = clean, error handling, modules after the',
                "span's last SAE layer never ablated) are unit tests (tests.test_adaptive_circuit, test_joint_* / test_span_end_*); run this",
                'stage only after they pass.  Upper bound = circuit of every active node, default error mode (errors still ablated);',
                'upper_modules is the clean model by construction (F = 1).', '']
        for n in recs[0]['configs']:
            for s in recs[0]['configs'][n]:
                span = f'L{s}-{end}'
                per = {c: [r['configs'][n][s]['conditions'][c] for r in recs] for c in self.JOINT_CONDS}
                for key in ('concept', 'margin'):
                    for c, rr in per.items():
                        sc = A.sfc_scores(rr, key)
                        ci = self.ratio_ci(rr, key, rng)
                        rows.append(dict(section='D1/D4/D5', config=n, span=span, condition=c, metric=key, n=sc['n'],
                                         m_clean=mean([x['full'][key] for x in rr]), m_empty=mean([x['empty'][key] for x in rr]),
                                         m_circuit=mean([x['circuit'][key] for x in rr]), m_complement=mean([x['complement'][key] for x in rr]),
                                         F=sc['faithfulness'], f_ci_low=ci[0], f_ci_high=ci[1], C=sc['completeness'], c_ci_low=ci[2],
                                         c_ci_high=ci[3], retention=self.retention(rr, key), r_ci_low=ci[4], r_ci_high=ci[5]))
                    hi = self.harm_interaction(per['features|default'], per['modules|default'], per['joint|default'], key, rng)
                    rows.append(dict(section='D3', config=n, span=span, condition='harm_joint - harm_features - harm_modules', metric=key,
                                     n=len(recs), **hi))
                rows.append(dict(section='D4', config=n, span=span, condition='closure', metric='nodes',
                                 kept_heads=mean([r['configs'][n][s]['span_modules_kept']['head'] for r in recs]),
                                 kept_mlps=mean([r['configs'][n][s]['span_modules_kept']['mlp'] for r in recs]),
                                 added_heads=mean([r['configs'][n][s]['closure_added']['head'] for r in recs]),
                                 added_mlps=mean([r['configs'][n][s]['closure_added']['mlp'] for r in recs])))
                for cond in ('features', 'joint', 'joint_closure'):
                    acc = {}
                    for r in recs:
                        for d in r['configs'][n][s]['drift'][cond]:
                            if d['rel_l2'] is not None:
                                acc.setdefault((d['kind'], d['layer']), []).append(d['rel_l2'])
                    for (kind, layer), v in sorted(acc.items(), key=lambda x: (x[0][0], x[0][1])):
                        drows.append(dict(config=n, span=span, condition=cond, kind=kind, layer=layer, rows=len(v),
                                          mean_rel_l2=float(np.mean(v)), median_rel_l2=float(np.median(v))))
        self.csv_rows(rep / 'joint_diagnosis.csv', rows)
        if drows:
            wf.csv_write(rep / 'joint_drift.csv', drows)
        get = lambda n, span, c, key: next(x for x in rows if x['section'] == 'D1/D4/D5' and x['config'] == n and x['span'] == span
                                           and x['condition'] == c and x['metric'] == key)
        for n in recs[0]['configs']:
            out += [f'### {n}: raw read-outs and F / C (concept metric; margin in joint_diagnosis.csv)', '',
                    '| span | condition | m(clean) | m(∅) | m(C) | m(complement) | F [95% CI] | C | retention |',
                    '|---|---|---:|---:|---:|---:|---|---:|---:|']
            for s in recs[0]['configs'][n]:
                span = f'L{s}-{end}'
                for c in self.JOINT_CONDS:
                    x = get(n, span, c, 'concept')
                    out.append(f"| {span} | {c} | {fmt(x['m_clean'])} | {fmt(x['m_empty'])} | {fmt(x['m_circuit'])} | {fmt(x['m_complement'])} | "
                               f"{fmt(x['F'])} [{fmt(x['f_ci_low'])}, {fmt(x['f_ci_high'])}] | {fmt(x['C'])} | {fmt(x['retention'])} |")
            out += ['', '| span | harm features | harm modules | harm joint | interaction [95% CI] | modules kept (heads / MLPs) | closure adds (heads / MLPs) |',
                    '|---|---:|---:|---:|---|---|---|']
            for s in recs[0]['configs'][n]:
                span = f'L{s}-{end}'
                h = next(x for x in rows if x['section'] == 'D3' and x['config'] == n and x['span'] == span and x['metric'] == 'concept')
                c4 = next(x for x in rows if x['section'] == 'D4' and x['config'] == n and x['span'] == span)
                out.append(f"| {span} | {fmt(h['harm_features'])} | {fmt(h['harm_modules'])} | {fmt(h['harm_joint'])} | "
                           f"{fmt(h['interaction'])} [{fmt(h['ci_low'])}, {fmt(h['ci_high'])}] | {c4['kept_heads']:.1f} / {c4['kept_mlps']:.1f} | "
                           f"{c4['added_heads']:.1f} / {c4['added_mlps']:.1f} |")
                # ---- automatic verdict (concept metric, default error mode)
                ff, fj, fc = (get(n, span, c, 'concept') for c in ('features|default', 'joint|default', 'joint_closure|default'))
                gap_e = abs(fj['m_empty'] - ff['m_empty'])
                comparable = gap_e <= 1e-3 * max(abs(ff['m_clean'] - ff['m_empty']), 1e-12)
                onset = None
                dj = {(d['layer']): d['mean_rel_l2'] for d in drows if d['config'] == n and d['span'] == span and d['condition'] == 'joint' and d['kind'] == 'feature'}
                dfe = {(d['layer']): d['mean_rel_l2'] for d in drows if d['config'] == n and d['span'] == span and d['condition'] == 'features' and d['kind'] == 'feature'}
                for layer in sorted(dj):
                    if layer in dfe and dj[layer] - dfe[layer] > .05:
                        onset = layer; break
                if not comparable:
                    v = f'分母不可比（m(∅) joint {fj["m_empty"]:.3f} vs features {ff["m_empty"]:.3f}）'
                elif None in (ff['F'], fj['F'], fc['F']):
                    v = '数据不足'
                elif fj['F'] >= ff['F'] - .02:
                    v = 'joint 的 F 不低于 feature-only（本次数据中没有需要解释的差距）'
                else:
                    rec_share = (fc['F'] - fj['F']) / (ff['F'] - fj['F'])
                    v = (f'保留特征失去上游输入（闭包后恢复 {100 * rec_share:.0f}% 的差距；>100% 表示闭包后超过 feature-only）' if rec_share >= .5 else
                         f'其他（闭包只恢复 {100 * rec_share:.0f}% 的差距；看 D2 漂移与 D3 交互项）')
                up = {m_: get(n, span, f'upper_{m_}|default', 'concept')['F'] for m_ in ('features', 'modules', 'joint')}
                verdicts.append(f"- {n} {span}: {v}；上限 F（全部激活节点，default）features {fmt(up['features'])} / modules "
                                f"{fmt(up['modules'])} / joint {fmt(up['joint'])}；m(∅) features / joint 差 {gap_e:.1e}；"
                                f"保留特征漂移开始超过 feature-only 0.05 的层：{'无' if onset is None else f'L{onset}'}")
            out.append('')
        out += ['### Kept-node drift (D2): mean relative L2 change vs clean, per layer — joint_drift.csv, joint_drift.png', '',
                '### Automatic verdict (rule-based reading of the numbers above; confirm before writing it up)', '',
                'Rules: m(∅) differs between features and joint -> 分母不可比; else joint F lower and the closure recovers >= 50% of the',
                'gap -> 保留特征失去上游输入; else 其他.  实现 bug is excluded only if the unit tests pass.  modules|default has its own',
                'm(∅) (SAE untouched), so its F has a different denominator by construction.', ''] + verdicts + ['']
        self.joint_figure(rep, drows, end)
        return out

    def joint_figure(self, rep, drows, end):
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
        except Exception as exc:
            say(f'figure skipped: {exc}'); return
        if not drows:
            return
        main = drows[0]['config']
        spans = sorted({d['span'] for d in drows if d['config'] == main}, key=lambda x: -int(x[1:].split('-')[0]))
        fig, axes = plt.subplots(1, len(spans), figsize=(4.5 * len(spans), 3.4), squeeze=False)
        for ax, span in zip(axes[0], spans):
            for cond, st in (('features', 'o-'), ('joint', 's-'), ('joint_closure', '^--')):
                pts = sorted((d['layer'], d['mean_rel_l2']) for d in drows if d['config'] == main and d['span'] == span
                             and d['condition'] == cond and d['kind'] == 'feature')
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], st, label=cond)
            ax.set_title(f'{main} {span}: kept features'); ax.set_xlabel('layer'); ax.set_ylabel('rel. L2 change vs clean')
        axes[0][-1].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(rep / 'joint_drift.png', dpi=150); plt.close(fig)

    # ------------------------------------------------------------------ v1_diag2 report
    SELECT_ORDER = ['A', 'B', 'C@KA', 'D@KA', 'E@KA', 'F@KA', 'C@KB', 'D@KB', 'E@KB', 'F@KB']
    SELECT_LABEL = {'A': 'root flow (current)', 'B': 'closure', 'C': 'mean-reference (a-ref)·G', 'D': 'supply to kept features',
                    'E': 'output norm', 'F': 'random'}
    GRAPH_ORDER = ['graph_linear', 'graph_linear_ln_first_order', 'graph_linear_live_ln', 'spliced', 'spliced_ln_first_order',
                   'spliced_live_ln', 'frozen', 'ln_first_order', 'real_spliced', 'spliced_live_all']

    @staticmethod
    def f_diff_ci(r1, r2, key, rng, reps=1000):
        """Paired bootstrap of F(r1) - F(r2) (Figure-3 F on sample means, same resamples)."""
        arr = lambda rr: {k: np.array([r[k][key] for r in rr]) for k in ('full', 'empty', 'circuit')}
        d1, d2 = arr(r1), arr(r2)
        F = lambda d, ix: (d['circuit'][ix].mean() - d['empty'][ix].mean()) / (d['full'][ix].mean() - d['empty'][ix].mean())
        n = len(r1)
        val = lambda ix: F(d1, ix) - F(d2, ix)
        bs = [val(rng.integers(0, n, n)) for _ in range(reps)] if n > 1 else [np.nan]
        lo, hi = np.nanquantile(bs, [.025, .975])
        return float(val(np.arange(n))), float(lo), float(hi)

    def stage_diag2_report(self):
        a = self.args
        rep = self.out / f'report_{a.sample_offset}_{a.samples}'
        rep.mkdir(exist_ok=True)
        lines = [f'# Challenge 1 diagnostics 2: module-selection rules and LN-corrected graph predictors ({a.sae_set}, {a.source_run} -> {a.run_id})', '',
                 f'Development rows {a.sample_offset}..{a.sample_offset + a.samples - 1} only (held-out rows untouched).  Feature circuits: the saved',
                 f'{a.source_run} main circuit (not rebuilt).', '']
        lines += self.select_report(rep)
        lines += self.graph_report(rep)
        (rep / 'summary.md').write_text('\n'.join(lines), encoding='utf-8')
        say(f'REPORT {rep / "summary.md"}')
        print('\n'.join(lines))

    def select_report(self, rep):
        recs = self.diag_load('select_diag')
        if not recs:
            return ['## 1. Module-selection rules', 'select_diag not run yet.', '']
        fmt = lambda v: '—' if v is None else f'{v:.3f}'
        mean = lambda xs: float(np.mean(xs)) if len(xs) else None
        end = self.model.config.num_hidden_layers - 2
        rng = np.random.default_rng(42)
        rows = []
        for s in recs[0]['spans']:
            span = f'L{s}-{end}'
            for name in self.SELECT_ORDER:
                per = [r['spans'][s][name] for r in recs]
                for mode in ('joint', 'modules'):
                    rr = [x['conditions'][mode] for x in per]
                    rb = [r['spans'][s]['B']['conditions'][mode] for r in recs]
                    for key in ('concept', 'margin'):
                        sc = A.sfc_scores(rr, key)
                        ci = self.ratio_ci(rr, key, rng)
                        dB = self.f_diff_ci(rr, rb, key, rng)
                        rows.append(dict(span=span, rule=name, rule_desc=self.SELECT_LABEL[name[0]] + ('' if '@' not in name else f" @ {name.split('@')[1]}"),
                                         mode=mode, metric=key, n=sc['n'], heads=mean([x['heads'] for x in per]), mlps=mean([x['mlps'] for x in per]),
                                         F=sc['faithfulness'], f_ci_low=ci[0], f_ci_high=ci[1], C=sc['completeness'], c_ci_low=ci[2],
                                         c_ci_high=ci[3], retention=self.retention(rr, key), r_ci_low=ci[4], r_ci_high=ci[5],
                                         F_minus_B=dB[0], dB_ci_low=dB[1], dB_ci_high=dB[2]))
        wf.csv_write(rep / 'select_rules.csv', rows)
        get = lambda span, name, mode, key: next(x for x in rows if x['span'] == span and x['rule'] == name and x['mode'] == mode and x['metric'] == key)
        out = ['## 1. Module-selection rules (features fixed to the saved τ=0.8 circuit; default error mode)', '',
               f"{len(recs)} rows; re-trace node-id Jaccard (source of A's gradient G) mean {np.mean([r['retrace_id_jaccard'] for r in recs]):.4f}.",
               'A = root flow <G, a> (current, clean-activation baseline); B = closure (v1_diag D4); C = <G, a - ref> (mean reference);',
               'D = sum of |local edge| to the kept features; E = output norm; F = random.  C-F at the per-layer module counts of A (K_A)',
               'and of B (K_B).  Only the selection score changes; the graph and edges keep the clean baseline.  F - B: paired bootstrap.', '']
        for key in ('concept', 'margin'):
            for s in recs[0]['spans']:
                span = f'L{s}-{end}'
                out += [f'### {span}, metric {key}', '',
                        '| rule | heads | MLPs | joint F [95% CI] | joint C | joint retention | joint F − B [95% CI] | modules F [95% CI] | modules C |',
                        '|---|---:|---:|---|---:|---:|---|---|---:|']
                for name in self.SELECT_ORDER:
                    j, m = get(span, name, 'joint', key), get(span, name, 'modules', key)
                    dB = '' if name == 'B' else f"{fmt(j['F_minus_B'])} [{fmt(j['dB_ci_low'])}, {fmt(j['dB_ci_high'])}]"
                    out.append(f"| {name} {j['rule_desc']} | {j['heads']:.1f} | {j['mlps']:.1f} | {fmt(j['F'])} [{fmt(j['f_ci_low'])}, {fmt(j['f_ci_high'])}] | "
                               f"{fmt(j['C'])} | {fmt(j['retention'])} | {dB} | {fmt(m['F'])} [{fmt(m['f_ci_low'])}, {fmt(m['f_ci_high'])}] | {fmt(m['C'])} |")
                out.append('')
        out += ['Automatic reading (joint F, concept metric; K_A budget vs closure B):']
        for s in recs[0]['spans']:
            span = f'L{s}-{end}'
            b = get(span, 'B', 'joint', 'concept')
            best = max(('C@KA', 'D@KA'), key=lambda nm: get(span, nm, 'joint', 'concept')['F'] or -9)
            x = get(span, best, 'joint', 'concept')
            reach = x['dB_ci_high'] is not None and x['dB_ci_high'] >= 0
            out.append(f"- {span}: best of C/D at K_A is {best} with F {fmt(x['F'])} ({x['heads']:.0f} heads / {x['mlps']:.0f} MLPs) vs closure B "
                       f"{fmt(b['F'])} ({b['heads']:.0f} / {b['mlps']:.0f}); F − B {fmt(x['F_minus_B'])} [{fmt(x['dB_ci_low'])}, {fmt(x['dB_ci_high'])}] -> "
                       + ('reaches the closure level (CI includes 0 or above)' if reach else 'does not reach the closure level'))
        out.append('')
        return out

    def graph_report(self, rep):
        from sfc_alti.adaptive_circuit import spearman
        recs = self.diag_load('graph_diag')
        if not recs:
            return ['## 2. Graph-level predictors with LN corrections', 'graph_diag not run yet.', '']
        fmt = lambda v: '—' if v is None else f'{v:.3f}'
        nodes = [n for r in recs for n in r['nodes']]
        groups = [g for r in recs for g in r['groups']]
        units = {'single': nodes, 'single_feature': [n for n in nodes if n['kind'] == 'feature'],
                 'single_head': [n for n in nodes if n['kind'] == 'head'], 'single_mlp': [n for n in nodes if n['kind'] == 'mlp'],
                 'head_groups': [g for g in groups if g['kind'] == 'head'], 'mlp_groups': [g for g in groups if g['kind'] == 'mlp']}
        rows, table = [], {}
        for unit, items in units.items():
            if not items:
                continue
            for key in ('concept', 'margin'):
                real = np.array([x['real'][key] for x in items])
                for p in self.GRAPH_ORDER:
                    pr = np.array([x[p][key] for x in items])
                    err = np.abs(pr - real)
                    row = dict(unit=unit, read_out=key, predictor=p, n=len(items), mae=float(err.mean()), median_ae=float(np.median(err)),
                               spearman=spearman(pr.tolist(), real.tolist()))
                    rows.append(row); table[(unit, key, p)] = row
        wf.csv_write(rep / 'graph_predictors.csv', rows)
        n_exact = sum(1 for r in recs if r['replay_exact'])
        out = ['## 2. Graph-level predictors with LN corrections (same interventions as the v1 gap stage)', '',
               f'{len(recs)} rows, {len(nodes)} single nodes, {len(units["head_groups"])} head groups, {len(units["mlp_groups"])} MLP groups; '
               f'v1 random nodes / groups replayed exactly in {n_exact}/{len(recs)} rows'
               + ('' if n_exact == len(recs) else ' (**随机组与 v1 不同** in the others)') + '.',
               f"Checks: graph_linear (frozen LN) vs -gold score, max {max(r['graph_linear_vs_linear_gold'] for r in recs):.1e}; "
               f"spliced + live LN / attention / gates vs the spliced model under real computation, max {max(r['spliced_live_all_vs_real_spliced'] for r in recs):.1e}.",
               '',
               'graph_linear = graph-linear model of the attribution graph (active features linear in their pre-activation, errors fixed);',
               'spliced = SAE re-encoding (TopK) with errors fixed; frozen = residual chain without SAE; *_ln_first_order = clean-point full LN',
               'Jacobian on the increment; *_live_ln = LN recomputed; real_spliced = spliced model under real computation (predictor of the real',
               'change: the SAE-level gap).', '']
        names = {'graph_linear': '图线性', 'graph_linear_ln_first_order': '图线性 + LN 一阶', 'graph_linear_live_ln': '图线性 + 解冻 LN',
                 'spliced': '拼接', 'spliced_ln_first_order': '拼接 + LN 一阶', 'spliced_live_ln': '拼接 + 解冻 LN', 'frozen': '冻结链',
                 'ln_first_order': '冻结链 + LN 一阶', 'real_spliced': '拼接模型真实计算', 'spliced_live_all': '拼接 + 全解冻（核对）'}
        for key in ('concept', 'margin'):
            out += [f'### read-out: {key} (MAE / median AE / Spearman vs the real change)', '',
                    '| predictor | single MAE | med | ρ | head groups MAE | med | ρ | MLP groups MAE | med | ρ |',
                    '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            for p in self.GRAPH_ORDER:
                cells = []
                for unit in ('single', 'head_groups', 'mlp_groups'):
                    r = table.get((unit, key, p))
                    cells += [fmt(r['mae']), fmt(r['median_ae']), fmt(r['spearman'])] if r else ['—'] * 3
                out.append(f'| {names[p]} ({p}) | ' + ' | '.join(cells) + ' |')
            out.append('')
        m = {p: table[('single', 'concept', p)]['mae'] for p in self.GRAPH_ORDER}
        out += ['Automatic reading (concept, single nodes): graph-linear MAE '
                f"{m['graph_linear']:.3f} -> with first-order LN {m['graph_linear_ln_first_order']:.3f} (frozen chain with first-order LN "
                f"{m['ln_first_order']:.3f}); spliced model under real computation {m['real_spliced']:.3f} -> "
                + ('the graph predictor stays far off after the LN correction while the residual chain does not: the remaining gap is at the SAE level'
                   if m['graph_linear_ln_first_order'] > 2 * m['ln_first_order'] else
                   'the LN correction closes most of the graph predictor gap'), '']
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--sae-set', default='topk_k64_x16')
    p.add_argument('--pipeline-run', default='v1')
    p.add_argument('--run-id', default='v1')
    p.add_argument('--stage', choices=STAGES + DIAG_STAGES + DIAG2_STAGES + ['all'], default='build')
    p.add_argument('--select-spans', type=int, nargs='+', default=[9, 7], help='select_diag span starts')
    p.add_argument('--source-run', default='v1', help='diagnostic stages: run whose saved circuits are read (read only)')
    p.add_argument('--diag-configs', nargs='+', default=['tau0.8', 'prefix0.8'], help='diagnostic circuits (main tau / prefixT)')
    p.add_argument('--diag-spans', type=int, nargs='+', default=[9, 7, 0], help='joint_diag span starts')
    p.add_argument('--ln-layers', type=int, nargs='+', default=[7, 8, 9, 10, 11], help='gap_diag: layers with a single-layer live-LN run')
    p.add_argument('--closure-tau', type=float, default=.9, help='joint_diag D4: cumulative local-edge share of the added modules')
    p.add_argument('--dev-limit', type=int, default=32, help='diagnostics never read rows beyond this (held-out set)')
    p.add_argument('--samples', type=int, default=32)
    p.add_argument('--sample-offset', type=int, default=0)
    p.add_argument('--taus', type=float, nargs='+', default=[.5, .7, .8, .9, .95])
    p.add_argument('--main-tau', type=float, default=.8)
    p.add_argument('--budgets', type=int, nargs='+', default=[32, 64, 128], help='per-layer feature budgets (modules: --main-tau)')
    p.add_argument('--prefix-from', type=float, default=.95)
    p.add_argument('--span-starts', type=int, nargs='+', default=[0, 7, 9])
    p.add_argument('--gap-features', type=int, default=10)
    p.add_argument('--gap-modules', type=int, default=10)
    p.add_argument('--gap-random', type=int, default=10)
    p.add_argument('--gap-group-layers', type=int, nargs='+', default=[7, 8, 9, 10, 11])
    p.add_argument('--scaling-lengths', type=int, nargs='+', default=[16, 32, 64, 96, 128])
    p.add_argument('--scaling-per-length', type=int, default=4)
    p.add_argument('--coverage-k', type=int, default=5)
    p.add_argument('--export-edges', type=int, default=3000)
    p.add_argument('--batch', type=int, default=256, help='v0 VJP batch')
    p.add_argument('--edge-batch', type=int, default=64, help='targets per batch in circuit_edges')
    p.add_argument('--exactness-tolerance', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='auto')
    args = p.parse_args()
    runner = Runner(args)
    if args.stage not in ('report', 'diag_report', 'diag2_report'):
        import fcntl
        lock = open(runner.out / '.writer.lock', 'a+')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit(f'another process is already writing {runner.out}; wait for it or stop it first')
    status_path = runner.out / 'status.json'
    status = read_json(status_path) if status_path.exists() else {}
    for stage in (STAGES if args.stage == 'all' else [args.stage]):
        began = time.time()
        status[stage] = {'state': 'running', 'started_unix': began, 'rows': [args.sample_offset, args.samples],
                         'code_sha256': {c: wf.file_hash(ROOT / c) for c in CODE}}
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
