#!/usr/bin/env python3
"""QK diagnostic (Notebook 27): why does the gradient-based QK contribution distort token attribution, what produces
the large IFP completeness gaps, and does routing SAE reconstruction-error gradients separately for OV and QK paths
help?  GLUE SST-2 VALIDATION development rows only (token_sources/<dev-source-rows>/rows.json); no test row, no IMDB.
New run; nothing existing is modified (existing results are read only).

Code: sfc_alti/gate_restoration.py (restorable gates, Real-OV / Real-OV+QK, finite perturbations, agreement metrics),
      sfc_alti/path_error_routing.py (E: local edge-level routing, G: global path-class routing).

Stages (resumable; per-row caches; each stage requires the gate file of the previous one)
  audit        no GPU.  Identity of qk_path_v1, dev-row provenance (validation split, no GLUE-test overlap), mechanism-row
               identity, Idea-4 dev completeness tables (if saved), the historical test-1000 IFP completeness distribution
               (READ ONLY, from the saved per-row scores.json; never recomputed) -> audit/audit.json
  sanity       first --sanity-rows (10) dev rows: forward identities, restore-all = real gradient at every point,
               reductions to M5 / M6 / M6+QK / IFP, token_sources cross-check, routing reductions, splice conservation,
               float64 finite differences on the smooth surrogate, small-alpha convergence (float64), mechanism-row
               consistency, evaluator smoke test, timing -> sanity/passed.json.  STOP and review.
  diagnostics  first --rows (128) dev rows: Experiment 1 (IFP completeness) and Experiment 2 (QK distortion), official
               Comp / Suff of their methods, summary; fixes the 'primary' restore factor for Experiment 3 by the rule in
               PRIMARY_RULE -> diagnostics/complete.json
  path_error   same rows: Experiment 3 (E and G routing, plus the exploratory block with the primary factor), official
               Comp / Suff -> path_error/complete.json
  report       report/qk_diagnostic_report.md + report.json + figures

Outputs: results/bert_topk/bert_sst2/<sae-set>/token_sources/<run-id>/   (default qk_diag_v1)
"""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import run_qk_path as QP                      # noqa: E402  (runner wiring, bootstrap, Holm: reused unchanged)
import run_token_test1000 as T                # noqa: E402
import sfc_concept_ig_workflow as wf          # noqa: E402  (official evaluator adapter, unchanged)
import numpy as np                            # noqa: E402
import torch                                  # noqa: E402
from sfc_alti.io_utils import read_json, write_json, canonical_hash                  # noqa: E402
from sfc_alti.model_loader import load_model, encode                                 # noqa: E402
from sfc_alti.topk_sae import load_any_sae, sae_set_root, completion_path            # noqa: E402
from sfc_alti import attribution_graph as A                                          # noqa: E402
from sfc_alti import integrated_feature_path as IFP                                  # noqa: E402
from sfc_alti import qk_path_attribution as Q                                        # noqa: E402
from sfc_alti import token_sources as TS                                             # noqa: E402
from sfc_alti import gate_restoration as GR                                          # noqa: E402
from sfc_alti import path_error_routing as PR                                        # noqa: E402

STAGES = ['audit', 'sanity', 'diagnostics', 'path_error', 'report']
CODE = ['scripts/run_qk_diagnostic.py', 'sfc_alti/gate_restoration.py', 'sfc_alti/path_error_routing.py',
        'sfc_alti/qk_path_attribution.py', 'sfc_alti/integrated_feature_path.py', 'sfc_alti/attribution_graph.py',
        'sfc_alti/token_sources.py', 'scripts/run_qk_path.py', 'scripts/sfc_concept_ig_workflow.py', 'scripts/official_comp_suff.py']
ROOTS = ('concept', 'margin')
SEED = 20261128
ALPHAS = [1e-3, 1e-2, .1, .25, .5, 1.]          # finite-perturbation grid (float32), row-only x_i + alpha (b_i - x_i), b = 0
ALPHAS_F64 = [1e-4, 1e-3, 1e-2, .1]             # small-alpha convergence (float64 copy)
M_INT, RULE = 16, 'midpoint'                    # Experiment 1 main integration (= IFP-16 of Idea 4)
QUAD_REAL = [16, 32, 64, 128, 256]              # Real IG / Restore-All quadrature (midpoint and Gauss-Legendre)
QUAD_FROZEN = [16, 32, 64]                      # IFull / IFP / IFP+QK (midpoint)
BASELINES = ('zero', 'mask', 'pad')
TOL = dict(value=1e-3, forward_exact=0., pointwise_grad=1e-4, reproduce=1e-5, ts_cross=1e-4, routing=1e-6,
           conservation=1e-4, fd=1e-4, small_alpha=5e-2, mechanism=1e-4)
NOISE = 1e-6                                    # float32 noise floor per content token, relative to max(1, |R(x)|)
MIN_DEN = .02                                   # gap-closed ratios: minimum |metric(Real) - metric(base)|

# ---- Experiment 1: integrated methods (zero / [MASK] / [PAD] baselines, m = 16 midpoint) ----
EXP1 = {'RealIG': GR.real_spec(), 'IFull': GR.chain_spec(1.), 'IFull_QK': GR.chain_spec(1., ('qk',)),
        'IFull_LN': GR.chain_spec(1., ('ln',)), 'IFull_GELU': GR.chain_spec(1., ('gelu',)), 'RestoreAll': GR.chain_spec(1., GR.FACTORS),
        'IFP': GR.chain_spec(0.), 'IFP_QK': GR.chain_spec(0., ('qk',)), 'IFP_LN': GR.chain_spec(0., ('ln',)),
        'IFP_GELU': GR.chain_spec(0., ('gelu',)), 'IFP_All': GR.chain_spec(0., GR.FACTORS)}
EXP1_DESC = {'RealIG': 'real model IG (no SAE, every nonlinearity live)', 'IFull': 'frozen gates, error paths kept (gamma 1)',
             'IFull_QK': 'IFull + softmax gradient', 'IFull_LN': 'IFull + LayerNorm gradient', 'IFull_GELU': 'IFull + GELU gradient',
             'RestoreAll': 'gamma 1, every gate restored (must equal Real IG pointwise)', 'IFP': 'frozen gates, feature paths (gamma 0)',
             'IFP_QK': 'IFP + softmax gradient', 'IFP_LN': 'IFP + LayerNorm gradient', 'IFP_GELU': 'IFP + GELU gradient',
             'IFP_All': 'feature paths, every gate restored (isolates the error exclusion)'}
# ---- Experiment 2: single-point methods (gradient x (x0 - 0)) ----
TAGS = {'': (), '_LN': ('ln',), '_GELU': ('gelu',), '_LN_GELU': ('ln', 'gelu'), '_LN_GELU_TANH': ('ln', 'gelu', 'tanh')}
EXP2 = {'RealOV': GR.real_spec(True), 'RealOVQK': GR.real_spec(False)}
for _b, _g in (('M5', 1.), ('M6', 0.)):
    for _t, _rs in TAGS.items():
        EXP2[f'{_b}{_t}'] = GR.chain_spec(_g, _rs)
        EXP2[f'{_b}_QK{_t}'] = GR.chain_spec(_g, _rs + ('qk',))
QK_PARTS = {'RealQK': ('RealOVQK', 'RealOV')}
QK_PARTS.update({f'QKonly_{b}{t}': (f'{b}_QK{t}', f'{b}{t}') for b in ('M5', 'M6') for t in TAGS})
OV_PRED = ['RealOV'] + [f'{b}{t}' for b in ('M5', 'M6') for t in TAGS]
TOTAL_PRED = ['RealOVQK'] + [f'{b}_QK{t}' for b in ('M5', 'M6') for t in TAGS]
EVAL2 = ['RealOV', 'RealOVQK', 'RealQK', 'M5', 'M5_QK', 'QKonly_M5', 'M6', 'M6_QK', 'QKonly_M6'] + \
        [f'{b}_QK{t}' for b in ('M5', 'M6') for t in ('_LN', '_GELU', '_LN_GELU', '_LN_GELU_TANH')]
# ---- Experiment 3 ----
EXP3_E = {'E00': (0., 0.), 'E10': (1., 0.), 'E01': (0., 1.), 'E11': (1., 1.)}
EXP3_QK = {'QKonly_E00': ('E00', 'M6'), 'QKonly_E10': ('E10', 'M5'), 'QKonly_E01': ('E01', 'M6'), 'QKonly_E11': ('E11', 'M5'),
           'QKonly_G10': ('G10', 'M5'), 'QKonly_G01': ('G01', 'M6')}
EVAL3_BASE = ['M6', 'M6_QK', 'M5', 'M5_QK', 'RealOV', 'RealOVQK']
PRIMARY_RULE = ('Primary restore factor for the exploratory block of Experiment 3, fixed before Experiment 3 runs: among '
                "{_LN, _GELU, _LN_GELU} on base M6, the one with the largest gap-closed share of the per-row Spearman between "
                'the predicted QK term and the pinned real QK effect at alpha = 1 (mean of the concept and margin values), '
                'provided the bootstrap 95% CI of that share excludes 0 for both roots; otherwise none.')


def say(x):
    print(time.strftime('%H:%M:%S ') + str(x), flush=True)


def rid(row):
    return row['sample_id'].replace(':', '_')


def tolist(d):
    """JSON-ready tensors, preserving both token vectors and alpha-by-token matrices."""
    return {k: v.tolist() for k, v in d.items()}


def pct(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if not len(v):
        return None
    q = np.percentile(v, [50, 75, 90, 95, 99])
    return dict(n=len(v), mean=float(v.mean()), median=float(q[0]), p75=float(q[1]), p90=float(q[2]), p95=float(q[3]),
                p99=float(q[4]), max=float(v.max()))


def boot(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return QP.boot(x) if len(x) >= 2 else None


def fmt(v, n=3):
    return '—' if v is None or (isinstance(v, float) and not np.isfinite(v)) else f'{v:.{n}f}'


def sci(v):
    return '—' if v is None else f'{v:.2e}'


def ci(b, n=3):
    return '—' if b is None else f"{b['mean']:+.{n}f} [{b['lo']:+.{n}f}, {b['hi']:+.{n}f}]"


class Runner(QP.Runner):
    """Model / SAE / weight wiring of run_qk_path.Runner (dev_rows(), graphs() reused); own identity and outputs."""

    def __init__(self, args, load=True):
        self.args = args
        manifest = read_json(T.BASE / 'manifest.json')
        cfg = dict(manifest['config'])
        cfg['activation_floor'] = float(cfg['activation_floor'])
        cfg['revision'] = manifest['model']['resolved_revision']
        cfg['device'] = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
        self.cfg = cfg
        self.set_dir = sae_set_root(T.BASE, args.sae_set)
        self.pipe = self.set_dir / 'concept_pipeline' / args.pipeline_run
        self.stage_a = self.set_dir / 'circuit_graphs' / args.stage_a_run
        self.out = self.set_dir / 'token_sources' / args.run_id
        self.qk_run = self.set_dir / 'token_sources' / args.qk_run
        self.out.mkdir(parents=True, exist_ok=True)
        self.engine, self._f64 = None, None
        if not load:
            return
        self.model, self.tokenizer, self.metadata = load_model(cfg)
        if self.metadata['model_fingerprint'] != manifest['model']['model_fingerprint']:
            raise ValueError('frozen classifier differs from the manifest')
        self.completions = {l: read_json(completion_path(T.BASE, cfg, l, args.sae_set)) for l in range(12)}
        self.saes = {l: load_any_sae(c, self.metadata, cfg['device']) for l, c in self.completions.items()}
        self.weights = read_json(self.pipe / 'concept_ig' / 'frozen_causal_weights.json')
        sel = read_json(self.pipe / 'layers' / 'layer_11' / 'causal_selection.json')['feature_sets']
        self.selected, self.matched = [int(f) for f in sel['selected']['11']], [int(f) for f in sel['activation_matched']['11']]
        if [int(f) for f in self.weights['feature_ids']] != self.selected:
            raise ValueError('frozen weights and Layer-11 selection disagree')
        spec = lambda d: {k: {kk: vv for kk, vv in v.items() if kk != 'fn'} for k, v in d.items()}
        identity = dict(kind='qk_diagnostic', stage_a_run=args.stage_a_run, pipeline_run=args.pipeline_run, qk_run=args.qk_run,
                        dev_source_rows=args.dev_source_rows, rows=args.rows, sanity_rows=args.sanity_rows, f64_rows=args.f64_rows,
                        model=self.metadata['model_fingerprint'], sae_hashes={str(l): c['checkpoint_sha256'] for l, c in self.completions.items()},
                        weights_sha256=wf.file_hash(self.pipe / 'concept_ig' / 'frozen_causal_weights.json'),
                        exp1=spec(EXP1), exp2=spec(EXP2), exp3=EXP3_E, alphas=ALPHAS, alphas_f64=ALPHAS_F64, m=M_INT, rule=RULE,
                        quad_real=QUAD_REAL, quad_frozen=QUAD_FROZEN, baselines=BASELINES, tolerances=TOL, noise=NOISE,
                        min_den=MIN_DEN, primary_rule=PRIMARY_RULE, exactness_tolerance=args.exactness_tolerance)
        identity = json.loads(json.dumps(identity))
        path = self.out / 'identity.json'
        if path.exists() and read_json(path) != identity:
            raise SystemExit(f'{path} differs: use a new --run-id')
        write_json(path, identity)
        self.id_hash = canonical_hash(identity)

    # ------------------------------------------------------------------ helpers
    def rows(self, n):
        rows = self.dev_rows()
        if len(rows) < n:
            raise SystemExit(f'only {len(rows)} development rows (need {n})')
        return rows[:n]

    def f64(self):
        if self._f64 is None:
            self._f64 = (copy.deepcopy(self.model).to(torch.float64), {l: copy.deepcopy(s).to(torch.float64) for l, s in self.saes.items()})
        return self._f64

    def graphs64(self, row):
        model, saes = self.f64()
        batch = encode(self.tokenizer, row['text'], self.cfg, self.cfg['device'])
        with torch.no_grad():
            target = int(self.model(**batch).logits.argmax(-1))
        fb = A.FrozenBert(model, saes, batch, list(zip(self.selected, self.weights['coefficients'][str(target)])))
        return fb, A.FrozenBert(model, saes, batch, None)

    def require(self, stage):
        p = self.out / stage / ('passed.json' if stage == 'sanity' else 'complete.json')
        if not p.exists() or read_json(p).get('identity') != self.id_hash:
            raise SystemExit(f'run --stage {stage} first ({p} missing or from another identity)')
        return read_json(p)

    def floor(self, R):
        return NOISE * max(1., abs(R))

    # ------------------------------------------------------------------ one development row (Experiments 1 and 2)
    def diag_row(self, row, f64=False):
        fb, fb_m, batch = self.graphs(row)
        toks = self.tokenizer.convert_ids_to_tokens(batch['input_ids'][0].tolist())
        rec = dict(sample_id=row['sample_id'], identity=self.id_hash, T=fb.T, tokens=toks, target_class=fb.target,
                   active_concepts=len(fb.concepts), roots={}, seconds={})
        ch = self.args.alpha_chunk
        for root, f in (('concept', fb), ('margin', fb_m)):
            if root == 'concept' and not f.concepts:
                continue
            R = dict(exp1={}, quad={})
            # ---- Experiment 1
            t0 = time.time()
            for bname in BASELINES:
                b = IFP.baseline_x0(f, self.tokenizer, bname)
                zero = bname == 'zero'
                res = GR.path_scores(f, b, EXP1, M_INT, RULE, root, ch, self.args.exactness_tolerance, per_alpha=zero,
                                     sae_norms=('IFP', 'IFull') if zero else (), gate_stats=zero,
                                     grad_checks=(('RestoreAll', 'RealIG'), ('IFP_All', 'RealIG')))
                rv = GR.real_values(fb, torch.stack([f.x0, b]))[root]
                inf = res['info']
                R['exp1'][bname] = dict(scores=tolist(res['scores']), R_x=float(rv[0]), R_b=float(rv[1]), max_value_error=inf['max_value_error'],
                                        restore_all_vs_real=inf['grad_checks']['RestoreAll|RealIG'],
                                        ifp_all_vs_real_max=inf['grad_checks']['IFP_All|RealIG']['max'],
                                        alphas=inf['alphas'], integrand=inf['integrand'], grad_norm=inf['grad_norm'],
                                        sae_norms=inf['sae_norms'], gates=inf['gates'])
            b = IFP.baseline_x0(f, self.tokenizer, 'zero')
            for rule in ('midpoint', 'gauss_legendre'):
                for m in QUAD_REAL:
                    sc = GR.path_scores(f, b, {'RealIG': EXP1['RealIG'], 'RestoreAll': EXP1['RestoreAll']}, m, rule, root, ch)['scores']
                    for k, v in sc.items():
                        R['quad'][f'{k}|{rule}|{m}'] = float(v.sum())
            for m in QUAD_FROZEN:
                sc = GR.path_scores(f, b, {k: EXP1[k] for k in ('IFull', 'IFP', 'IFP_QK', 'IFull_QK')}, m, 'midpoint', root, ch)['scores']
                for k, v in sc.items():
                    R['quad'][f'{k}|midpoint|{m}'] = float(v.sum())
            rec['seconds'][f'exp1_{root}'] = time.time() - t0
            # ---- Experiment 2 (clean point)
            t0 = time.time()
            res = GR.path_scores(f, torch.zeros_like(f.x0), EXP2, 1, 'midpoint', root, ch, self.args.exactness_tolerance,
                                 grad_checks=(('M5_QK_LN_GELU_TANH', 'RealOVQK'), ('M5_LN_GELU_TANH', 'RealOV')))
            R['exp2'] = dict(scores=tolist(res['scores']), max_value_error=res['info']['max_value_error'],
                             restore_all_vs_real=res['info']['grad_checks']['M5_QK_LN_GELU_TANH|RealOVQK']['max'],
                             restore_ov_vs_real_ov=res['info']['grad_checks']['M5_LN_GELU_TANH|RealOV']['max'])
            rec['seconds'][f'exp2_{root}'] = time.time() - t0
            rec['roots'][root] = R
        t0 = time.time()
        pe = GR.perturbation_effects(fb, ALPHAS, chunk=ch)
        rec['effects'] = {r: tolist(v) for r, v in pe['effects'].items()}
        rec['root_values'] = pe['root_values']
        rec['deletion'] = tolist(GR.deletion_effects(fb, chunk=ch))
        rec['seconds']['effects'] = time.time() - t0
        mech = self.qk_run / 'mechanism' / 'rows' / f'{rid(row)}.json'
        if mech.exists():                          # consistency with the qk_path_v1 mechanism stage (alpha = 1, zero row)
            old = read_json(mech)
            i = ALPHAS.index(1.)
            rec['mechanism_consistency'] = {r: max(float(np.abs(np.asarray(rec['effects'][r][k][i]) - np.asarray(old['roots'][r]['real'][ok])).max())
                                                   for k, ok in (('live', 'live'), ('pin', 'pinned')))
                                            for r in rec['effects'] if r in old['roots']}
        if f64:
            t0 = time.time()
            rec['f64'] = self.f64_block(row)
            rec['seconds']['f64'] = time.time() - t0
        return rec

    def f64_block(self, row):
        """Small-alpha convergence in float64: relative error of E / alpha vs the real-model scores."""
        fb, fb_m = self.graphs64(row)
        pe = GR.perturbation_effects(fb, ALPHAS_F64, chunk=self.args.alpha_chunk)['effects']
        out = {}
        for root, f in (('concept', fb), ('margin', fb_m)):
            if root not in pe:
                continue
            sc = GR.path_scores(f, torch.zeros_like(f.x0), {'ov': GR.real_spec(True), 'tot': GR.real_spec()}, 1, 'midpoint', root)['scores']
            qk = sc['tot'] - sc['ov']
            E = pe[root]
            rel = lambda a, b: float((a[1:-1] - b[1:-1]).abs().sum() / b[1:-1].abs().sum().clamp_min(1e-300))
            out[root] = dict(alphas=ALPHAS_F64, **{k: [] for k in ('live', 'pin', 'qk_pin', 'qk_pat')})
            for i, a in enumerate(ALPHAS_F64):
                out[root]['live'].append(rel(E['live'][i] / a, sc['tot']))
                out[root]['pin'].append(rel(E['pin'][i] / a, sc['ov']))
                out[root]['qk_pin'].append(rel((E['live'][i] - E['pin'][i]) / a, qk))
                out[root]['qk_pat'].append(rel(E['pat'][i] / a, qk))
        return out

    def path_row(self, row, diag, primary):
        """Experiment 3 for one row: E configurations through the dual-copy chain; G from the Experiment-2 components."""
        fb, fb_m, _ = self.graphs(row)
        rec = dict(sample_id=row['sample_id'], identity=self.id_hash, roots={})
        for root, f in (('concept', fb), ('margin', fb_m)):
            if root not in diag['roots']:
                continue
            s2 = {k: torch.tensor(v, dtype=torch.float64) for k, v in diag['roots'][root]['exp2']['scores'].items()}
            blocks = {'': ()} if not primary else {'': (), 'X': TAGS[primary]}
            sc_all, chk = {}, {}
            for pre, rs in blocks.items():
                specs = {f'{pre}E{k[1:]}' if pre else k: PR.routed_spec(go, gq, ('qk',) + rs) for k, (go, gq) in EXP3_E.items()}
                specs.update({f'{pre}noQK{k[1:]}': PR.routed_spec(go, gq, rs) for k, (go, gq) in EXP3_E.items()})
                r = GR.path_scores(f, torch.zeros_like(f.x0), specs, 1, 'midpoint', root, self.args.alpha_chunk, self.args.exactness_tolerance)
                sc = r['scores']
                t = primary if pre else ''
                ov = {0.: s2[f'M6{t}'], 1.: s2[f'M5{t}']}
                tot = {0.: s2[f'M6_QK{t}'], 1.: s2[f'M5_QK{t}']}
                for k, (go, gq) in (('G10', (1., 0.)), ('G01', (0., 1.))):
                    sc[f'{pre}{k}'] = PR.global_scores(ov, tot, go, gq)[0]
                rel = lambda a, b: float((a - b).abs().max()) / max(1e-12, float(b.abs().max()))
                chk[pre or 'main'] = dict(E00_vs_M6QK=rel(sc[f'{pre}E00' if pre else 'E00'], tot[0.]), E11_vs_M5QK=rel(sc[f'{pre}E11' if pre else 'E11'], tot[1.]),
                                          noQK_vs_OV=max(rel(sc[f'{pre}noQK{k[1:]}'], ov[go]) for k, (go, gq) in EXP3_E.items()),
                                          max_value_error=r['info']['max_value_error'])
                sc_all.update({k: v for k, v in sc.items() if 'noQK' not in k})
            rec['roots'][root] = dict(scores=tolist(sc_all), checks=chk)
        return rec

    # ------------------------------------------------------------------ evaluation of one row
    def evaluate(self, set_name, row, methods):
        case = self.out / set_name / 'rows' / rid(row)
        mpath = case / 'official_metrics.json'
        if mpath.exists():
            return read_json(mpath)
        ctx = SimpleNamespace(cfg=self.cfg, model=self.model, tokenizer=self.tokenizer)
        t0 = time.time()
        ev = wf.official_evaluate(ctx, row, {k: {'scores': v} for k, v in methods.items()}, case / 'official')
        rec = dict(sample_id=row['sample_id'], evaluation=ev, checksum=canonical_hash(ev), evaluation_seconds=time.time() - t0,
                   methods=sorted(methods))
        write_json(mpath, rec)
        return rec

    @staticmethod
    def diag_methods(rec):
        out = {}
        for root, R in rec['roots'].items():
            s1, s2 = R['exp1']['zero']['scores'], R['exp2']['scores']
            for k in EXP1:
                out[f'{k}__{root}'] = s1[k]
            for k in EVAL2:
                if k == 'RealQK' or k.startswith('QKonly_'):
                    a, b = QK_PARTS[k]
                    out[f'{k}__{root}'] = [x - y for x, y in zip(s2[a], s2[b])]
                else:
                    out[f'{k}__{root}'] = s2[k]
        return out

    @staticmethod
    def path_methods(prec, diag):
        out = {}
        for root, R in prec['roots'].items():
            s2 = diag['roots'][root]['exp2']['scores']
            for k, v in R['scores'].items():
                out[f'{k}__{root}'] = v
            for k, (a, b) in EXP3_QK.items():
                base = s2[b]
                out[f'{k}__{root}'] = [x - y for x, y in zip(R['scores'][a], base)]
            for k in EVAL3_BASE:
                out[f'{k}__{root}'] = s2[k]
        return out

    def loop(self, set_name, rows, fn, evaluate_fn, tag):
        for n, row in enumerate(rows, 1):
            p = self.out / set_name / 'rows' / rid(row) / 'record.json'
            t0 = time.time()
            try:
                if p.exists():
                    rec = read_json(p)
                    if rec['identity'] != self.id_hash:
                        raise ValueError(f'cache from another identity: {p}')
                else:
                    rec = fn(row)
                    write_json(p, rec)
                evaluate_fn(row, rec)
            except Exception:
                write_json(self.out / 'logs' / f'failure_{set_name}_{rid(row)}.json', dict(sample_id=row['sample_id'], traceback=traceback.format_exc()))
                raise
            write_json(self.out / f'progress_{set_name}.json', dict(completed=n, expected=len(rows), last=row['sample_id']))
            say(f"{tag} {n}/{len(rows)} {row['sample_id']} {time.time() - t0:.1f}s")
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # ------------------------------------------------------------------ audit
    def stage_audit(self):
        a = self.args
        out = dict(written_unix=time.time(), facts=AUDIT_FACTS)
        qi = self.qk_run / 'identity.json'
        out['qk_path_identity'] = read_json(qi) if qi.exists() else None
        rows = read_json(self.set_dir / 'token_sources' / a.dev_source_rows / 'rows.json')['rows']
        out['dev_rows'] = dict(available=len(rows), used=a.rows, sanity=a.sanity_rows,
                               all_token_dev=all(r['sample_id'].startswith('sst2:token_dev:') for r in rows[:a.rows]),
                               tiers={str(t): sum(r.get('tier') == t for r in rows[:a.rows]) for t in (1, 2, 3)})
        try:
            from datasets import Dataset
            from sfc_alti.data_loader import text_hash
            test = Dataset.from_file(str(next((ROOT / 'cache' / 'datasets' / 'glue' / 'sst2').rglob('glue-test.arrow'))))
            th = {text_hash(s) for s in test['sentence']}
            out['dev_rows']['glue_test_overlap'] = sum(r['text_hash'] in th for r in rows[:a.rows])
        except Exception as exc:                                   # noqa: BLE001
            out['dev_rows']['glue_test_overlap'] = f'not checked: {type(exc).__name__}: {exc}'
        mech = sorted((self.qk_run / 'mechanism' / 'rows').glob('*.json'))
        ids = [read_json(p)['sample_id'] for p in mech]
        out['mechanism_rows'] = dict(n=len(mech), equal_to_dev_prefix=ids == [r['sample_id'] for r in rows[:len(ids)]] if ids else None,
                                     identity=read_json(mech[0])['identity'] if mech else None)
        idea4 = self.set_dir / 'token_sources' / 'idea4_ifp_v1' / 'report'
        out['idea4_completeness_tables'] = {p.name: p.read_text(encoding='utf-8') for p in sorted(idea4.glob('*completeness*.csv'))} if idea4.exists() else {}
        # historical test-1000 IFP completeness distribution: READ ONLY from the saved per-row scores.json (never recomputed)
        hist = {}
        tdir = self.qk_run / 'test' / 'rows'
        if tdir.exists():
            for root in ROOTS:
                g_ov, g_tot, dR, ex = [], [], [], []
                for p in sorted(tdir.glob('*/scores.json')):
                    e = read_json(p)['extra'].get(f'IFP__{root}', {})
                    if 'completeness_gap_ov' in e:
                        g_ov.append(abs(e['completeness_gap_ov'])); g_tot.append(abs(e['completeness_gap_total'])); dR.append(abs(e['real_delta']))
                        ex.append((abs(e['completeness_gap_ov']), p.parent.name))
                if g_ov:
                    md = float(np.median(dR))
                    keep = [i for i, d in enumerate(dR) if d >= .1 * md]
                    hist[root] = dict(rows=len(g_ov), abs_gap_ov=pct(g_ov), abs_gap_total=pct(g_tot), abs_real_delta=pct(dR),
                                      rel_gap_ov=pct([g_ov[i] / dR[i] for i in keep]), rel_gap_total=pct([g_tot[i] / dR[i] for i in keep]),
                                      rel_rows_excluded=len(g_ov) - len(keep), worst_ov=sorted(ex, reverse=True)[:5])
        out['historical_test1000_ifp_gap'] = dict(note='read-only description of saved per-row values (qk_path_v1/test); no recomputation, '
                                                       'no method selection', roots=hist)
        d = self.out / 'audit'
        write_json(d / 'audit.json', out)
        md = audit_markdown(out)
        (d / 'audit.md').write_text(md, encoding='utf-8')
        print(md)
        write_json(d / 'complete.json', dict(identity=getattr(self, 'id_hash', None), written_unix=time.time()))

    # ------------------------------------------------------------------ sanity
    def stage_sanity(self):
        a = self.args
        rows = self.rows(a.sanity_rows)
        d = self.out / 'sanity'
        res = dict(rows=[r['sample_id'] for r in rows], checks={}, cases={})
        recs = []

        def ev(row, rec):
            self.evaluate('sanity', row, self.diag_methods(rec))
        self.loop('sanity', rows, lambda r: self.diag_row(r, f64=True), ev, 'SANITY')
        for row in rows:
            recs.append(read_json(d / 'rows' / rid(row) / 'record.json'))
        C = res['cases']
        # ---- checks computed from the records
        C['value_error'] = max(R[k]['max_value_error'] if k == 'exp2' else max(R['exp1'][b]['max_value_error'] for b in BASELINES)
                               for x in recs for R in x['roots'].values() for k in ('exp1', 'exp2'))
        C['restore_all_pointwise'] = max(R['exp1'][b]['restore_all_vs_real']['max'] for x in recs for R in x['roots'].values() for b in BASELINES)
        C['restore_all_clean_point'] = max(R['exp2']['restore_all_vs_real'] for x in recs for R in x['roots'].values())
        C['restore_ov_clean_point'] = max(R['exp2']['restore_ov_vs_real_ov'] for x in recs for R in x['roots'].values())
        C['f64'] = [dict(sample_id=x['sample_id'], root=r, **v) for x in recs if 'f64' in x for r, v in x['f64'].items()]
        C['mechanism_consistency'] = [v for x in recs for v in x.get('mechanism_consistency', {}).values()]
        C['finite'] = all(np.isfinite(np.asarray(v)).all() for x in recs for R in x['roots'].values()
                          for blk in [R['exp2']['scores']] + [R['exp1'][b]['scores'] for b in BASELINES] for v in blk.values())
        # ---- checks that need the model (first rows)
        C['reproduce'], C['ts_cross'], C['routing'], C['conservation'], C['forward_exact'], C['fd'] = [], [], [], [], [], []
        C['routing_float32'] = []
        for i, row in enumerate(rows[:a.deep_rows]):
            # Preserve earlier float32 checks; recompute the independent identity in float64.
            cp = d / 'checks' / f'{rid(row)}.routing64.json'
            if not cp.exists():
                write_json(cp, self.deep_checks(row, fd=i < a.fd_rows))
            c = read_json(cp)
            for k in ('reproduce', 'ts_cross', 'routing', 'routing_float32', 'conservation', 'forward_exact', 'fd'):
                C[k] += c[k]
        rel_max = lambda k: max((c['value'] for c in C[k]), default=None)
        P = dict(value=C['value_error'] <= TOL['value'],
                 restore_all_pointwise=C['restore_all_pointwise'] <= TOL['pointwise_grad'] and C['restore_all_clean_point'] <= TOL['pointwise_grad']
                 and C['restore_ov_clean_point'] <= TOL['pointwise_grad'],
                 reproduce=bool(C['reproduce']) and rel_max('reproduce') <= TOL['reproduce'],
                 ts_cross=bool(C['ts_cross']) and rel_max('ts_cross') <= TOL['ts_cross'],
                 routing=bool(C['routing']) and rel_max('routing') <= TOL['routing'],
                 conservation=bool(C['conservation']) and rel_max('conservation') <= TOL['conservation'],
                 forward_exact=bool(C['forward_exact']) and rel_max('forward_exact') <= TOL['forward_exact'],
                 fd=bool(C['fd']) and rel_max('fd') <= TOL['fd'],
                 # ALPHAS_F64 is ascending: convergence is checked at 1e-4, not 0.1.
                 small_alpha=bool(C['f64']) and all(v[k][0] <= TOL['small_alpha'] and v[k][0] < v[k][ALPHAS_F64.index(1e-2)]
                                                    for v in C['f64'] for k in ('live', 'pin', 'qk_pin', 'qk_pat')),
                 mechanism=all(v <= TOL['mechanism'] * 10 for v in C['mechanism_consistency']),
                 finite=C['finite'], evaluator=all((d / 'rows' / rid(r) / 'official_metrics.json').exists() for r in rows))
        res['checks'], res['passed'] = P, all(P.values())
        res['timing'] = self.timing_summary(recs, 'sanity', rows)
        write_json(d / 'summary.json', res)
        md = sanity_markdown(res, a)
        (d / 'sanity_summary.md').write_text(md, encoding='utf-8')
        print(md)
        if res['passed']:
            write_json(d / 'passed.json', dict(passed=True, identity=self.id_hash, written_unix=time.time()))
        else:
            (d / 'passed.json').unlink(missing_ok=True)
        say(f"SANITY {'PASSED' if res['passed'] else 'FAILED'}: review sanity/sanity_summary.md before the diagnostics stage")
        if not res['passed']:
            raise SystemExit('Sanity checks failed; see sanity/sanity_summary.md')

    def deep_checks(self, row, fd=False):
        fb, fb_m, _ = self.graphs(row)
        out = dict(reproduce=[], ts_cross=[], routing=[], routing_float32=[], conservation=[], forward_exact=[], fd=[])
        rel = lambda a, b: float((a - b).abs().max()) / max(1e-12, float(b.abs().max()))
        tok = self.tokenizer

        def grad(fn, X):
            Xg = X.clone().requires_grad_(True)
            with torch.enable_grad():
                return torch.autograd.grad(fn(Xg).sum(), Xg)[0]
        for root, f in (('concept', fb), ('margin', fb_m)):
            if root == 'concept' and not f.concepts:
                continue
            z = torch.zeros_like(f.x0)
            sc = GR.path_scores(f, z, {'M6': EXP2['M6'], 'M5': EXP2['M5'], 'M6_QK': EXP2['M6_QK']}, 1, 'midpoint', root)['scores']
            for k, ref in (('M6', A.replacement_token_scores(f)), ('M5', A.total_frozen_token_scores(f)),
                           ('M6_QK', Q.path_scores(f, z, 1, 0., 'midpoint', root)['scores']['total'])):
                out['reproduce'].append(dict(root=root, case=k, value=rel(sc[k], ref.double().cpu())))
            b = IFP.baseline_x0(f, tok, 'zero')
            s, _ = IFP.ifp_scores(f, b, M_INT, 0., RULE, root, self.args.alpha_chunk)
            mine = GR.path_scores(f, b, {'IFP': EXP1['IFP']}, M_INT, RULE, root, self.args.alpha_chunk)['scores']['IFP']
            out['reproduce'].append(dict(root=root, case='IFP16', value=rel(mine, s.double())))
            X = IFP.path_points(f.x0, b, [.3, 1.])
            G = IFP.PointGates(f, X)
            ref = IFP.frozen_root(f, G, X, 0., root)
            for s_ in (('qk',), ('ln',), ('gelu',), ('tanh',), GR.FACTORS):
                out['forward_exact'].append(dict(root=root, case=str(s_), value=float((GR.chain_root(f, G, X, 0., root, s_) - ref).abs().max())))
            for go, gq in EXP3_E.values():
                out['forward_exact'].append(dict(root=root, case=f'E{go:g}{gq:g}', value=float(
                    (PR.routed_root(f, G, X, go, gq, root, share_equal=False) - GR.chain_root(f, G, X, go, root, ('qk',))).abs().max())))
            G1 = IFP.PointGates(f, f.x0[None])
            X1 = f.x0[None]
            if root == 'concept':                  # independent implementation (token_sources), concept root only
                for g, mode in ((1., 'residual'), (0., 'linear')):
                    mine = grad(lambda Z: GR.chain_root(f, G1, Z, g, root, ('qk', 'ln', 'gelu')), X1)[0]
                    ts = TS.gradient(f, attn=True, gates=True, ln='live', mode=mode)
                    out['ts_cross'].append(dict(root=root, case=f'restore qk+ln+gelu, {mode}', value=rel(mine, ts)))
                    mine = grad(lambda Z: GR.chain_root(f, G1, Z, g, root, ()), X1)[0]
                    out['ts_cross'].append(dict(root=root, case=f'frozen, {mode}', value=rel(mine, TS.gradient(f, mode=mode))))
            for g in (0., 1.):
                ref = grad(lambda Z: GR.chain_root(f, G1, Z, g, root, ('qk',)), X1)
                for share in (True, False):
                    out['routing_float32'].append(dict(root=root, case=f'E({g:g},{g:g}) share={share}',
                                               value=rel(grad(lambda Z: PR.routed_root(f, G1, Z, g, g, root, share_equal=share), X1), ref)))
            for go, gq in EXP3_E.values():
                ref = grad(lambda Z: GR.chain_root(f, G1, Z, go, root, ()), X1)
                out['routing_float32'].append(dict(root=root, case=f'E({go:g},{gq:g}) without QK = OV({go:g})',
                                           value=rel(grad(lambda Z: PR.routed_root(f, G1, Z, go, gq, root, ()), X1), ref)))
            taps = []
            Xg = X1.clone().requires_grad_(True)
            with torch.enable_grad():
                Rv = GR.chain_root(f, G1, Xg, 1., root, ('qk',), taps=taps)
                gt = torch.autograd.grad(Rv.sum(), taps)
            for l, (h, g) in enumerate(zip(taps, gt)):
                e = float(PR.splice_conservation(f, G1, l, h.detach(), g).max())
                out['conservation'].append(dict(root=root, case=f'layer {l}', value=e / max(1., float((g * h).abs().sum()))))
        # Duplicating a branch changes float32 gradient accumulation order across
        # 12 layers. Check the algebraic identity in float64 at the same tolerance,
        # retaining every float32 discrepancy above as a separate diagnostic.
        for root, f in zip(ROOTS, self.graphs64(row)):
            if root == 'concept' and not f.concepts:
                continue
            X1 = f.x0[None]
            G1 = IFP.PointGates(f, X1)
            for g in (0., 1.):
                ref = grad(lambda Z: GR.chain_root(f, G1, Z, g, root, ('qk',)), X1)
                for share in (True, False):
                    out['routing'].append(dict(root=root, case=f'E({g:g},{g:g}) share={share}',
                                               value=rel(grad(lambda Z: PR.routed_root(f, G1, Z, g, g, root, share_equal=share), X1), ref)))
            for go, gq in EXP3_E.values():
                ref = grad(lambda Z: GR.chain_root(f, G1, Z, go, root, ()), X1)
                out['routing'].append(dict(root=root, case=f'E({go:g},{gq:g}) without QK = OV({go:g})',
                                           value=rel(grad(lambda Z: PR.routed_root(f, G1, Z, go, gq, root, ()), X1), ref)))
        if fd:
            out['fd'] = self.fd_check(row)
        return out

    def fd_check(self, row):
        """Float64: finite differences of the smooth surrogates (value='live': no stop-gradient) vs autograd."""
        fb, fb_m = self.graphs64(row)
        cases = []
        for root, f in (('concept', fb), ('margin', fb_m)):
            if root == 'concept' and not f.concepts:
                continue
            X = f.x0[None]
            G = IFP.PointGates(f, X)
            gen = torch.Generator(device='cpu').manual_seed(SEED)
            v = torch.zeros_like(X)
            v[:, 1:-1] = torch.randn(X[:, 1:-1].shape, generator=gen, dtype=torch.float64).to(X.device)
            v = v * f.x0[1:-1].norm() / v.norm()
            sur = {f'chain g{g:g} {s}': (lambda Z, g=g, s=s, val='live': GR.chain_root(f, G, Z, g, root, s, value=val))
                   for g in (0., 1.) for s in (('qk',), GR.FACTORS)}
            sur.update({f'E({go:g},{gq:g})': (lambda Z, go=go, gq=gq, val='live': PR.routed_root(f, G, Z, go, gq, root, value=val, share_equal=False))
                        for go, gq in ((0., 1.), (1., 0.))})
            for name, fn in sur.items():
                Xg = X.clone().requires_grad_(True)
                with torch.enable_grad():
                    gs = torch.autograd.grad(fn(Xg, val='live').sum(), Xg)[0]
                Xg = X.clone().requires_grad_(True)
                with torch.enable_grad():
                    gt = torch.autograd.grad(fn(Xg, val='frozen').sum(), Xg)[0]
                ad = float((gs * v).sum())
                errs = []
                for eps in (1e-3, 1e-4, 1e-5):
                    with torch.no_grad():
                        fdv = float((fn(X + eps * v) - fn(X - eps * v)).sum()) / (2 * eps)
                    errs.append(abs(ad - fdv) / max(abs(ad), abs(fdv), 1e-12))
                tv = float((gs - gt).abs().max()) / max(1e-12, float(gs.abs().max()))
                cases.append(dict(root=root, case=name, value=max(min(errs), tv), fd_best=min(errs), surrogate_vs_stopgrad=tv))
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        return cases

    def timing_summary(self, recs, set_name, rows):
        t = {}
        for x in recs:
            for k, v in x['seconds'].items():
                t.setdefault(k, []).append(v)
        ev = [read_json(self.out / set_name / 'rows' / rid(r) / 'official_metrics.json')['evaluation_seconds'] for r in rows
              if (self.out / set_name / 'rows' / rid(r) / 'official_metrics.json').exists()]
        out = {k: float(np.mean(v)) for k, v in t.items()}
        out['evaluation'] = float(np.mean(ev)) if ev else None
        per = sum(v for k, v in out.items() if k != 'f64' and v is not None)
        out['projected_diagnostics_hours'] = per * self.args.rows / 3600 + out.get('f64', 0.) * self.args.f64_rows / 3600
        return out

    # ------------------------------------------------------------------ diagnostics
    def stage_diagnostics(self):
        self.require('sanity')
        a = self.args
        rows = self.rows(a.rows)
        f64_ids = {r['sample_id'] for r in rows[:a.f64_rows]}

        def ev(row, rec):
            self.evaluate('diagnostics', row, self.diag_methods(rec))
        self.loop('diagnostics', rows, lambda r: self.diag_row(r, f64=r['sample_id'] in f64_ids), ev, 'DIAGNOSTICS')
        recs = [read_json(self.out / 'diagnostics' / 'rows' / rid(r) / 'record.json') for r in rows]
        evs = [read_json(self.out / 'diagnostics' / 'rows' / rid(r) / 'official_metrics.json') for r in rows]
        S = diagnostics_summary(recs, evs)
        S['timing'] = self.timing_summary(recs, 'diagnostics', rows)
        write_json(self.out / 'diagnostics' / 'summary.json', S)
        md = diagnostics_markdown(S)
        (self.out / 'diagnostics' / 'diagnostics_summary.md').write_text(md, encoding='utf-8')
        print(md)
        bad = [x['sample_id'] for x in recs for R in x['roots'].values() for b in BASELINES
               if R['exp1'][b]['restore_all_vs_real']['max'] > TOL['pointwise_grad']]
        if bad:
            raise SystemExit(f'restore-all gradient differs from the real model at some integration point on {len(bad)} rows: '
                             'implementation problem, Experiment 3 not started')
        write_json(self.out / 'diagnostics' / 'complete.json', dict(identity=self.id_hash, primary=S['primary']['choice'],
                                                                    primary_detail=S['primary'], written_unix=time.time()))
        say(f"DIAGNOSTICS_COMPLETE; primary restore factor for Experiment 3: {S['primary']['choice'] or 'none'}")

    # ------------------------------------------------------------------ path_error
    def stage_path_error(self):
        self.require('sanity')
        primary = self.require('diagnostics')['primary']
        rows = self.rows(self.args.rows)
        diag = {r['sample_id']: read_json(self.out / 'diagnostics' / 'rows' / rid(r) / 'record.json') for r in rows}

        def ev(row, rec):
            self.evaluate('path_error', row, self.path_methods(rec, diag[row['sample_id']]))
        self.loop('path_error', rows, lambda r: self.path_row(r, diag[r['sample_id']], primary), ev, 'PATH_ERROR')
        precs = [read_json(self.out / 'path_error' / 'rows' / rid(r) / 'record.json') for r in rows]
        evs = [read_json(self.out / 'path_error' / 'rows' / rid(r) / 'official_metrics.json') for r in rows]
        S = path_summary(precs, [diag[r['sample_id']] for r in rows], evs, primary)
        write_json(self.out / 'path_error' / 'summary.json', S)
        md = path_markdown(S)
        (self.out / 'path_error' / 'path_error_summary.md').write_text(md, encoding='utf-8')
        print(md)
        write_json(self.out / 'path_error' / 'complete.json', dict(identity=self.id_hash, checks_passed=S['checks']['passed'], written_unix=time.time()))
        say('PATH_ERROR_COMPLETE')

    # ------------------------------------------------------------------ report
    def stage_report(self):
        rep = self.out / 'report'
        rep.mkdir(parents=True, exist_ok=True)
        parts = {k: (self.out / k / f).read_text(encoding='utf-8') if (self.out / k / f).exists() else None
                 for k, f in (('audit', 'audit.md'), ('sanity', 'sanity_summary.md'), ('diagnostics', 'diagnostics_summary.md'),
                              ('path_error', 'path_error_summary.md'))}
        js = {k: read_json(self.out / k / f) if (self.out / k / f).exists() else None
              for k, f in (('audit', 'audit.json'), ('sanity', 'summary.json'), ('diagnostics', 'summary.json'), ('path_error', 'summary.json'))}
        figs = make_figures(js.get('diagnostics'), rep)
        md = report_markdown(parts, js, figs)
        (rep / 'qk_diagnostic_report.md').write_text(md, encoding='utf-8')
        write_json(rep / 'report.json', dict(parts=js, figures=figs))
        print(md)


# ====================================================================================
# audit facts (verified by code inspection; reported, not computed)
# ====================================================================================
AUDIT_FACTS = [
    'IFP completeness target = the attributed root: concept = SAE pre-activation readout at CLS of layer L-1 '
    '(IFP._concept_root / PointGates.root_preact), margin = real logit margin; computed per root (run_qk_path.compute, '
    'IFP.real_roots).',
    'Same baseline for scores and completeness (IFP.baseline_x0: content rows 0 / [MASK] / [PAD], [CLS] / [SEP] = x0); '
    'scores = sum_d of (mean_alpha gradient) x (x0 - b), summed over tokens for Σ.',
    'IFP (any gamma) integrates the gradient of a DIFFERENT function at every alpha (gates, TopK active set and SAE error '
    're-frozen at x(alpha)): it is not IG of one scalar function and has no completeness axiom; only real IG does '
    '(up to quadrature).',
    'm = 1 frozen methods (M5 / M6) are affine in x0: Σ scores = F_x(x) - F_x(b) exactly (extrapolation of the frozen chain '
    'to the baseline).',
    'qk_path_v1 reported the IFP gap as a MEAN over test rows only; per-row values are in test/rows/*/scores.json (extra).',
    'qk_path_v1 QK share compares a first-order prediction (alpha = 1) with a finite removal effect; the overestimate is '
    'therefore not attributable to one cause from that number alone.',
    'Real QK effect of qk_path_v1 = (attention live) - (all patterns pinned to the clean pattern), LN / GELU live: one '
    'intervention definition; its alpha -> 0 limit is the Real-QK gradient score.',
    "qk_source='all' (first plan of the QK path) was never implemented; E(0,1) of path_error_routing is that idea.",
    'Two concept readouts exist in the repository: SAE pre-activation (IFP, QK path, this run) and TopK code '
    '(token_sources.real_root); this run uses the pre-activation readout throughout.',
]


# ====================================================================================
# summaries (pure numpy on the saved records)
# ====================================================================================
def _np(v):
    return np.asarray(v, float)


def _scores(R):
    s = {k: _np(v) for k, v in R['exp2']['scores'].items()}
    for k, (a, b) in QK_PARTS.items():
        s[k] = s[a] - s[b]
    return s


def gap_closed(base, rest, real):
    """(mean(rest) - mean(base)) / (mean(real) - mean(base)) over rows where all three exist; bootstrap CI over rows;
    None when the denominator is below MIN_DEN."""
    idx = [i for i in range(len(base)) if all(v[i] is not None and np.isfinite(v[i]) for v in (base, rest, real))]
    if len(idx) < 3:
        return None
    b, r, R = (_np([v[i] for i in idx]) for v in (base, rest, real))
    den = R.mean() - b.mean()
    if abs(den) < MIN_DEN:
        return dict(point=None, reason=f'|metric(Real) - metric(base)| = {abs(den):.3f} < {MIN_DEN}', n=len(idx))
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(QP.REPS):
        j = rng.integers(0, len(idx), len(idx))
        d = R[j].mean() - b[j].mean()
        if abs(d) >= MIN_DEN / 2:
            vals.append((r[j].mean() - b[j].mean()) / d)
    return dict(point=float((r.mean() - b.mean()) / den), lo=float(np.quantile(vals, .025)), hi=float(np.quantile(vals, .975)),
                resamples_used=len(vals), n=len(idx))


def agreement_table(recs, preds_fn, roots=ROOTS):
    """{root: {pred: {effect_def: {alpha: per-row metric lists}}}} (pred = alpha * score).
    OV predictions retain their pinned target and also use the live target for
    paired comparisons with total predictions; both methods must use the same effect.
    """
    out = {}
    for root in roots:
        rr = [x for x in recs if root in x['roots'] and root in x['effects']]
        tab = {}
        for x in rr:
            sc = preds_fn(x, root)
            E = {k: _np(v) for k, v in x['effects'][root].items()}
            fl = NOISE * max(1., abs(x['root_values'][root])) * max(1, x['T'] - 2)
            targets = {'qk_pin': E['live'] - E['pin'], 'qk_pat': E['pat'], 'live': E['live'], 'pin': E['pin']}
            for name, (kind, s) in sc.items():
                defs = ('qk_pin', 'qk_pat') if kind == 'qk' else ('live',) if kind == 'total' else ('pin', 'live')
                for dname in defs:
                    for ia, a in enumerate(ALPHAS):
                        m = GR.agreement(a * s, targets[dname][ia], fl * a)
                        cell = tab.setdefault(name, {}).setdefault(dname, {}).setdefault(str(a), {})
                        for k, v in m.items():
                            cell.setdefault(k, []).append(v)
                if kind == 'total':
                    m = GR.agreement(s, _np(x['deletion'][root]), fl)
                    cell = tab.setdefault(name, {}).setdefault('deletion', {}).setdefault('-', {})
                    for k, v in m.items():
                        cell.setdefault(k, []).append(v)
        out[root] = dict(rows=len(rr), table=tab)
    return out


def summarise_cell(cell):
    return {k: dict(mean=float(np.mean([x for x in v if x is not None])) if any(x is not None for x in v) else None,
                    median=float(np.median([x for x in v if x is not None])) if any(x is not None for x in v) else None,
                    n=sum(x is not None for x in v), excluded=sum(x is None for x in v), ci=boot(v))
            for k, v in cell.items() if k not in ('sum_abs_eff', 'sum_abs_pred')}


def paired(tab, a, b, dname, alpha, metric='spearman'):
    x, y = tab[a][dname][alpha][metric], tab[b][dname][alpha][metric]
    d = [u - v for u, v in zip(x, y) if u is not None and v is not None]
    return boot(d)


def comp_suff(evs, names):
    """Per-row Comp / Suff of the given method keys (rows where the method was evaluated)."""
    out = {}
    for n in names:
        rows = [(e['sample_id'], e['evaluation']['metrics'][n]) for e in evs if n in e['evaluation']['metrics']]
        out[n] = dict(ids=[r[0] for r in rows], comp=[r[1]['comp'] for r in rows], suff=[r[1]['suff'] for r in rows])
    return out


def cs_table(cs, refs):
    rows = {}
    for n, v in cs.items():
        r = dict(N=len(v['ids']), comp=boot(v['comp']), suff=boot(v['suff']))
        for ref in refs:
            if ref in cs and ref != n and cs[ref]['ids'] == v['ids']:
                r[f'd_comp_vs_{ref}'] = boot(_np(v['comp']) - _np(cs[ref]['comp']))
                r[f'd_suff_vs_{ref}'] = boot(_np(v['suff']) - _np(cs[ref]['suff']))
        rows[n] = r
    return rows


def magnitudes(recs, preds, roots=ROOTS):
    """Predicted |OV|, |QK|, |Total| (L1 over content tokens), QK share, QK/OV ratio; real counterparts per alpha."""
    out = {}
    for root in roots:
        rr = [x for x in recs if root in x['roots'] and root in x['effects']]
        res = {}
        for name, (tot, ov) in preds.items():
            sh, ra, l_ov, l_qk = [], [], [], []
            for x in rr:
                s = _scores(x['roots'][root])
                o, q = np.abs(s[ov][1:-1]).sum(), np.abs((s[tot] - s[ov])[1:-1]).sum()
                l_ov.append(o); l_qk.append(q)
                sh.append(q / (o + q) if o + q > 0 else None)
                ra.append(q / o if o > NOISE else None)
            res[name] = dict(l1_ov=pct(l_ov), l1_qk=pct(l_qk), qk_share=boot(sh), qk_ov_ratio=pct(ra))
        real = {}
        for ia, a in enumerate(ALPHAS):
            sh, ra = [], []
            for x in rr:
                E = {k: _np(v)[ia][1:-1] for k, v in x['effects'][root].items()}
                o, q = np.abs(E['pin']).sum(), np.abs(E['live'] - E['pin']).sum()
                fl = NOISE * max(1., abs(x['root_values'][root])) * max(1, x['T'] - 2)
                sh.append(q / (o + q) if o + q > fl else None)
                ra.append(q / o if o > fl else None)
            real[str(a)] = dict(qk_share=boot(sh), qk_ov_ratio=pct(ra))
        out[root] = dict(rows=len(rr), predicted=res, real=real)
    return out


def exp1_summary(recs):
    out = {}
    for root in ROOTS:
        rr = [x for x in recs if root in x['roots']]
        if not rr:
            continue
        R = dict(rows=len(rr), baselines={}, quadrature={}, per_alpha={}, reduction={}, worst=[])
        for bname in BASELINES:
            tab = {}
            for name in EXP1:
                g, gn, ratio, dR_all = [], [], [], []
                for x in rr:
                    e = x['roots'][root]['exp1'][bname]
                    dR = e['R_x'] - e['R_b']
                    s = float(np.sum(e['scores'][name]))
                    g.append(abs(s - dR)); dR_all.append(abs(dR))
                    gn.append(abs(s - dR) / max(1e-6, abs(e['R_x']) + abs(e['R_b'])))
                    ratio.append((s, dR))
                md = float(np.median(dR_all))
                keep = [i for i, d in enumerate(dR_all) if d >= .1 * md and d > 1e-6]
                tab[name] = dict(abs_gap=pct(g), scale_normalised_gap=pct(gn), rel_gap=pct([g[i] / dR_all[i] for i in keep]),
                                 sum_over_dR=pct([ratio[i][0] / ratio[i][1] for i in keep]), rel_rows_excluded=len(g) - len(keep))
            R['baselines'][bname] = tab
        # quadrature (zero baseline)
        for name in ('RealIG', 'RestoreAll'):
            for rule in ('midpoint', 'gauss_legendre'):
                R['quadrature'][f'{name}|{rule}'] = {
                    str(m): pct([abs(x['roots'][root]['quad'][f'{name}|{rule}|{m}'] - (x['roots'][root]['exp1']['zero']['R_x'] - x['roots'][root]['exp1']['zero']['R_b']))
                                 for x in rr]) for m in QUAD_REAL}
        for name in ('IFull', 'IFP', 'IFP_QK', 'IFull_QK'):
            last = QUAD_FROZEN[-1]
            R['quadrature'][f'{name}|own_convergence'] = {
                str(m): pct([abs(x['roots'][root]['quad'][f'{name}|midpoint|{m}'] - x['roots'][root]['quad'][f'{name}|midpoint|{last}'])
                             for x in rr]) for m in QUAD_FROZEN}
        # pointwise restore-all check
        R['restore_all_pointwise_max'] = max(x['roots'][root]['exp1'][b]['restore_all_vs_real']['max'] for x in rr for b in BASELINES)
        R['ifp_all_vs_real_pointwise'] = pct([x['roots'][root]['exp1']['zero']['ifp_all_vs_real_max'] for x in rr])
        # per-alpha (zero baseline): integrand and gradient norm, mean over rows
        al = rr[0]['roots'][root]['exp1']['zero']['alphas']
        for name in EXP1:
            I = _np([x['roots'][root]['exp1']['zero']['integrand'][name] for x in rr])
            Gn = _np([x['roots'][root]['exp1']['zero']['grad_norm'][name] for x in rr])
            R['per_alpha'][name] = dict(alphas=al, integrand_mean=I.mean(0).tolist(), integrand_median=np.median(I, 0).tolist(),
                                        abs_integrand_mean=np.abs(I).mean(0).tolist(), grad_norm_median=np.median(Gn, 0).tolist())
        ref = _np([x['roots'][root]['exp1']['zero']['integrand']['RealIG'] for x in rr])
        for name in ('IFull', 'IFP', 'IFP_QK', 'IFull_QK'):
            D = _np([x['roots'][root]['exp1']['zero']['integrand'][name] for x in rr]) - ref
            R['per_alpha'][name]['abs_excess_over_real_mean'] = np.abs(D).mean(0).tolist()
        gates = _np([x['roots'][root]['exp1']['zero']['gates'] for x in rr])       # [rows, alpha, 2L, 3]
        R['per_alpha']['_ln_content_min_median'] = np.median(gates[..., 0], 0).tolist()
        R['per_alpha']['_ln_content_mean_median'] = np.median(gates[..., 1], 0).tolist()
        for name in ('IFP', 'IFull'):
            Sn = _np([x['roots'][root]['exp1']['zero']['sae_norms'][name] for x in rr])  # [rows, alpha, layers, 2]
            R['per_alpha'][f'_sae_{name}_feature_median'] = np.median(Sn[..., 0], 0).tolist()
            R['per_alpha'][f'_sae_{name}_error_median'] = np.median(Sn[..., 1], 0).tolist()
        # share of the IFull / IFP gap removed by restoring one factor (median over rows, guarded)
        for fam, base in (('IFull', 'IFull'), ('IFP', 'IFP')):
            for name in [k for k in EXP1 if k.startswith(fam) and k != base] + (['RestoreAll'] if fam == 'IFull' else []):
                v = []
                for x in rr:
                    e = x['roots'][root]['exp1']['zero']
                    dR = e['R_x'] - e['R_b']
                    gb = abs(float(np.sum(e['scores'][base])) - dR)
                    gx = abs(float(np.sum(e['scores'][name])) - dR)
                    v.append((gb - gx) / gb if gb > max(1e-6, 1e-3 * abs(dR)) else None)
                R['reduction'][f'{name} vs {base}'] = pct(v)
        worst = sorted(((abs(float(np.sum(x['roots'][root]['exp1']['zero']['scores']['IFP'])) -
                             (x['roots'][root]['exp1']['zero']['R_x'] - x['roots'][root]['exp1']['zero']['R_b'])), x) for x in rr),
                       key=lambda t: -t[0])[:5]
        R['worst'] = [dict(sample_id=x['sample_id'], abs_gap_ifp=g, T=x['T'], text=' '.join(x['tokens'][1:-1])[:200],
                           R_x=x['roots'][root]['exp1']['zero']['R_x'], R_b=x['roots'][root]['exp1']['zero']['R_b'],
                           abs_gap_ifp_qk=abs(float(np.sum(x['roots'][root]['exp1']['zero']['scores']['IFP_QK'])) -
                                              (x['roots'][root]['exp1']['zero']['R_x'] - x['roots'][root]['exp1']['zero']['R_b'])),
                           abs_gap_ifull=abs(float(np.sum(x['roots'][root]['exp1']['zero']['scores']['IFull'])) -
                                             (x['roots'][root]['exp1']['zero']['R_x'] - x['roots'][root]['exp1']['zero']['R_b'])))
                      for g, x in worst]
        out[root] = R
    out['classification'] = classify_exp1(out)
    return out


def classify_exp1(S):
    """Pre-specified reading of Experiment 1 (zero baseline, medians over rows)."""
    res = {}
    for root in ROOTS:
        R = S.get(root)
        if not R:
            continue
        z = R['baselines']['zero']
        med = lambda k: z[k]['abs_gap']['median']
        real16 = R['quadrature']['RealIG|midpoint']['16']['median']
        real256 = R['quadrature']['RealIG|midpoint']['256']['median']
        bmed = {b: R['baselines'][b]['IFP']['abs_gap']['median'] for b in BASELINES}
        res[root] = dict(
            implementation=R['restore_all_pointwise_max'] <= TOL['pointwise_grad'],
            real_ig_gap_m16=real16, real_ig_gap_m256=real256, quadrature_converges=real256 <= real16,
            ifp_gap=med('IFP'), ifull_gap=med('IFull'), ifp_all_gap=med('IFP_All'), restore_all_gap=med('RestoreAll'),
            gate_freezing_contribution=med('IFull') - med('RestoreAll'), error_exclusion_contribution=med('IFP_All') - med('RestoreAll'),
            baseline_ratio_max_min=max(bmed.values()) / max(1e-12, min(bmed.values())), baseline_medians=bmed,
            single_factor_reduction_ifull={k.split(' ')[0]: (R['reduction'][k] or {}).get('median') for k in R['reduction'] if k.endswith('vs IFull')},
            single_factor_reduction_ifp={k.split(' ')[0]: (R['reduction'][k] or {}).get('median') for k in R['reduction'] if k.endswith('vs IFP')})
    return res


def exp2_preds(x, root):
    s = _scores(x['roots'][root])
    p = {k: ('qk', s[k]) for k in QK_PARTS}
    p.update({k: ('total', s[k]) for k in TOTAL_PRED})
    p.update({k: ('ov', s[k]) for k in OV_PRED})
    return p


def diagnostics_summary(recs, evs):
    S = dict(rows=len(recs), exp1=exp1_summary(recs))
    ag = agreement_table(recs, exp2_preds)
    S['exp2'] = {root: dict(rows=v['rows'], table={p: {d: {a: summarise_cell(c) for a, c in dd.items()} for d, dd in pd.items()}
                                                   for p, pd in v['table'].items()}) for root, v in ag.items()}
    pairs = [('QKonly_M5', 'RealQK'), ('QKonly_M6', 'RealQK'), ('QKonly_M6', 'QKonly_M5')]
    pairs += [(f'QKonly_{b}{t}', f'QKonly_{b}') for b in ('M5', 'M6') for t in TAGS if t]
    pairs += [('M5_QK', 'RealOVQK'), ('M6_QK', 'RealOVQK'), ('M6_QK', 'M6'), ('M5_QK', 'M5'), ('RealOVQK', 'RealOV')]
    S['exp2_paired'] = {root: {f'{a} - {b}': {f'{d}|{al}|{m}': paired(ag[root]['table'], a, b, d, al, m)
                                              for d in (('qk_pin', 'qk_pat') if a.startswith('QK') or a == 'RealQK' else ('live',))
                                              for al in ('0.001', '1.0') for m in ('spearman', 'nae')}
                               for a, b in pairs if a in ag[root]['table'] and b in ag[root]['table']} for root in ROOTS}
    # gap closed by restoring LN / GELU / LN+GELU (+tanh), per base, per QK metric
    gc = {}
    for root in ROOTS:
        tab = ag[root]['table']
        if 'RealQK' not in tab:
            continue
        for b in ('M5', 'M6'):
            for t in [t for t in TAGS if t]:
                for d, al, m in (('qk_pin', '1.0', 'spearman'), ('qk_pin', '0.001', 'spearman'), ('qk_pin', '1.0', 'nae'),
                                 ('qk_pin', '0.001', 'nae'), ('qk_pat', '1.0', 'spearman')):
                    gc.setdefault(root, {})[f'{b}{t}|{d}|{al}|{m}'] = gap_closed(tab[f'QKonly_{b}'][d][al][m], tab[f'QKonly_{b}{t}'][d][al][m],
                                                                                 tab['RealQK'][d][al][m])
    S['gap_closed'] = gc
    S['magnitudes'] = magnitudes(recs, {'Real': ('RealOVQK', 'RealOV'), **{f'{b}{t}': (f'{b}_QK{t}', f'{b}{t}') for b in ('M5', 'M6') for t in TAGS}})
    f64 = [dict(root=r, **v) for x in recs if 'f64' in x for r, v in x['f64'].items()]
    S['small_alpha_f64'] = {r: {k: _np([v[k] for v in f64 if v['root'] == r]).mean(0).tolist() for k in ('live', 'pin', 'qk_pin', 'qk_pat')}
                            for r in ROOTS if any(v['root'] == r for v in f64)}
    S['small_alpha_f64_rows'] = len({x['sample_id'] for x in recs if 'f64' in x})
    names = sorted({k for e in evs for k in e['evaluation']['metrics']})
    S['comp_suff'] = cs_table(comp_suff(evs, names), [f'{r}__{root}' for root in ROOTS for r in ('M6', 'M6_QK', 'RealOVQK', 'RealIG', 'IFP')])
    # primary factor for Experiment 3 (PRIMARY_RULE)
    cand = {}
    for t in ('_LN', '_GELU', '_LN_GELU'):
        g = [gc.get(r, {}).get(f'M6{t}|qk_pin|1.0|spearman') for r in ROOTS]
        if all(x and x.get('point') is not None for x in g):
            cand[t] = dict(mean_point=float(np.mean([x['point'] for x in g])), ci_excludes_0=all(x['lo'] > 0 for x in g),
                           per_root={r: x for r, x in zip(ROOTS, g)})
    ok = {t: c for t, c in cand.items() if c['ci_excludes_0']}
    S['primary'] = dict(rule=PRIMARY_RULE, candidates=cand, choice=max(ok, key=lambda t: ok[t]['mean_point']) if ok else None)
    return S


def path_summary(precs, diags, evs, primary):
    def preds(x, root):
        i = [j for j, p in enumerate(precs) if p['sample_id'] == x['sample_id']][0]
        sc = {k: _np(v) for k, v in precs[i]['roots'][root]['scores'].items()}
        s2 = _scores(x['roots'][root])
        out = {}
        for k in sc:
            out[k] = ('total', sc[k])
            go = 1. if k.endswith('10') or k.endswith('11') else 0.
            base = s2[('M5' if go else 'M6') + (primary if k.startswith('X') else '')]
            out[f'QKonly_{k}'] = ('qk', sc[k] - base)
        for k in ('RealQK', 'QKonly_M6', 'QKonly_M5'):
            out[k] = ('qk', s2[k])
        for k in ('RealOVQK', 'M6_QK', 'M5_QK'):
            out[k] = ('total', s2[k])
        return out
    ag = agreement_table(diags, preds)
    S = dict(rows=len(precs), primary=primary)
    S['table'] = {root: dict(rows=v['rows'], table={p: {d: {a: summarise_cell(c) for a, c in dd.items()} for d, dd in pd.items()}
                                                    for p, pd in v['table'].items()}) for root, v in ag.items()}
    pairs = [('QKonly_E01', 'QKonly_M6'), ('QKonly_G01', 'QKonly_M6'), ('QKonly_E01', 'QKonly_G01'), ('QKonly_E01', 'RealQK'),
             ('QKonly_E10', 'QKonly_M5'), ('QKonly_G10', 'QKonly_M5')]
    if primary:
        pairs += [('QKonly_XE01', 'QKonly_E01'), ('QKonly_XE01', 'QKonly_M6'), ('QKonly_XG01', 'QKonly_G01')]
    tpairs = [('E01', 'M6_QK'), ('G01', 'M6_QK'), ('E01', 'G01'), ('E10', 'M5_QK')]
    S['paired'] = {root: {**{f'{a} - {b}': {f'{d}|{al}|{m}': paired(ag[root]['table'], a, b, d, al, m)
                                            for d in ('qk_pin', 'qk_pat') for al in ('0.001', '1.0') for m in ('spearman', 'nae')}
                             for a, b in pairs if a in ag[root]['table'] and b in ag[root]['table']},
                          **{f'{a} - {b}': {f'live|{al}|{m}': paired(ag[root]['table'], a, b, 'live', al, m)
                                            for al in ('0.001', '1.0') for m in ('spearman', 'nae')}
                             for a, b in tpairs if a in ag[root]['table'] and b in ag[root]['table']}} for root in ROOTS}
    # OV / QK interaction of the error weights (E factorial), per row, on the QK Spearman at alpha 1 and on Comp / Suff
    inter = {}
    for root in ROOTS:
        tab = ag[root]['table']
        if not all(f'QKonly_E{c}' in tab for c in ('00', '10', '01', '11')):
            continue
        sp = {c: tab[f'QKonly_E{c}']['qk_pin']['1.0']['spearman'] for c in ('00', '10', '01', '11')}
        inter[root] = dict(qk_spearman_alpha1=boot([None if None in v else v[3] - v[1] - v[2] + v[0]
                                                    for v in zip(sp['00'], sp['10'], sp['01'], sp['11'])]))
        cs = comp_suff(evs, [f'E{c}__{root}' for c in ('00', '10', '01', '11')])
        for k in ('comp', 'suff'):
            v = [_np(cs[f'E{c}__{root}'][k]) for c in ('00', '10', '01', '11')]
            inter[root][k] = boot(v[3] - v[1] - v[2] + v[0]) if len({len(x) for x in v}) == 1 else None
    S['interaction'] = inter
    S['magnitudes'] = {}
    for root in ROOTS:
        res = {}
        for k in ('E00', 'E10', 'E01', 'E11', 'G10', 'G01') + (('XE01', 'XG01') if primary else ()):
            sh = []
            for p, x in zip(precs, diags):
                if root not in p['roots']:
                    continue
                sc = _np(p['roots'][root]['scores'][k])
                s2 = _scores(x['roots'][root])
                go = 1. if k.endswith('10') or k.endswith('11') else 0.
                base = s2[('M5' if go else 'M6') + (primary if k.startswith('X') else '')]
                o, q = np.abs(base[1:-1]).sum(), np.abs((sc - base)[1:-1]).sum()
                sh.append(q / (o + q) if o + q > 0 else None)
            res[k] = dict(qk_share=boot(sh))
        S['magnitudes'][root] = res
    names = sorted({k for e in evs for k in e['evaluation']['metrics']})
    S['comp_suff'] = cs_table(comp_suff(evs, names), [f'{r}__{root}' for root in ROOTS for r in ('M6', 'M6_QK', 'M5_QK', 'RealOVQK')])
    chk = [c for p in precs for R in p['roots'].values() for c in R['checks'].values()]
    S['checks'] = dict(E00_vs_M6QK=max(c['E00_vs_M6QK'] for c in chk), E11_vs_M5QK=max(c['E11_vs_M5QK'] for c in chk),
                       noQK_vs_OV=max(c['noQK_vs_OV'] for c in chk), max_value_error=max(c['max_value_error'] for c in chk))
    S['checks']['passed'] = (S['checks']['E00_vs_M6QK'] <= 1e-5 and S['checks']['E11_vs_M5QK'] <= 1e-5 and S['checks']['noQK_vs_OV'] <= 1e-5
                             and S['checks']['max_value_error'] <= TOL['value'])
    return S


# ====================================================================================
# markdown
# ====================================================================================
def audit_markdown(A_):
    L = ['# QK diagnostic: audit', '', '## Verified by code inspection', ''] + [f'- {f}' for f in A_['facts']] + ['']
    d = A_['dev_rows']
    L += ['## Development rows', '', f"- available {d['available']}, used {d['used']} (sanity {d['sanity']}); all token_dev ids: {d['all_token_dev']}; "
          f"tiers {d['tiers']}; GLUE-test text overlap: {d['glue_test_overlap']}", '']
    m = A_['mechanism_rows']
    L += [f"- qk_path_v1 mechanism rows: {m['n']}; equal to the first dev rows: {m['equal_to_dev_prefix']}", '']
    L += ['## Historical test-1000 IFP completeness (read only; saved per-row values of qk_path_v1, nothing recomputed)', '']
    for root, h in A_['historical_test1000_ifp_gap']['roots'].items():
        L += [f'### {root} root ({h["rows"]} rows)', '', '| quantity | mean | median | P75 | P90 | P95 | P99 | max |', '|---|---|---|---|---|---|---|---|']
        for k in ('abs_gap_ov', 'abs_gap_total', 'abs_real_delta', 'rel_gap_ov', 'rel_gap_total'):
            v = h[k]
            if v:
                L.append(f"| {k} | {v['mean']:.3g} | {v['median']:.3g} | {v['p75']:.3g} | {v['p90']:.3g} | {v['p95']:.3g} | {v['p99']:.3g} | {v['max']:.3g} |")
        L += [f"- relative gaps exclude {h['rel_rows_excluded']} rows with |ΔR| < 0.1 × median |ΔR|; worst rows (|gap| OV): "
              + ', '.join(f'{n} {g:.3g}' for g, n in h['worst_ov']), '']
    if A_['idea4_completeness_tables']:
        L += ['## Idea-4 completeness tables (read only)', '']
        for k, v in A_['idea4_completeness_tables'].items():
            L += [f'`{k}`', '', '```', v.strip()[:4000], '```', '']
    return '\n'.join(L)


def sanity_markdown(res, a):
    C, P = res['cases'], res['checks']
    yn = lambda b: 'yes' if b else '**NO**'
    mx = lambda k: max((c['value'] for c in C[k]), default=None)
    L = ['# QK diagnostic: sanity checks', '', f"Rows: {len(res['rows'])} development rows; model-level checks on the first {a.deep_rows}, "
         f'float64 finite differences on the first {a.fd_rows}, float64 small-alpha convergence on all sanity rows.', '',
         '| check | observed | limit | passed |', '|---|---|---|---|',
         f"| frozen / restored chains vs real model at every freezing point (max) | {sci(C['value_error'])} | {TOL['value']} | {yn(P['value'])} |",
         f"| forward value: every restore subset and E(γov,γqk) vs frozen chain (max abs) | {sci(mx('forward_exact'))} | exactly 0 | {yn(P['forward_exact'])} |",
         f"| Restore-All gradient vs real-model gradient, EVERY integration point, 3 baselines (max rel) | {sci(C['restore_all_pointwise'])} | {TOL['pointwise_grad']} | {yn(P['restore_all_pointwise'])} |",
         f"| Restore-All / Restore-OV vs Real-OV+QK / Real-OV at the clean point (max rel) | {sci(C['restore_all_clean_point'])} / {sci(C['restore_ov_clean_point'])} | {TOL['pointwise_grad']} | {yn(P['restore_all_pointwise'])} |",
         f"| reductions: M6, M5, M6+QK (qk_path), IFP-16 (max rel) | {sci(mx('reproduce'))} | {TOL['reproduce']} | {yn(P['reproduce'])} |",
         f"| token_sources cross-check, concept root (max rel) | {sci(mx('ts_cross'))} | {TOL['ts_cross']} | {yn(P['ts_cross'])} |",
         f"| routing reductions E(g,g) = chain(g)+QK, E without QK = OV(γov), float64 (max rel) | {sci(mx('routing'))} | {TOL['routing']} | {yn(P['routing'])} |",
         f"| same routing reductions, float32 (rounding diagnostic, max rel) | {sci(mx('routing_float32'))} | descriptive | — |",
         f"| splice conservation <g,h> = features + bias + error (max rel) | {sci(mx('conservation'))} | {TOL['conservation']} | {yn(P['conservation'])} |",
         f"| float64 surrogate: FD (best eps) and surrogate = stop-gradient gradient (max) | {sci(mx('fd'))} | {TOL['fd']} | {yn(P['fd'])} |",
         f"| small α (float64): rel. error of E/α vs real scores at α = 1e-4, and decreasing from 1e-2 | see below | {TOL['small_alpha']} | {yn(P['small_alpha'])} |",
         f"| α = 1 effects vs the saved qk_path_v1 mechanism rows (max abs) | {sci(max(C['mechanism_consistency'], default=None))} | {TOL['mechanism'] * 10} | {yn(P['mechanism'])} |",
         f"| finite | {C['finite']} | true | {yn(P['finite'])} |",
         f"| official evaluator on every row | | all rows | {yn(P['evaluator'])} |", '', f"**Sanity passed: {res['passed']}**", '']
    L += ['## Small-α convergence (float64): Σ|E/α − score| / Σ|score| over content tokens', '',
          '| row | root | quantity | ' + ' | '.join(f'α={a:g}' for a in ALPHAS_F64) + ' |', '|---|---|---|' + '---|' * len(ALPHAS_F64)]
    for v in C['f64']:
        for k, lab in (('live', 'live → Real-OV+QK'), ('pin', 'pinned → Real-OV'), ('qk_pin', 'QK (pinned) → Real-QK'), ('qk_pat', 'QK (pattern) → Real-QK')):
            L.append(f"| {v['sample_id']} | {v['root']} | {lab} | " + ' | '.join(f'{e:.1e}' for e in v[k]) + ' |')
    t = res['timing']
    L += ['', '## Time per row (s)', '', ', '.join(f'{k} {v:.1f}' for k, v in t.items() if k != 'projected_diagnostics_hours' and v is not None), '',
          f"Projected diagnostics stage ({a.rows} rows, float64 block on {a.f64_rows}): ≈ {t['projected_diagnostics_hours']:.1f} h; "
          'path_error is a small fraction of that.', '']
    return '\n'.join(L)


def gc_text(v):
    if not v:
        return '— (fewer than 3 rows)'
    if v.get('point') is None:
        return f"— ({v.get('reason', 'n/a')})"
    return f"{v['point']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}] (n={v['n']}, resamples {v['resamples_used']})"


def _q(v, k='median'):
    return '—' if not v else f'{v[k]:.3g}'


def diagnostics_markdown(S):
    L = ['# QK diagnostic: Experiments 1 and 2 (development rows)', '', f"Rows: {S['rows']}.", '',
         '## Experiment 1: completeness of the integrated methods (Σ scores vs real ΔR of the same root and baseline)', '']
    for root in ROOTS:
        R = S['exp1'].get(root)
        if not R:
            continue
        L += [f'### {root} root ({R["rows"]} rows)', '', '| method | baseline | median |gap| | P90 | P99 | max | median |gap|/(|R(x)|+|R(b)|) | median |gap|/|ΔR| | median Σ/ΔR |',
              '|---|---|---|---|---|---|---|---|---|']
        for bname in BASELINES:
            for name in EXP1:
                v = R['baselines'][bname][name]
                L.append(f"| {name} | {bname} | {_q(v['abs_gap'])} | {_q(v['abs_gap'], 'p90')} | {_q(v['abs_gap'], 'p99')} | {_q(v['abs_gap'], 'max')} | "
                         f"{_q(v['scale_normalised_gap'])} | {_q(v['rel_gap'])} | {_q(v['sum_over_dR'])} |")
        L += ['', f"Restore-All vs real gradient at every integration point: max rel {R['restore_all_pointwise_max']:.2e}.", '',
              '| quadrature (zero baseline): median |Σ − ΔR| | ' + ' | '.join(f'm={m}' for m in QUAD_REAL) + ' |', '|---|' + '---|' * len(QUAD_REAL)]
        for k in ('RealIG|midpoint', 'RealIG|gauss_legendre', 'RestoreAll|midpoint', 'RestoreAll|gauss_legendre'):
            L.append(f'| {k} | ' + ' | '.join(_q(R['quadrature'][k][str(m)]) for m in QUAD_REAL) + ' |')
        L += ['', '| own convergence: median |Σ_m − Σ_64| | ' + ' | '.join(f'm={m}' for m in QUAD_FROZEN) + ' |', '|---|' + '---|' * len(QUAD_FROZEN)]
        for k in ('IFull', 'IFP', 'IFP_QK', 'IFull_QK'):
            L.append(f'| {k} | ' + ' | '.join(_q(R['quadrature'][f'{k}|own_convergence'][str(m)]) for m in QUAD_FROZEN) + ' |')
        L += ['', '| one factor restored | median share of the |gap| removed |', '|---|---|']
        L += [f'| {k} | {_q(v)} |' for k, v in R['reduction'].items()]
        pa = R['per_alpha']
        L += ['', '| α | ' + ' | '.join(f'{a:.3f}' for a in pa['RealIG']['alphas']) + ' |', '|---|' + '---|' * len(pa['RealIG']['alphas'])]
        for k in ('RealIG', 'IFull', 'IFP', 'IFP_QK'):
            L.append(f'| mean integrand {k} | ' + ' | '.join(f'{v:.3g}' for v in pa[k]['integrand_mean']) + ' |')
        for k in ('IFull', 'IFP', 'IFP_QK'):
            L.append(f'| mean |integrand − Real| {k} | ' + ' | '.join(f'{v:.3g}' for v in pa[k]['abs_excess_over_real_mean']) + ' |')
        for k in ('RealIG', 'IFP'):
            L.append(f'| median ‖g‖ {k} | ' + ' | '.join(f'{v:.3g}' for v in pa[k]['grad_norm_median']) + ' |')
        lnmin = np.asarray(pa['_ln_content_min_median'])
        L.append('| min over layers of the median content LN denominator | ' + ' | '.join(f'{v:.3g}' for v in lnmin.min(-1)) + ' |')
        L += ['', 'Worst rows (IFP, zero baseline): ' + '; '.join(f"{w['sample_id']} T={w['T']} |gap| IFP {w['abs_gap_ifp']:.3g} / IFP+QK "
                                                               f"{w['abs_gap_ifp_qk']:.3g} / IFull {w['abs_gap_ifull']:.3g} «{w['text'][:80]}»"
                                                               for w in R['worst']), '']
        c = S['exp1']['classification'][root]
        L += [f"Reading ({root}): pointwise implementation check {'passed' if c['implementation'] else '**FAILED**'}; Real-IG median gap "
              f"m=16 {c['real_ig_gap_m16']:.3g} → m=256 {c['real_ig_gap_m256']:.3g}; median |gap| IFull {c['ifull_gap']:.3g} (gates frozen, errors kept), "
              f"IFP_All {c['ifp_all_gap']:.3g} (gates restored, errors excluded), IFP {c['ifp_gap']:.3g}, Restore-All {c['restore_all_gap']:.3g}; "
              f"baseline max/min ratio of the IFP gap {c['baseline_ratio_max_min']:.2f}.", '']
    L += ['## Experiment 2: QK distortion (clean-point scores vs real perturbation effects; prediction = α × score)', '']
    for root in ROOTS:
        R = S['exp2'].get(root)
        if not R or 'RealQK' not in R['table']:
            continue
        tab = R['table']
        L += [f'### {root} root ({R["rows"]} rows): QK term vs real QK effect (pinned definition)', '',
              '| method | ' + ' | '.join(f'ρ α={a:g}' for a in ALPHAS) + ' | NAE α=0.001 | NAE α=1 | sign α=1 |', '|---|' + '---|' * (len(ALPHAS) + 3)]
        for k in QK_PARTS:
            c = tab[k]['qk_pin']
            L.append(f'| {k} | ' + ' | '.join(fmt(c[str(a)]['spearman']['mean']) for a in ALPHAS) +
                     f" | {fmt(c['0.001']['nae']['mean'])} | {fmt(c['1.0']['nae']['mean'])} | {fmt(c['1.0']['sign']['mean'])} |")
        L += ['', '| method (pattern definition) | ρ α=0.001 | ρ α=1 | NAE α=1 |', '|---|---|---|---|']
        for k in ('RealQK', 'QKonly_M5', 'QKonly_M6'):
            c = tab[k]['qk_pat']
            L.append(f"| {k} | {fmt(c['0.001']['spearman']['mean'])} | {fmt(c['1.0']['spearman']['mean'])} | {fmt(c['1.0']['nae']['mean'])} |")
        L += ['', '| total prediction | ρ vs live α=0.001 | ρ vs live α=1 | NAE α=1 | ρ vs deletion |', '|---|---|---|---|---|']
        for k in ('RealOVQK', 'M5_QK', 'M6_QK', 'M5_QK_LN_GELU', 'M6_QK_LN_GELU'):
            c = tab[k]
            L.append(f"| {k} | {fmt(c['live']['0.001']['spearman']['mean'])} | {fmt(c['live']['1.0']['spearman']['mean'])} | "
                     f"{fmt(c['live']['1.0']['nae']['mean'])} | {fmt(c['deletion']['-']['spearman']['mean'])} |")
        mg = S['magnitudes'][root]
        L += ['', '| magnitude | QK share [95% CI] | median QK/OV |', '|---|---|---|']
        for k, v in mg['predicted'].items():
            L.append(f"| predicted {k} | {ci(v['qk_share'])} | {_q(v['qk_ov_ratio'])} |")
        for a, v in mg['real'].items():
            L.append(f"| real, α={float(a):g} | {ci(v['qk_share'])} | {_q(v['qk_ov_ratio'])} |")
        L += ['', '| paired difference (a − b), mean per-row [95% CI] | ρ α=0.001 | ρ α=1 | NAE α=1 |', '|---|---|---|---|']
        for k, v in S['exp2_paired'][root].items():
            a_ = k.split(' - ')[0]
            d = 'qk_pin' if a_.startswith('QKonly_') or a_ == 'RealQK' else 'live'
            L.append(f"| {k} ({d}) | {ci(v.get(f'{d}|0.001|spearman'))} | {ci(v.get(f'{d}|1.0|spearman'))} | {ci(v.get(f'{d}|1.0|nae'))} |")
        L += ['', '| gap closed by restoring (share of the M→Real distance) | point [95% CI] |', '|---|---|']
        for k, v in S['gap_closed'].get(root, {}).items():
            L.append(f'| {k} | {gc_text(v)} |')
        L.append('')
    if S.get('small_alpha_f64'):
        L += [f"## Small-α convergence (float64, {S['small_alpha_f64_rows']} rows, mean rel. error of E/α vs the real-model scores)", '',
              '| root | quantity | ' + ' | '.join(f'α={a:g}' for a in ALPHAS_F64) + ' |', '|---|---|' + '---|' * len(ALPHAS_F64)]
        for r, v in S['small_alpha_f64'].items():
            for k in ('live', 'pin', 'qk_pin', 'qk_pat'):
                L.append(f'| {r} | {k} | ' + ' | '.join(f'{e:.2e}' for e in v[k]) + ' |')
        L.append('')
    L += comp_suff_lines(S['comp_suff'], 'Comp / Suff of the Experiment-1 and -2 methods (development rows)')
    p = S['primary']
    L += ['## Primary restore factor for Experiment 3', '', p['rule'], '', f"Candidates: " +
          ('; '.join(f"{t}: mean gap-closed {c['mean_point']:+.2f}, CI excludes 0 for both roots: {c['ci_excludes_0']}" for t, c in p['candidates'].items()) or 'none computable'),
          '', f"**Choice: {p['choice'] or 'none'}**", '']
    return '\n'.join(L)


def comp_suff_lines(tab, title):
    L = [f'## {title}', '', 'Comp higher / Suff lower is better; paired differences on the same rows.', '',
         '| method | N | Comp [95% CI] | Suff [95% CI] | ΔComp vs M6 | ΔSuff vs M6 | ΔComp vs M6+QK | ΔSuff vs M6+QK |', '|---|---|---|---|---|---|---|---|']
    for n, r in sorted(tab.items(), key=lambda kv: (kv[0].split('__')[-1], kv[0])):
        root = n.split('__')[-1]
        L.append(f"| {n} | {r['N']} | {ci(r['comp'], 4)} | {ci(r['suff'], 4)} | {ci(r.get(f'd_comp_vs_M6__{root}'), 4)} | "
                 f"{ci(r.get(f'd_suff_vs_M6__{root}'), 4)} | {ci(r.get(f'd_comp_vs_M6_QK__{root}'), 4)} | {ci(r.get(f'd_suff_vs_M6_QK__{root}'), 4)} |")
    return L + ['']


def path_markdown(S):
    L = ['# QK diagnostic: Experiment 3, path-specific SAE-error routing (development rows)', '',
         f"Rows: {S['rows']}.  E = local edge-level routing (error weight at a splice set by the projection that consumes it), "
         'G = global path-class routing (OV(γov) + QK(γqk)).  E00 = M6+QK, E11 = M5+QK by construction; QK part of E(γov, ·) = E − OV(γov).  '
         f"Exploratory block (prefix X): gates restored with the primary factor {S['primary'] or '— (none)'}.", '',
         f"Checks: E00 vs M6+QK {S['checks']['E00_vs_M6QK']:.1e}, E11 vs M5+QK {S['checks']['E11_vs_M5QK']:.1e}, without QK = OV "
         f"{S['checks']['noQK_vs_OV']:.1e}, value error {S['checks']['max_value_error']:.1e}; passed: **{S['checks']['passed']}**.", '',
         'Three separate questions: (1) mathematical correctness = the checks above + sanity; (2) mechanistic validity = agreement '
         'of the QK term with the real QK effects below; (3) attribution effectiveness = Comp / Suff.  (3) alone does not show '
         'that the QK distortion is resolved.', '']
    for root in ROOTS:
        R = S['table'].get(root)
        if not R:
            continue
        tab = R['table']
        L += [f'## {root} root ({R["rows"]} rows): QK term vs real QK effect', '',
              '| QK term | ρ pin α=0.001 | ρ pin α=1 | ρ pattern α=1 | NAE pin α=1 | sign pin α=1 | QK share [95% CI] |', '|---|---|---|---|---|---|---|']
        for k in sorted(k for k in tab if k.startswith('QKonly_') or k == 'RealQK'):
            c = tab[k]
            sh = S['magnitudes'][root].get(k.replace('QKonly_', ''), {}).get('qk_share')
            L.append(f"| {k} | {fmt(c['qk_pin']['0.001']['spearman']['mean'])} | {fmt(c['qk_pin']['1.0']['spearman']['mean'])} | "
                     f"{fmt(c['qk_pat']['1.0']['spearman']['mean'])} | {fmt(c['qk_pin']['1.0']['nae']['mean'])} | {fmt(c['qk_pin']['1.0']['sign']['mean'])} | {ci(sh)} |")
        L += ['', '| paired difference (a − b) | ρ pin α=0.001 | ρ pin α=1 | NAE pin α=1 |', '|---|---|---|---|']
        for k, v in S['paired'][root].items():
            d = 'qk_pin' if k.startswith('QK') else 'live'
            L.append(f"| {k} ({d}) | {ci(v.get(f'{d}|0.001|spearman'))} | {ci(v.get(f'{d}|1.0|spearman'))} | {ci(v.get(f'{d}|1.0|nae'))} |")
        it = S['interaction'].get(root)
        if it:
            L += ['', f"Interaction E11 − E10 − E01 + E00: QK ρ (α=1) {ci(it['qk_spearman_alpha1'])}; Comp {ci(it.get('comp'), 4)}; Suff {ci(it.get('suff'), 4)}.", '']
    L += comp_suff_lines(S['comp_suff'], 'Comp / Suff, Experiment 3 (development rows)')
    return '\n'.join(L)


# ====================================================================================
# figures and report
# ====================================================================================
SERIES = ['#2a78d6', '#eb6834', '#1baf7a']      # categorical slots 1-3 (validated all-pairs, light mode)
SURFACE, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'


def make_figures(S, rep):
    if not S:
        return {}
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return {'note': 'matplotlib not available: no figures'}
    figs = {}

    def style(ax, title, xlabel, ylabel, logx=True, logy=False):
        ax.set_facecolor(SURFACE)
        ax.set_title(title, color=INK, fontsize=10, loc='left')
        ax.set_xlabel(xlabel, color=INK2, fontsize=9); ax.set_ylabel(ylabel, color=INK2, fontsize=9)
        if logx:
            ax.set_xscale('log')
        if logy:
            ax.set_yscale('log')
        ax.grid(True, color=GRID, linewidth=.6)
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8)

    def line(ax, x, y, k, label):
        x2 = [a for a, b in zip(x, y) if b is not None]
        y2 = [b for b in y if b is not None]
        if not y2:
            return
        ax.plot(x2, y2, color=SERIES[k], linewidth=1.5, marker='o', markersize=5, label=label)
        ax.annotate(label, (x2[-1], y2[-1]), xytext=(4, 0), textcoords='offset points', color=INK2, fontsize=8, va='center')

    for metric, ylab in (('spearman', 'mean per-row Spearman'), ('nae', 'mean normalised abs. error')):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), facecolor=SURFACE)
        for ax, root in zip(axes, ROOTS):
            R = S['exp2'].get(root)
            if not R or 'RealQK' not in R['table']:
                continue
            for k, (name, lab) in enumerate((('RealQK', 'Real-QK'), ('QKonly_M5', 'M5-QK'), ('QKonly_M6', 'M6-QK'))):
                line(ax, ALPHAS, [R['table'][name]['qk_pin'][str(a)][metric]['mean'] for a in ALPHAS], k, lab)
            style(ax, f'{root} root: QK term vs real QK effect (pinned)', 'perturbation magnitude α', ylab, logy=metric == 'nae')
            ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
        fig.tight_layout()
        p = rep / f'qk_error_vs_alpha_{metric}.png'
        fig.savefig(p, dpi=150, facecolor=SURFACE); plt.close(fig)
        figs[f'qk_vs_alpha_{metric}'] = p.name
    if S.get('small_alpha_f64'):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), facecolor=SURFACE)
        for ax, root in zip(axes, ROOTS):
            v = S['small_alpha_f64'].get(root)
            if not v:
                continue
            for k, (q, lab) in enumerate((('qk_pin', 'QK, pinned def.'), ('qk_pat', 'QK, pattern def.'), ('live', 'total'))):
                line(ax, ALPHAS_F64, v[q], k, lab)
            style(ax, f'{root} root: E/α vs real-model score (float64)', 'α', 'relative error', logy=True)
            ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
        fig.tight_layout()
        p = rep / 'small_alpha_convergence.png'
        fig.savefig(p, dpi=150, facecolor=SURFACE); plt.close(fig)
        figs['small_alpha'] = p.name
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), facecolor=SURFACE)
    for ax, root in zip(axes, ROOTS):
        R = S['exp1'].get(root)
        if not R:
            continue
        pa = R['per_alpha']
        for k, name in enumerate(('RealIG', 'IFull', 'IFP')):
            line(ax, pa[name]['alphas'], pa[name]['abs_integrand_mean'], k, name)
        style(ax, f'{root} root: |Σ g(α)·(x−b)| along the path (zero baseline)', 'α', 'mean |integrand|', logx=False, logy=True)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.tight_layout()
    p = rep / 'exp1_integrand.png'
    fig.savefig(p, dpi=150, facecolor=SURFACE); plt.close(fig)
    figs['exp1_integrand'] = p.name
    return figs


def report_markdown(parts, js, figs):
    L = ['# QK diagnostic report (SST-2 validation development rows)', '',
         'Sections: 1 methods and code, 2 correctness checks, 3 IFP completeness, 4 Real-QK vs M5-QK vs M6-QK, 5 QK error vs '
         'perturbation magnitude, 6 LN / GELU / tanh ablations, 7 path-specific error routing, 8 Comp / Suff, 9-11 hypotheses, '
         'evidence and next step.  Sections 9-11 are written after the numbers are reviewed; the pre-specified readings are '
         'computed below and are not interpretations.', '',
         '## 1. Methods actually implemented', '',
         '- Restorable gates (stop-gradient, forward value unchanged): `sfc_alti/gate_restoration.py: chain_root, attention_block, mlp_block, margin_head`.',
         '- Real-OV (attention probabilities detached) / Real-OV+QK: `gate_restoration.py: real_root`; Real-QK = difference.',
         '- Finite perturbations x_i + α(b_i − x_i), b = 0; E_live, E_pin (patterns pinned to the clean pattern), E_pat (clean input, '
         'perturbed patterns), deletion: `gate_restoration.py: perturbation_effects, deletion_effects`.',
         '- E (local edge-level routing, dual-copy chain): `sfc_alti/path_error_routing.py: routed_root`; G (global path class) = '
         'OV(γov) + QK(γqk): `path_error_routing.py: global_scores`.',
         '- Metrics with guarded denominators: `gate_restoration.py: agreement`; gap-closed ratios: `run_qk_diagnostic.py: gap_closed`.', '']
    for k, title in (('audit', '0. Audit'), ('sanity', '2. Correctness checks'), ('diagnostics', '3-6. Experiments 1 and 2'), ('path_error', '7. Experiment 3')):
        if parts.get(k):
            L += ['---', '', f'## {title}', '', parts[k].replace('\n# ', '\n### ').lstrip('# '), '']
    if figs:
        L += ['## Figures', ''] + [f'![{k}]({v})' for k, v in figs.items() if k != 'note'] + ([figs['note']] if 'note' in figs else []) + ['']
    L += ['## 9-11. Hypotheses, strength of evidence, next step', '', '(to be written after review of the numbers above)', '']
    return '\n'.join(L)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--sae-set', default='topk_k64_x16')
    p.add_argument('--pipeline-run', default='v1')
    p.add_argument('--stage-a-run', default='v1')
    p.add_argument('--qk-run', default='qk_path_v1', help='token_sources run of the QK path (read only)')
    p.add_argument('--dev-source-rows', default='v1', help='token_sources run with the development rows (rows.json)')
    p.add_argument('--run-id', default='qk_diag_v1')
    p.add_argument('--stage', choices=STAGES, required=True)
    p.add_argument('--rows', type=int, default=128)
    p.add_argument('--sanity-rows', type=int, default=10)
    p.add_argument('--deep-rows', type=int, default=3, help='sanity: rows with the model-level checks')
    p.add_argument('--fd-rows', type=int, default=2, help='sanity: rows with float64 finite differences')
    p.add_argument('--f64-rows', type=int, default=16, help='diagnostics: rows with the float64 small-alpha block')
    p.add_argument('--alpha-chunk', type=int, default=32)
    p.add_argument('--exactness-tolerance', type=float, default=1e-3)
    p.add_argument('--device', default='auto')
    args = p.parse_args()
    runner = Runner(args, load=args.stage not in ('report', 'audit'))
    if args.stage == 'audit':
        try:
            runner.id_hash = canonical_hash(read_json(runner.out / 'identity.json'))
        except FileNotFoundError:
            runner.id_hash = None
    if args.stage not in ('report', 'audit'):
        import fcntl
        lock = open(runner.out / '.writer.lock', 'a+')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit(f'another process is already writing {runner.out}; wait for it or stop it first')
    status_path = runner.out / 'status.json'
    status = read_json(status_path) if status_path.exists() else {}
    began = time.time()
    status[args.stage] = {'state': 'running', 'started_unix': began, 'code_sha256': {c: wf.file_hash(ROOT / c) for c in CODE}}
    write_json(status_path, status)
    say(f'===== stage {args.stage} =====')
    try:
        getattr(runner, f'stage_{args.stage}')()
    except BaseException as exc:
        status[args.stage].update(state='failed', error=f'{type(exc).__name__}: {exc}', seconds=time.time() - began)
        write_json(status_path, status)
        write_json(runner.out / 'logs' / f'failure_{args.stage}_{int(began)}.json', dict(stage=args.stage, traceback=traceback.format_exc()))
        raise
    status[args.stage].update(state='complete', seconds=time.time() - began)
    write_json(status_path, status)


if __name__ == '__main__':
    main()
