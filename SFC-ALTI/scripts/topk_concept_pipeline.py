#!/usr/bin/env python3
"""TopK-SAE concept pipeline: quality -> candidates -> causal selection -> layer screening
(faithfulness / completeness) -> independent confirmation -> causal weights -> Concept IG ->
Comp/Suff with the ALTI paper's official evaluator.

Every scientific step calls the EXISTING implementation; this file only wires inputs:

  quality    complete.json of every TopK layer (evaluate_sae: VE, CLS VE, L0, splice agreement, CE)
  screen     per layer, as scripts/sae_layer_screening._prepare + _summarize:
             causal_feature_selection.discover_features (discovery split, candidate universe)
             -> validate_candidates restricted to CLS nodes (causal_validation split, real ablations)
             -> select_feature_sets (Top-K, random, activation-matched)
             -> bert_figure3_validation.make_reference (validation split, position/role means)
             -> sfc_concept_ig_workflow.stage_a on the concept-development rows
                (official SFC run_with_ablations, Figure-3 faithfulness / completeness, paired controls, folds)
             -> Pareto table + retained layers (every Stage-A gate passed)
  confirm    stage_a with the frozen Layer-11 selection on an independent, label-balanced
             confirmation set (never used before)
  weights    sfc_concept_ig_workflow.stage_weights (class-conditional secant fit from the real
             CLS ablations of the causal-validation split; CLS architecture checks)
  preflight  sfc_concept_ig_workflow.stage_preflight (Concept IG numerics, official evaluator regression)
  formal     sfc_concept_ig_workflow.formal_run on the official GLUE SST-2 test first 1000
             (same rows as the existing ALTI baseline); Comp/Suff through the upstream ALTI
             evaluator (transformer-contributions aupc, bins 0/.01/.05/.1/.2/.5)
  report     sfc_concept_ig_workflow.collect_comparison vs Original ALTI (paired bootstrap CIs)

ALTI scores are SAE-independent: the existing Original-ALTI attributions/metrics of the same
1000 rows are reused (official_protocol/first_1000_test/all), as the existing workflow does.

Concept IG readout.  A TopK encoder is discontinuous where a feature enters / leaves the top k,
which IG (a path integral of gradients) cannot capture.  By default the IG target reads the
continuous encoder response ReLU(W_enc(x - b_dec) + b_enc) of the selected concept features
(``--ig-readout preact``); selection, ablations, weights and node validation use the real TopK
SAE.  ``--ig-readout topk`` uses the TopK code itself (completeness may then fail).

Outputs: results/bert_topk/bert_sst2/<sae-set>/concept_pipeline/<run-id>/
Run from the workspace root, e.g.:
    python SFC-ALTI/scripts/topk_concept_pipeline.py --sae-set topk_k32_x16 --run-id v1 --stage screen
"""
import argparse
import copy
import gc
import hashlib
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sfc_concept_ig_workflow as wf          # noqa: E402  (sets offline env, imports torch/figure3/official evaluator)
import bert_figure3_validation as figure3     # noqa: E402
import torch                                  # noqa: E402
from sfc_alti.io_utils import read_json, write_json, canonical_hash   # noqa: E402
from sfc_alti.model_loader import load_model  # noqa: E402
from sfc_alti.data_loader import text_hash    # noqa: E402
from sfc_alti import causal_feature_selection as selection            # noqa: E402
from sfc_alti.concept_integrated_gradients import ConceptIG, NUMERICS  # noqa: E402
from sfc_alti.topk_sae import load_any_sae, sae_set_root, completion_path, ARCH   # noqa: E402

BASE = ROOT / 'results' / 'bert' / 'bert_sst2'
STAGE_A_RULES = dict(overall_f_min=.8, class_f_min=.7, prediction_agreement_min=.85, class_agreement_min=.8,
                     max_output_class_fraction_shift=.15, min_class_samples=40, min_fold_f=.7,
                     both_control_completeness_difference_ci_upper_below_zero=True)
STAGES = ['quality', 'screen', 'confirm', 'weights', 'preflight', 'formal', 'report']
CODE = ['scripts/topk_concept_pipeline.py', 'scripts/sfc_concept_ig_workflow.py', 'scripts/bert_figure3_validation.py',
        'scripts/official_comp_suff.py', 'sfc_alti/causal_feature_selection.py', 'sfc_alti/feature_ablation.py',
        'sfc_alti/concept_integrated_gradients.py', 'sfc_alti/evaluate_sae.py', 'sfc_alti/topk_sae.py']
wf.reuse_development_phase = lambda *a, **k: False      # never copy gates from other runs


class LayerEligibilityFailure(RuntimeError):
    pass


class PreActivationReadout(torch.nn.Module):
    """Continuous concept response for IG: ReLU encoder pre-activation of a TopK SAE."""
    def __init__(self, sae):
        super().__init__()
        self.sae = sae

    def encode(self, x):
        return self.sae.pre_activation(x)


def say(x):
    print(time.strftime('%H:%M:%S ') + str(x), flush=True)


def pareto_layers(rows):
    usable = [r for r in rows if r.get('faithfulness') is not None and r.get('completeness') is not None]
    return sorted(r['layer'] for r in usable if not any(
        s['faithfulness'] >= r['faithfulness'] and s['completeness'] <= r['completeness']
        and (s['faithfulness'] > r['faithfulness'] or s['completeness'] < r['completeness']) for s in usable))


class Pipeline:
    def __init__(self, args):
        self.args = args
        manifest = read_json(BASE / 'manifest.json')
        cfg = dict(manifest['config'])
        cfg['activation_floor'] = float(cfg['activation_floor'])
        cfg['revision'] = manifest['model']['resolved_revision']
        cfg['device'] = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
        cfg.update(selected_features_per_layer=args.top_k, candidate_universe_size=args.candidates)
        self.cfg = cfg
        self.model, self.tokenizer, self.metadata = load_model(cfg)
        if self.metadata['model_fingerprint'] != manifest['model']['model_fingerprint']:
            raise ValueError('Frozen classifier differs from the manifest')
        self.set_dir = sae_set_root(BASE, args.sae_set)
        self.completions = {}
        for l in range(12):
            p = completion_path(BASE, cfg, l, args.sae_set)
            if p.exists():
                c = read_json(p)
                if c['layer'] != l or c['hook'] != 'attention.output.LayerNorm':
                    raise ValueError(f'SAE mapping mismatch at layer {l}')
                self.completions[l] = c
        self.parts = read_json(BASE / 'data_partitions.json')
        self.out = self.set_dir / 'concept_pipeline' / args.run_id
        self.out.mkdir(parents=True, exist_ok=True)
        self.rows = self.build_rows()
        identity = dict(sae_set=args.sae_set, top_k=args.top_k, candidates=args.candidates, dev_samples=args.dev_samples,
                        confirmation_samples=args.confirmation_samples, reference_samples=args.reference_samples,
                        ig_readout=args.ig_readout, ig_steps=args.ig_steps, ig_max_steps=args.ig_max_steps,
                        node_gate=args.node_gate, model=self.metadata['model_fingerprint'],
                        sae_hashes={str(l): c['checkpoint_sha256'] for l, c in self.completions.items()},
                        partitions_sha256=wf.file_hash(BASE / 'data_partitions.json'),
                        rows={k: canonical_hash([r['text_hash'] for r in v]) for k, v in self.rows.items()},
                        stage_a_rules=STAGE_A_RULES, ablation_reference=cfg['ablation_reference'])
        path = self.out / 'identity.json'
        if path.exists() and read_json(path) != identity:
            raise SystemExit(f'{path} differs (SAE set, data or method settings changed): use a new --run-id')
        write_json(path, identity)
        self.identity = identity
        for name in ('dev', 'confirmation'):
            p = self.out / f'{name}_samples.json'
            if p.exists() and read_json(p) != self.rows[name]:
                raise SystemExit(f'frozen {name} rows changed')
            write_json(p, self.rows[name])

    # ------------------------------------------------------------------ data roles
    def build_rows(self):
        from datasets import Dataset
        a, tok, L = self.args, self.tokenizer, self.cfg['max_length']
        fits = lambda t: len(tok(t)['input_ids']) <= L
        reference = [r for r in self.parts['validation'] if fits(r['text'])][:a.reference_samples]
        cache = ROOT / 'cache' / 'datasets' / 'glue' / 'sst2'
        val = Dataset.from_file(str(next(cache.rglob('glue-validation.arrow'))))
        test = Dataset.from_file(str(next(cache.rglob('glue-test.arrow'))))
        # Development rows: exactly the existing Concept-IG Context rule (unused GLUE validation rows).
        excluded = {r['text_hash'] for rows in self.parts.values() for r in rows}
        excluded.update(text_hash(r['sentence']) for r in test)
        eligible, seen = [], set()
        for i, row in enumerate(val):
            h = text_hash(row['sentence'])
            if h in excluded or h in seen or not fits(row['sentence']):
                continue
            seen.add(h)
            eligible.append((i, row['sentence'], int(row['label']), h))
        dev = [dict(sample_id=f'sst2:concept_dev:{i}', original_index=i, text=t, text_hash=h, role='validation',
                    source='glue:sst2:validation') for i, t, _, h in eligible[:a.dev_samples]]
        if len(dev) < a.dev_samples:
            raise RuntimeError(f'only {len(dev)} development rows')
        # Independent confirmation: the remaining unused rows, label-balanced, salted-hash order
        # (scripts/sae_concept_workflow.prepare_confirmation rule); frozen before any outcome.
        rest = sorted(eligible[a.dev_samples:], key=lambda e: hashlib.sha256(f'42:confirmation:sst2:{e[0]}:{e[3]}'.encode()).hexdigest())
        half, counts, confirmation = a.confirmation_samples // 2, {0: 0, 1: 0}, []
        for i, t, lab, h in rest:
            if lab in counts and counts[lab] < half:
                counts[lab] += 1
                confirmation.append(dict(sample_id=f'sst2:confirmation:{i}', original_index=i, text=t, label=lab, text_hash=h,
                                         role='confirmation', source='glue:sst2:validation'))
        if min(counts.values()) < half:
            raise RuntimeError(f'not enough unused balanced confirmation rows: {counts}')
        formal = []
        for i in range(1000):
            s = test[i]['sentence']
            if fits(s):
                formal.append(dict(sample_id=f'sst2:official_test:{i}', original_index=i, text=s, text_hash=text_hash(s),
                                   role='test', source='glue:sst2:test'))
        old = read_json(wf.OLD / 'sample_alignment.json')
        if [r['sample_id'] for r in formal] != [r['sample_id'] for r in old['included']]:
            raise ValueError('formal rows differ from the existing ALTI baseline alignment')
        dis = {r['text_hash'] for r in dev} & {r['text_hash'] for r in confirmation}
        if dis:
            raise ValueError('development and confirmation overlap')
        return dict(reference=reference, discovery=self.parts['discovery'], causal_validation=self.parts['causal_validation'],
                    dev=dev, confirmation=confirmation, test=formal)

    # ------------------------------------------------------------------ helpers
    def sae(self, layer):
        if layer not in self.completions:
            raise FileNotFoundError(f'no SAE for layer {layer} in {self.set_dir}: train it first')
        return load_any_sae(self.completions[layer], self.metadata, self.cfg['device'])

    def native_again(self, ctx=None):
        self.model, self.tokenizer, md = load_model(self.cfg)
        if md['model_fingerprint'] != self.metadata['model_fingerprint']:
            raise ValueError('classifier changed')
        if ctx is not None:
            ctx.model, ctx.tokenizer = self.model, self.tokenizer

    def scope(self, layer):
        return self.out / 'layers' / f'layer_{layer:02d}'

    def validation_ctx(self, layers, out, rows):
        """Context object exactly as sae_layer_screening._context builds it."""
        out.mkdir(parents=True, exist_ok=True)
        saes = {l: self.sae(l) for l in layers}
        ref_path = out / 'reference.pt'
        sets = {m: {} for m in ('selected', 'random', 'activation_matched', 'all')}
        values = {'layers': {}}
        for l in layers:
            ref = torch.load(self.scope(l) / 'reference.pt', map_location='cpu', weights_only=True)
            values['layers'][l] = ref['layers'][l]
            values['counts'] = ref['counts']
            saved = read_json(self.scope(l) / 'causal_selection.json')['feature_sets']
            for m in sets:
                sets[m][str(l)] = saved[m][str(l)]
        if not ref_path.exists():
            torch.save(values, ref_path.with_suffix('.pt.tmp')); ref_path.with_suffix('.pt.tmp').replace(ref_path)
        numerics = {**NUMERICS, 'steps': self.args.ig_steps, 'max_steps': self.args.ig_max_steps,
                    'internal_batch_size': self.args.ig_internal_batch_size}
        config = dict(model='bert_sst2', layer=11, position=0, stageA_gate=STAGE_A_RULES, node_gate_policy=self.args.node_gate,
                      validation_layers=layers, numerics=numerics, sae_set=self.args.sae_set,
                      selected=sets['selected'].get('11'), matched=sets['activation_matched'].get('11'),
                      formal_consider_first=1000, seed=42, bootstrap_repetitions=1000, ig_readout=self.args.ig_readout)
        ctx = SimpleNamespace(model=self.model, tokenizer=self.tokenizer, cfg=self.cfg, saes=saes, validation_layers=layers,
                              validation_batch_size=self.args.validation_batch_size, reference_path=ref_path, dev=rows,
                              sets=sets, out=out, config=config, numerics=numerics,
                              official=figure3.official_functions(Path(self.cfg['sfc_root'])))
        ctx.native_again = lambda: self.native_again(ctx)
        ctx.validation_progress = lambda n, total: None
        return ctx

    def ig_ctx(self):
        if not (self.scope(11) / 'causal_selection.json').exists():
            raise FileNotFoundError('Layer 11 has not been screened (run --stage screen including layer 11)')
        out = self.out / 'concept_ig'
        ctx = self.validation_ctx([11], out, self.rows['confirmation'])
        ctx.sae = ctx.saes[11]
        ctx.selected = ctx.sets['selected']['11']; ctx.matched = ctx.sets['activation_matched']['11']
        if len(ctx.selected) != self.args.top_k or len(ctx.matched) != self.args.top_k:
            raise ValueError('Layer 11 selection does not have K selected and K matched features')
        ctx.selection_path = self.scope(11) / 'causal_selection.json'
        ctx.parts = {'causal_validation': self.parts['causal_validation']}
        ctx.identity = dict(self.identity, selection_sha256=wf.file_hash(ctx.selection_path),
                            reference_sha256=wf.file_hash(ctx.reference_path),
                            node_validation_rows='independent confirmation set', dev_hashes=[r['text_hash'] for r in ctx.dev],
                            sources={p: wf.file_hash(ROOT / p) for p in CODE})
        ctx.key = canonical_hash({k: v for k, v in ctx.identity.items() if k != 'sources'})[:16]
        ctx.metadata = self.metadata
        ctx.test = self.rows['test'][:self.args.formal_limit] if self.args.formal_limit else self.rows['test']
        ctx.old_alignment = read_json(wf.OLD / 'sample_alignment.json')
        ctx.baseline_methods = ('original_alti',)      # old-SAE ALTI variants are not comparable baselines
        readout = (lambda s: PreActivationReadout(s)) if (self.args.ig_readout == 'preact' and self.completions[11].get('arch') == ARCH) else (lambda s: s)
        ctx.engine = lambda: ConceptIG(ctx.model, ctx.tokenizer, readout(ctx.sae), ctx.selected, ctx.matched,
                                       read_json(out / 'frozen_causal_weights.json'), ctx.numerics)
        write_json(out / 'pipeline_context.json', {'identity': ctx.identity, 'key': ctx.key, 'formal_rows': len(ctx.test),
                   'ig_readout': self.args.ig_readout, 'node_validation_rows': 'confirmation', 'baseline_dir': str(wf.OLD)})
        return ctx

    # ------------------------------------------------------------------ stages
    def stage_quality(self):
        rows = []
        for l in range(12):
            c = self.completions.get(l)
            if c is None:
                rows.append(dict.fromkeys(['layer', 'present', 'arch', 'k', 'dict_size', 've', 'cls_ve', 'l0', 'alive_features',
                                           'prediction_agreement', 'ce_change', 'acceptance_passed', 'failed_gates']) | {'layer': l, 'present': False})
                continue
            q = c['quality']
            rows.append({'layer': l, 'present': True, 'arch': c.get('arch', 'relu_l1'), 'k': c.get('k'), 'dict_size': c.get('dict_size'),
                         've': q['reconstruction']['variance_explained'], 'cls_ve': q['cls_reconstruction']['variance_explained'],
                         'l0': q['l0'], 'alive_features': q['alive_features'], 'prediction_agreement': q['prediction_agreement'],
                         'ce_change': q.get('ce_change'), 'acceptance_passed': c.get('acceptance_passed'),
                         'failed_gates': [k for k, v in (c.get('acceptance_gates') or {}).items() if not v]})
        wf.csv_write(self.out / 'quality' / 'sae_quality_table.csv', rows)
        missing = [r['layer'] for r in rows if not r['present']]
        failed = [r['layer'] for r in rows if r['present'] and not r['acceptance_passed']]
        write_json(self.out / 'quality' / 'quality_gate.json', {'missing_layers': missing, 'failed_layers': failed,
                   'passed': not missing and not failed, 'rows': rows})
        for r in rows:
            say(f"L{r['layer']:02d} " + ('MISSING' if not r['present'] else
                f"VE {r['ve']:.4f} CLS-VE {r['cls_ve']:.4f} L0 {r['l0']:.1f} agree {r['prediction_agreement']:.3f} "
                f"dCE {r['ce_change']:+.4f} {'PASS' if r['acceptance_passed'] else 'FAIL ' + str(r['failed_gates'])}"))
        if missing:
            raise FileNotFoundError(f'TopK SAEs missing for layers {missing}')
        if failed and self.args.require_quality:
            raise RuntimeError(f'quality gates failed for layers {failed} (--require-quality)')

    def prepare_layer(self, layer):
        """sae_layer_screening._prepare (non-reuse branch), TopK SAE of this set."""
        scope = self.scope(layer); scope.mkdir(parents=True, exist_ok=True)
        sel_path = scope / 'causal_selection.json'
        if sel_path.exists() and (scope / 'reference.pt').exists():
            say(f'L{layer}: selection and reference exist, reused'); return
        sae = self.sae(layer)
        disc_path = scope / 'candidate_discovery.json'
        tick = lambda what: (lambda l, n, total: say(f'L{l} {what} {n}/{total}') if n % 32 == 0 or n == total else None)
        if not disc_path.exists():
            discovery = selection.discover_features(self.model, self.tokenizer, {layer: sae}, self.rows['discovery'], self.cfg,
                                                    record_nodes=False, progress=tick('candidate discovery'))
            write_json(disc_path, discovery)
        discovery = read_json(disc_path)
        if not sel_path.exists():
            original = selection.active_nodes
            selection.active_nodes = lambda features, universe, cfg, mean_reference=None: [
                n for n in original(features, universe, cfg, mean_reference) if n[0] == 0]
            try:
                result = selection.validate_candidates(self.model, self.tokenizer, {layer: sae}, self.rows['causal_validation'],
                                                       discovery, self.cfg, progress=tick('CLS causal ablation'),
                                                       cache_dir=scope / 'causal_batches')
            except ValueError as exc:            # select_feature_sets: too few alive features for equal-size controls
                if 'Not enough' in str(exc):
                    raise LayerEligibilityFailure(f'Layer {layer}: {exc}') from exc
                raise
            finally:
                selection.active_nodes = original
            for m in ('selected', 'random', 'activation_matched'):
                if len(result['feature_sets'][m][str(layer)]) != self.args.top_k:
                    raise LayerEligibilityFailure(f'Layer {layer}: fewer than K={self.args.top_k} eligible features for {m}; K is not reduced')
            result.update(target_model_fingerprint=self.metadata['model_fingerprint'],
                          source_sae_checkpoint_sha256=self.completions[layer]['checkpoint_sha256'], sae_set=self.args.sae_set,
                          intervention_position_scope=f'Layer{layer}/CLS single-node selection')
            write_json(sel_path, result)          # indent=2: fit_frozen_weights streams node_effects from this layout
            wf.csv_write(scope / 'feature_effects.csv', result['feature_effects'])
        if not (scope / 'reference.pt').exists():
            ref = figure3.make_reference(self.model, self.tokenizer, {layer: sae}, self.rows['reference'], self.cfg, 4)
            torch.save(ref, scope / 'reference.pt.tmp'); (scope / 'reference.pt.tmp').replace(scope / 'reference.pt')
        del sae
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    def summarize_layers(self, layers, complete):
        import csv
        rows, gates = [], {}
        for l in layers:
            gate = read_json(self.scope(l) / 'analysis' / 'stage_a_gate.json') if (self.scope(l) / 'analysis' / 'stage_a_gate.json').exists() else None
            if not gate:
                continue
            gates[str(l)] = gate
            table = self.scope(l) / 'analysis' / (('layer11' if l == 11 else f'layer{l:02d}') + '_validation.csv')
            if table.exists():
                with table.open() as f:
                    rows += [{'layer': l, 'gate_passed': gate['passed'], **r} for r in csv.DictReader(f)]
        wf.csv_write(self.out / 'layer_faithfulness_completeness.csv', rows)
        fnum = lambda v: float(v) if v not in (None, '') else None
        primary = [{'layer': r['layer'], 'faithfulness': fnum(r['faithfulness']), 'completeness': fnum(r['completeness'])}
                   for r in rows if r['method'] == 'selected' and r['error_mode'] == 'default' and r['group'] == 'overall']
        decision = {'complete': complete, 'selected_layers': sorted(int(l) for l, g in gates.items() if g['passed']) if complete else [],
                    'screened_layers': sorted(map(int, gates)), 'requested_layers': layers, 'pareto_layers': pareto_layers(primary),
                    'primary_table': primary, 'gates': gates, 'rules': STAGE_A_RULES,
                    'selection_rule': 'retain every layer passing all unchanged Stage-A gates (overall/class F, retention, folds, paired completeness controls)',
                    'faithfulness': '(m(C)-m(empty))/(m(M)-m(empty)), higher is better',
                    'completeness': '(m(M\\C)-m(empty))/(m(M)-m(empty)), lower is better',
                    'population': f'concept development rows (n={len(self.rows["dev"])})',
                    'concept_ig_layer': 11, 'concept_ig_layer_retained': 11 in [int(l) for l, g in gates.items() if g['passed']]}
        write_json(self.out / 'selected_layers.json', decision)
        return decision

    def stage_screen(self):
        layers = self.args.layers
        for layer in layers:
            say(f'===== screening layer {layer}')
            try:
                self.prepare_layer(layer)
            except LayerEligibilityFailure as exc:
                write_json(self.scope(layer) / 'analysis' / 'stage_a_gate.json', {'passed': False, 'reasons': [str(exc)], 'samples': 0,
                           'rules': STAGE_A_RULES, 'eligible_feature_budget_failed': True})
                say(str(exc)); self.summarize_layers(layers, False); continue
            ctx = self.validation_ctx([layer], self.scope(layer) / 'analysis', self.rows['dev'])
            ctx.config['node_gate_policy'] = 'record_only'          # screening records every layer
            try:
                wf.stage_a(ctx)
            except wf.GateFailure as exc:
                if not (ctx.out / 'stage_a_gate.json').exists():
                    write_json(ctx.out / 'stage_a_gate.json', {'passed': False, 'reasons': [str(exc)], 'samples': 0, 'rules': STAGE_A_RULES})
                say(f'L{layer}: {exc}')
            del ctx; gc.collect()
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            d = self.summarize_layers(layers, False)
            row = next((r for r in d['primary_table'] if r['layer'] == layer), {})
            say(f"L{layer}: F={row.get('faithfulness')} C={row.get('completeness')} gate={d['gates'].get(str(layer), {}).get('passed')}")
        decision = self.summarize_layers(layers, True)
        if self.args.joint and len(decision['selected_layers']) > 1:
            ctx = self.validation_ctx(decision['selected_layers'], self.out / 'retained_layers_joint' / 'analysis', self.rows['dev'])
            ctx.config['node_gate_policy'] = 'record_only'
            wf.stage_a(ctx)
            decision['joint_gate'] = read_json(ctx.out / 'stage_a_gate.json')
            write_json(self.out / 'selected_layers.json', decision)
        say(f"SCREENING COMPLETE: retained layers {decision['selected_layers']}, Pareto {decision['pareto_layers']}, "
            f"Layer 11 retained: {decision['concept_ig_layer_retained']}")

    def stage_confirm(self):
        ctx = self.ig_ctx()
        wf.stage_a(ctx)
        gate = read_json(ctx.out / 'stage_a_gate.json')
        say(f"CONFIRMATION (n={len(ctx.dev)}): passed={gate['passed']} reasons={gate['reasons']}")

    def stage_weights(self):
        wf.stage_weights(self.ig_ctx())

    def stage_preflight(self):
        wf.stage_preflight(self.ig_ctx())

    def stage_formal(self):
        wf.formal_run(self.ig_ctx(), self.args.formal_phase)

    def stage_report(self):
        ctx = self.ig_ctx()
        summary = wf.collect_comparison(ctx)
        try:
            wf.figures(ctx, summary)
        except Exception as exc:          # figures are cosmetic
            say(f'figures skipped: {exc!r}')
        if not summary:
            say('no formal results yet'); return
        f = lambda v: '—' if v is None else f'{v:.4f}'
        lines = ['# Comp / Suff (official ALTI evaluator, GLUE SST-2 test first 1000)', '',
                 f"SAE set `{self.args.sae_set}`, run `{self.args.run_id}`, N = {summary['N']} / {summary['expected_N']}; "
                 'Comp higher is better, Suff lower is better; 95% paired bootstrap CI.', '',
                 '| method | Comp | Comp CI | Suff | Suff CI | ΔComp vs ALTI (CI) | ΔSuff vs ALTI (CI) |', '|---|---|---|---|---|---|---|']
        for r in summary['methods']:
            lines.append(f"| {r['method']} | {f(r['comp'])} | [{f(r['comp_ci_low'])}, {f(r['comp_ci_high'])}] | {f(r['suff'])} | "
                         f"[{f(r['suff_ci_low'])}, {f(r['suff_ci_high'])}] | {f(r.get('delta_comp_vs_alti'))} "
                         f"[{f(r.get('delta_comp_vs_alti_ci_low'))}, {f(r.get('delta_comp_vs_alti_ci_high'))}] | "
                         f"{f(r.get('delta_suff_vs_alti'))} [{f(r.get('delta_suff_vs_alti_ci_low'))}, {f(r.get('delta_suff_vs_alti_ci_high'))}] |")
        gates = {n: (read_json(ctx.out / p).get('passed') if (ctx.out / p).exists() else None)
                 for n, p in [('confirmation (Stage A)', 'stage_a_gate.json'), ('weights (Stage B)', 'stage_b_gate.json'),
                              ('IG / protocol preflight', 'preflight_gate.json')]}
        lines += ['', 'Gates: ' + ', '.join(f'{k}: {v}' for k, v in gates.items()),
                  f"IG max |completeness delta| {summary['ig_max_abs_delta']:.2e}; all-zero attributions {summary['ig_all_zero_count']}"]
        (self.out / 'comparison.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        print('\n'.join(lines), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--sae-set', required=True, help='e.g. topk_k32_x16 (under results/bert_topk/bert_sst2/)')
    p.add_argument('--run-id', required=True)
    p.add_argument('--stage', choices=STAGES + ['all'], required=True)
    p.add_argument('--layers', type=int, nargs='+', default=list(range(12)), help='layers to screen (must include 11 for Concept IG)')
    p.add_argument('--joint', action='store_true', help='also validate all retained layers jointly')
    p.add_argument('--top-k', type=int, default=32)
    p.add_argument('--candidates', type=int, default=256)
    p.add_argument('--dev-samples', type=int, default=256)
    p.add_argument('--confirmation-samples', type=int, default=256)
    p.add_argument('--reference-samples', type=int, default=128)
    p.add_argument('--validation-batch-size', type=int, default=8)
    p.add_argument('--node-gate', choices=['strict', 'record_only'], default='record_only',
                   help='confirmation gate: strict stops before weights/IG when it fails; record_only records and continues (exploratory)')
    p.add_argument('--ig-readout', choices=['preact', 'topk'], default='preact')
    p.add_argument('--ig-steps', type=int, default=100)
    p.add_argument('--ig-max-steps', type=int, default=6400)
    p.add_argument('--ig-internal-batch-size', type=int, default=10)
    p.add_argument('--formal-limit', type=int, default=0, help='0 = all 1000 formal rows; small values for a smoke test (cached, resumable)')
    p.add_argument('--formal-phase', choices=['both', 'attribute', 'evaluate'], default='both')
    p.add_argument('--require-quality', action='store_true', help='stop if any SAE layer fails its acceptance gates')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = p.parse_args()
    if not 200 <= args.dev_samples <= 300:
        p.error('the frozen Stage-A design needs 200-300 development rows')
    pipe = Pipeline(args)
    stages = STAGES if args.stage == 'all' else [args.stage]
    status_path = pipe.out / 'pipeline_status.json'
    status = read_json(status_path) if status_path.exists() else {}
    for stage in stages:
        began = time.time()
        status[stage] = {'state': 'running', 'started_unix': began, 'code_sha256': {c: wf.file_hash(ROOT / c) for c in CODE}}
        write_json(status_path, status)
        say(f'########## stage {stage}')
        try:
            getattr(pipe, 'stage_' + stage)()
        except Exception as exc:
            status[stage].update(state='failed', error=repr(exc), seconds=time.time() - began)
            write_json(status_path, status)
            write_json(pipe.out / 'logs' / f'failure_{stage}_{time.time_ns()}.json',
                       {'stage': stage, 'error': repr(exc), 'traceback': traceback.format_exc()})
            traceback.print_exc()
            say(f'STAGE {stage} FAILED: {exc!r}  (traceback in {pipe.out / "logs"})')
            raise SystemExit(4 if isinstance(exc, wf.GateFailure) else 1)
        status[stage].update(state='complete', seconds=time.time() - began)
        write_json(status_path, status)
        say(f'stage {stage} complete in {time.time() - began:.0f}s')


if __name__ == '__main__':
    main()
