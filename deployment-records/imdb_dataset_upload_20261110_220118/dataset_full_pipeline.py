#!/usr/bin/env python3
"""Full TopK workflow on another dataset (IMDB), step by step, resumable, with gates (Notebook 24).

    python SFC-ALTI/scripts/dataset_full_pipeline.py --dataset imdb --through step5        (steps 0-5, then stop)
    python SFC-ALTI/scripts/dataset_full_pipeline.py --dataset imdb --step step6 --confirm-step6
    python SFC-ALTI/scripts/dataset_full_pipeline.py --dataset imdb --step appendix
    python SFC-ALTI/scripts/dataset_full_pipeline.py --dataset imdb --status
    python SFC-ALTI/scripts/dataset_full_pipeline.py --dataset imdb --accept-gate step1 --note "reason"

Steps (every command is an existing, resumable SST-2 script run through scripts/dataset_adapter.py, or
one of the new dataset scripts; a re-run skips completed work):
  step0  prepare base (model, roles, evaluation rows), ALTI alignment, unit tests
  step1  TopK SAEs 12 layers (k 64, x16; step count of the SST-2 SAEs), stack quality, quality table
         gate: every layer passes the SST-2 acceptance gates (VE, CLS VE, agreement, dCE, dead)
  step2  CLS screening + Stage A per layer, independent confirmation, causal weights
         gate: Layer 11 retained, confirmation Stage A passed, Stage B passed
  step3  Concept IG preflight (numerics, linearity, official evaluator regression; method frozen)
         gate: preflight passed
  step4  v0 graphs: smoke 2 rows (frozen = real, exact additive edges, route sums, official SFC cross-check),
         32 development rows, report; adaptive feature circuit (M7) smoke
         gate: smoke tolerances (below), fo smoke passed
  step5  development check: nine methods on 64 token-development rows (sanity only); ALWAYS stops afterwards
  step6  (needs --confirm-step6) ALTI baseline M1; Concept IG M2; graph tokens M5/M6/M9; verify; M3/M4/M7/M8 +
         real effects; report (main table, H1-H4); SST-2 vs IMDB comparison
  appendix  (after step6) label-balanced rows, all nine methods recomputed

A failed gate stops the run (exit 3) and is recorded in <set>/dataset_pipeline_state.json; after review,
--accept-gate stepN records an explicit acceptance and the next run continues.  Each command waits while
another process is using the GPU (one GPU job at a time).  Temporary / cache files of the children are
kept under the workspace root (the data disk).
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]          # SFC-ALTI
WORKSPACE = ROOT.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from sfc_alti import dataset_profile as P          # noqa: E402

SAE_SET, K, EXPANSION = 'topk_k64_x16', 64, 16
PIPE_RUN, GRAPH_RUN, DEV_RUN, TEST_RUN, APPX_RUN = 'v1', 'v1', 'devcheck_v1', 'test_official_final', 'appendix_balanced_v1'
SMOKE_TOL = dict(exactness=1e-3, edge_residual=1e-3, route_violations=0, crosscheck=1e-3)
ORDER = ['step0', 'step1', 'step2', 'step3', 'step4', 'step5', 'step6', 'appendix']


def say(x):
    print(time.strftime('%Y-%m-%d %H:%M:%S ') + str(x), flush=True)


class Pipeline:
    def __init__(self, dataset):
        self.dataset = dataset
        self.base = P.base_dir(dataset, ROOT)
        self.set_dir = P.topk_root(dataset, ROOT) / SAE_SET
        self.pipe = self.set_dir / 'concept_pipeline' / PIPE_RUN
        self.graph = self.set_dir / 'circuit_graphs' / GRAPH_RUN
        self.state_path = self.set_dir / 'dataset_pipeline_state.json'
        self.py = sys.executable

    # ------------------------------------------------------------ state
    def state(self):
        return json.loads(self.state_path.read_text()) if self.state_path.exists() else {'steps': {}, 'accepted': {}}

    def save(self, st):
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_name(self.state_path.name + f'.tmp-{os.getpid()}')
        tmp.write_text(json.dumps(st, indent=2, ensure_ascii=False))
        os.replace(tmp, self.state_path)

    def mark(self, step, **kw):
        st = self.state()
        st['steps'].setdefault(step, {}).update(kw, updated=time.strftime('%Y-%m-%d %H:%M:%S'))
        self.save(st)

    # ------------------------------------------------------------ commands
    def adapter(self, tool, *a, align=False):
        return [self.py, '-u', 'SFC-ALTI/scripts/dataset_adapter.py', '--dataset', self.dataset] + (['--align-steps-with-sst2'] if align else []) + [tool, *map(str, a)]

    def script(self, name, *a):
        return [self.py, '-u', f'SFC-ALTI/scripts/{name}', *map(str, a)]

    def pipeline(self, stage, *a):
        return self.adapter('topk_concept_pipeline', '--sae-set', SAE_SET, '--run-id', PIPE_RUN, '--stage', stage, *a)

    def circuit(self, stage, *a):
        return self.adapter('run_circuit_graph', '--sae-set', SAE_SET, '--pipeline-run', PIPE_RUN, '--run-id', GRAPH_RUN, '--root', 'concept',
                            '--stage', stage, *a)

    def evalr(self, stage, run, *a):
        return self.script('run_dataset_eval.py', '--dataset', self.dataset, '--sae-set', SAE_SET, '--pipeline-run', PIPE_RUN,
                           '--run-id', run, '--stage', stage, *a)

    def test1000(self, stage, *a):
        return self.adapter('run_token_test1000', '--sae-set', SAE_SET, '--pipeline-run', PIPE_RUN, '--stage-a-run', GRAPH_RUN,
                            '--dev-source', DEV_RUN, '--dev-source-rows', DEV_RUN, '--run-id', TEST_RUN, '--stage', stage, *a)

    @staticmethod
    def gpu_busy():
        try:
            out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return []
        return [x.strip() for x in out.stdout.splitlines() if x.strip()]

    def run(self, cmd, cwd=WORKSPACE):
        waited = 0
        while self.gpu_busy():
            if waited % 600 == 0:
                say(f'GPU in use by other processes {self.gpu_busy()}: waiting (one GPU job at a time)')
            time.sleep(60); waited += 60
        env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8', OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS', '4'))
        for k, sub in (('TMPDIR', 'tmp'), ('XDG_CACHE_HOME', '.cache'), ('MPLCONFIGDIR', '.cache/matplotlib')):
            env.setdefault(k, str(WORKSPACE / sub))
            Path(env[k]).mkdir(parents=True, exist_ok=True)
        say('$ ' + ' '.join(map(str, cmd)))
        t0 = time.time()
        code = subprocess.call([str(c) for c in cmd], cwd=cwd, env=env)
        say(f'[exit {code}] {time.time() - t0:.0f}s')
        if code != 0:
            raise CommandFailed(f'command failed (exit {code}): {" ".join(map(str, cmd))}')

    # ------------------------------------------------------------ gates
    @staticmethod
    def jread(p):
        return json.loads(Path(p).read_text())

    def gate_step1(self):
        q = self.pipe / 'quality' / 'quality_gate.json'
        if not q.exists():
            return False, ['quality_gate.json missing']
        g = self.jread(q)
        reasons = [f'layers missing: {g["missing_layers"]}'] if g['missing_layers'] else []
        for r in g['rows']:
            if r['present'] and not r['acceptance_passed']:
                reasons.append(f"L{r['layer']} failed {r['failed_gates']} (VE {r['ve']:.3f}, CLS VE {r['cls_ve']:.3f}, agree {r['prediction_agreement']:.3f})")
        return not reasons, reasons

    def gate_step2(self):
        reasons = []
        sl = self.pipe / 'selected_layers.json'
        if not sl.exists() or not self.jread(sl)['complete']:
            reasons.append('screening incomplete')
        elif not self.jread(sl)['concept_ig_layer_retained']:
            g = self.jread(sl)['gates'].get('11', {})
            reasons.append(f"Layer 11 not retained by Stage A: {g.get('reasons')}")
        for name in ('stage_a_gate.json', 'stage_b_gate.json'):
            p = self.pipe / 'concept_ig' / name
            if not p.exists() or not self.jread(p).get('passed'):
                reasons.append(f"{name}: {self.jread(p).get('reasons') if p.exists() else 'missing'}")
        return not reasons, reasons

    def gate_step3(self):
        p = self.pipe / 'concept_ig' / 'preflight_gate.json'
        return (p.exists() and self.jread(p).get('passed')), ([] if p.exists() and self.jread(p).get('passed') else ['preflight gate missing or failed'])

    def gate_smoke(self):
        reasons, recs = [], []
        for row in self.jread(self.pipe / 'dev_samples.json')[:2]:          # the smoke rows: first two development rows
            p = self.graph / 'build' / f"{row['sample_id'].replace(':', '_')}.json"
            if p.exists():
                recs.append(self.jread(p))
        if len(recs) < 2:
            return False, ['fewer than 2 smoke build rows']
        for r in recs:
            if r.get('skipped'):
                continue
            if r['exactness']['max'] > SMOKE_TOL['exactness']:
                reasons.append(f"{r['sample_id']}: frozen vs real {r['exactness']['max']:.1e}")
            res = max(r['graph']['max_edge_residual'], r['graph']['out_residual'])
            if res > SMOKE_TOL['edge_residual']:
                reasons.append(f"{r['sample_id']}: edge residual {res:.1e}")
            if r['routes']['n_violations'] > SMOKE_TOL['route_violations']:
                reasons.append(f"{r['sample_id']}: {r['routes']['n_violations']} module-route sum violations")
        if all(r.get('skipped') for r in recs):
            reasons.append('both smoke rows have no active concept')
        cc = self.graph / 'official_crosscheck.json'
        if not cc.exists():
            reasons.append('official cross-check missing')
        else:
            d = self.jread(cc).get('max_abs_diff')
            if d is None or d > SMOKE_TOL['crosscheck']:
                reasons.append(f'official run_with_ablations cross-check {d}')
        return not reasons, reasons

    def gate_fo(self):
        p = self.graph / 'fo_smoke' / 'summary.json'
        if not p.exists():
            return False, ['fo_smoke summary missing']
        g = self.jread(p)
        return g['passed'], g['reasons']

    def gate_step5(self):
        p = self.set_dir / 'token_sources' / DEV_RUN / 'report' / 'checks.json'
        if not p.exists():
            return False, ['development check report missing']
        g = self.jread(p)
        return g['passed'], g['reasons']

    def gate_verify(self):
        p = self.set_dir / 'token_sources' / TEST_RUN / 'verify' / 'consistency.json'
        if not p.exists():
            return False, ['verify/consistency.json missing']
        g = self.jread(p)
        return g['passed'], [f"{i['item']}: {i['last_week']} vs {i['this_run']}" for i in g['items'] if i['kind'] == 'required' and not i['consistent']]

    # ------------------------------------------------------------ steps
    def steps(self):
        test = ['tests.test_dataset_profile', 'tests.test_result_paths']
        return {
            'step0': [self.script('prepare_dataset_base.py', '--dataset', self.dataset),
                      self.script('official_alti_dataset.py', '--dataset', self.dataset, '--eval-set', 'official', '--stage', 'align'),
                      [self.py, '-m', 'unittest', *test, 'tests.test_topk_sae', '-v']],
            'step1': [self.adapter('train_topk_sae', '--workspace-root', '.', '--ks', K, '--expansion', EXPANSION, align=True),
                      self.adapter('evaluate_sae_stack', '--workspace-root', '.', '--run-id', f'stack_{SAE_SET}', '--sae-set', SAE_SET),
                      self.pipeline('quality'), ('gate', self.gate_step1)],
            'step2': [self.pipeline('screen', '--layers', *range(12)), self.pipeline('confirm'), self.pipeline('weights'),
                      ('gate', self.gate_step2)],
            'step3': [self.pipeline('preflight'), ('gate', self.gate_step3)],
            'step4': [[self.py, '-m', 'unittest', 'tests.test_attribution_graph', 'tests.test_adaptive_circuit', 'tests.test_token_sources', '-v'],
                      self.circuit('build', '--samples', 2), ('gate', self.gate_smoke),
                      self.circuit('build', '--samples', 32), self.circuit('report'),
                      self.evalr('fo_smoke', GRAPH_RUN), ('gate', self.gate_fo)],
            'step5': [self.evalr('devcheck', DEV_RUN), self.evalr('devcheck_report', DEV_RUN), ('gate', self.gate_step5)],
            'step6': [self.script('official_alti_dataset.py', '--dataset', self.dataset, '--eval-set', 'official', '--stage', 'all'),
                      self.pipeline('formal'), self.pipeline('report'),
                      self.circuit('tokens'), self.circuit('report'),
                      self.test1000('verify'), ('gate', self.gate_verify),
                      self.test1000('test1000', '--v0-counts'), self.test1000('report_test'),
                      ('call', self.compare)],
            'appendix': [self.evalr('appendix', APPX_RUN), self.evalr('appendix_report', APPX_RUN)],
        }

    def execute(self, step):
        st = self.state()
        if st['steps'].get(step, {}).get('state') == 'done':
            say(f'{step}: already done, skipped'); return
        began = time.time()
        self.mark(step, state='running', started=time.strftime('%Y-%m-%d %H:%M:%S'))
        say(f'########## {step}')
        for item in self.steps()[step]:
            if isinstance(item, tuple) and item[0] == 'gate':
                ok, reasons = item[1]()
                name = item[1].__name__
                gates = self.state()['steps'][step].get('gates', {})
                gates[name] = dict(passed=bool(ok), reasons=reasons)
                self.mark(step, gates=gates)
                if not ok:
                    acc = self.state()['accepted'].get(f'{step}:{name}')
                    if acc:
                        say(f'{step} {name} FAILED but accepted by the user ({acc}): {reasons}')
                        continue
                    self.mark(step, state='gate_failed', seconds=time.time() - began)
                    say(f'{step} GATE {name} FAILED: {reasons}')
                    say(f'Stopped. Review, then either fix and resubmit, or accept: --accept-gate {step} (records the decision).')
                    raise GateFailed(step)
                say(f'{step} gate {name} passed')
            elif isinstance(item, tuple) and item[0] == 'call':
                item[1]()
            else:
                try:
                    self.run(item)
                except CommandFailed as exc:
                    self.mark(step, state='failed', error=str(exc), seconds=time.time() - began)
                    raise
        self.mark(step, state='done', seconds=time.time() - began, finished=time.strftime('%Y-%m-%d %H:%M:%S'))
        say(f'{step} DONE in {(time.time() - began) / 3600:.2f} h')

    # ------------------------------------------------------------ SST-2 vs dataset
    def compare(self):
        sst = ROOT / 'results' / 'bert_topk' / 'bert_sst2' / SAE_SET / 'token_sources' / 'test1000_final' / 'report'
        new = self.set_dir / 'token_sources' / TEST_RUN / 'report'
        out = self.set_dir / 'sst2_vs_dataset'
        out.mkdir(parents=True, exist_ok=True)
        rd = lambda p: list(csv.DictReader(open(p, encoding='utf-8'))) if p.exists() else []
        ms, mn = {r['id']: r for r in rd(sst / 'main_table.csv')}, {r['id']: r for r in rd(new / 'main_table.csv')}
        hs, hn = {r['hypothesis']: r for r in rd(sst / 'hypotheses.csv')}, {r['hypothesis']: r for r in rd(new / 'hypotheses.csv')}
        f = lambda r, k: '—' if not r or r.get(k) in (None, '') else f'{float(r[k]):.4f}'
        D = self.dataset.upper()
        lines = [f'# SST-2 vs {D}: main table and H1-H4 (same nine methods, same settings)', '',
                 f'SST-2: GLUE SST-2 test first 1000 (N = {next(iter(ms.values()), {}).get("N", "—")}); '
                 f'{D}: official protocol (N = {next(iter(mn.values()), {}).get("N", "—")}). Comp higher / Suff lower is better.', '',
                 f'| # | method | SST-2 Comp | {D} Comp | SST-2 Suff | {D} Suff |', '|---|---|---:|---:|---:|---:|']
        for i in [f'M{j}' for j in range(1, 10)]:
            r = ms.get(i) or mn.get(i) or {}
            lines.append(f"| {i} | {r.get('description', '')} | {f(ms.get(i), 'comp')} | {f(mn.get(i), 'comp')} | {f(ms.get(i), 'suff')} | {f(mn.get(i), 'suff')} |")
        lines += ['', f'| H | comparison | SST-2 ΔSuff (p Holm) | SST-2 holds | {D} ΔSuff (p Holm) | {D} ΔComp CI low | {D} holds |', '|---|---|---|---|---|---|---|']
        same = []
        for h in ('H1', 'H2', 'H3', 'H4'):
            a, b = hs.get(h, {}), hn.get(h, {})
            lines.append(f"| {h} | {b.get('comparison', a.get('comparison', ''))} | {f(a, 'd_suff')} ({f(a, 'p_holm')}) | {a.get('holds', '—')} | "
                         f"{f(b, 'd_suff')} ({f(b, 'p_holm')}) | {f(b, 'd_comp_ci_low')} | {b.get('holds', '—')} |")
            if a and b:
                same.append(a['holds'] == b['holds'])
        held = lambda H: ', '.join(h for h, r in sorted(H.items()) if r.get('holds') == 'True') or 'none'
        if same:
            lines += ['', f"Held: SST-2 {held(hs)}; {D} {held(hn)}.  Conclusions {'agree' if all(same) else 'DIFFER'} on "
                          f"{sum(same)}/{len(same)} hypotheses."]
        (out / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        say(f"COMPARISON -> {out / 'summary.md'}")


class GateFailed(RuntimeError):
    pass


class CommandFailed(RuntimeError):
    pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True, choices=sorted(P.PROFILES))
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--through', choices=ORDER[:6], help='run step0 .. this step (auto-continue while gates pass)')
    g.add_argument('--step', choices=['step6', 'appendix', 'compare'])
    g.add_argument('--status', action='store_true')
    g.add_argument('--accept-gate', choices=ORDER[:6] + ['step6'])
    ap.add_argument('--confirm-step6', action='store_true', help='required for step6 (the confirmatory test evaluation)')
    ap.add_argument('--note', default='', help='reason recorded with --accept-gate')
    a = ap.parse_args()
    pl = Pipeline(a.dataset)
    if a.status:
        print(json.dumps(pl.state(), indent=2, ensure_ascii=False)); return
    if a.accept_gate:
        st = pl.state()
        failed = [n for n, v in st['steps'].get(a.accept_gate, {}).get('gates', {}).items() if not v['passed']]
        if not failed:
            raise SystemExit(f'{a.accept_gate} has no failed gate to accept')
        for n in failed:
            st['accepted'][f'{a.accept_gate}:{n}'] = dict(when=time.strftime('%Y-%m-%d %H:%M:%S'), note=a.note,
                                                           reasons=st['steps'][a.accept_gate]['gates'][n]['reasons'])
        st['steps'][a.accept_gate]['state'] = 'accepted_pending_rerun'
        pl.save(st)
        print(f'accepted {failed} of {a.accept_gate}; resubmit to continue'); return
    import fcntl
    pl.set_dir.mkdir(parents=True, exist_ok=True)
    lock = open(pl.set_dir / '.dataset_pipeline.lock', 'a+')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit('another dataset_full_pipeline process is running for this dataset')
    try:
        if a.through:
            for step in ORDER[:ORDER.index(a.through) + 1]:
                pl.execute(step)
            if a.through == 'step5':
                say('STEP 5 DONE: stopped as required. Review the development check, then submit step6 with --confirm-step6.')
        elif a.step == 'step6':
            st = pl.state()['steps']
            if st.get('step5', {}).get('state') != 'done':
                raise SystemExit('step5 is not done')
            if not a.confirm_step6:
                raise SystemExit('step6 needs --confirm-step6 (explicit confirmation after reviewing step 5)')
            pl.mark('step6', confirmed=time.strftime('%Y-%m-%d %H:%M:%S'))
            pl.execute('step6')
        elif a.step == 'appendix':
            if pl.state()['steps'].get('step6', {}).get('state') != 'done':
                raise SystemExit('the appendix runs after the main results (step6) are complete')
            pl.execute('appendix')
        elif a.step == 'compare':
            pl.compare()
    except GateFailed:
        raise SystemExit(3)
    except CommandFailed as exc:
        say(str(exc))
        raise SystemExit(1)


if __name__ == '__main__':
    main()
