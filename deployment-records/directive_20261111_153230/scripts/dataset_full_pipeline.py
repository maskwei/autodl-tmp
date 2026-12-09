#!/usr/bin/env python3
"""Full TopK workflow on another dataset (IMDB), step by step, resumable, with gates and logs (Notebook 24).

CURRENT PHASE (default --phase seven, decided 2026-11-11): generalisation of last week's seven SST-2 methods.
    python SFC-ALTI/scripts/dataset_full_pipeline.py --dataset imdb --all
  step0 prepare + ALTI alignment + unit tests | step1 TopK SAEs + quality | step2 screening, confirmation, weights |
  step3 Concept IG preflight | step4 v0 graphs: smoke 2 rows (SST-2 checks / thresholds), 32 development rows, report |
  step5 timing on 4 development rows of different lengths (projected total of step 6 and of the appendix), then the
  seven-method development check (64 rows; includes the reproduction rule check = three numeric identities) |
  step6 M1 ALTI, M2-M4 Concept IG (formal), M5-M7 graph tokens, reuse check (run_token_test1000 verify: 20 rows
  recomputed), report (main table, V1-V5 with the replication criteria, SST-2 side by side) |
  appendix label-balanced rows, the same seven methods, after the main results.
  Steps run back to back (no pause after step5); the run STOPS at the first failed gate, check, unit test or
  command (exit 3 / 1); logs: _notebook_logs/pipeline_<dataset>_seven/ (pipeline.log, cmd_*.log, run_report.md).
  Test rows are computed in step 6 (and the appendix) only.
  Not in this phase: adaptive circuit, secant, logit target, real-model IG (--phase nine).

PHASE nine (previous design, kept for later):
    python SFC-ALTI/scripts/dataset_full_pipeline.py --dataset imdb --phase nine --all --keep-going   (step0 .. step6 + appendix, no stop)
    python SFC-ALTI/scripts/dataset_full_pipeline.py --dataset imdb --through step5  (stop on a failed gate; stop after step5)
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
  step5  development check: nine methods on 64 token-development rows (sanity only)
  step6  ALTI baseline M1; Concept IG M2; graph tokens M5/M6/M9; verify; M3/M4/M7/M8 + real effects;
         report (main table, H1-H4); SST-2 vs IMDB comparison
  appendix  label-balanced rows, all nine methods recomputed

--all (non-stop mode, requested 2026-11-10): a failed gate is recorded (state file, pipeline.log,
run_report.md) and the run CONTINUES; failed unit tests are recorded and the run continues; a crashed
command is retried (every script resumes from its saved per-layer / per-sample results); only a command
that still fails after the retries ends the run, because the later steps need its outputs.
--through / --step keep the stopping behaviour (exit 3 on a failed gate; step6 needs --confirm-step6).

Logs (results / bert_topk / bert_<dataset> / _notebook_logs / pipeline_<dataset>/):
  pipeline.log            every driver event with timestamps (commands, exit codes, durations, gates, retries)
  cmd_NNN_<step>_<what>.log   full output of each command (one file per command and attempt)
  run_report.md           rewritten after every command: step table, gates and reasons, command logs, outputs
  <set>/dataset_pipeline_state.json   machine-readable state
Each command waits while another process uses the GPU (one GPU job at a time).  Temporary / cache files of
the children are kept under the workspace root (the data disk).
"""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]          # SFC-ALTI
WORKSPACE = ROOT.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
# Child commands inherit this before initializing CUDA.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from sfc_alti import dataset_profile as P          # noqa: E402

SAE_SET, K, EXPANSION = 'topk_k64_x16', 64, 16
PIPE_RUN, GRAPH_RUN, DEV_RUN, TEST_RUN, APPX_RUN = 'v1', 'v1', 'devcheck_v1', 'test_official_final', 'appendix_balanced_v1'
SEVEN_DEV_RUN, VERIFY_RUN = 'devcheck_v1', 'verify_seven'
SMOKE_TOL = dict(exactness=1e-3, edge_residual=1e-3, route_violations=0, crosscheck=1e-3)
# Where each smoke threshold comes from (checked against the SST-2 Stage A code, 2026-11-11): two are code defaults of
# run_circuit_graph.py (Notebook 21 passes no override); the other two have no threshold in the SST-2 code (Notebook 21
# only says "about 0, within 1e-4 in float32"), so 1e-3 is kept and the observed maxima are reported.
SMOKE_SOURCE = dict(exactness='run_circuit_graph.py --exactness-tolerance, default 1e-3 (build raises above it)',
                    route_violations='run_circuit_graph.py --route-tolerance, default 1e-3 relative; violations must be 0',
                    edge_residual='no threshold in the SST-2 code; 1e-3 kept',
                    crosscheck='no threshold in the SST-2 code; 1e-3 kept')
APPENDIX7_RUN = 'appendix_balanced_v1'
ORDERS = {'seven': ['step0', 'step1', 'step2', 'step3', 'step4', 'step5', 'step6', 'appendix'],
          'nine': ['step0', 'step1', 'step2', 'step3', 'step4', 'step5', 'step6', 'appendix']}
ORDER = ORDERS['nine']
DONE = ('done', 'done_with_gate_failures')
TITLES = {'step0': 'prepare: model, data roles, evaluation rows, ALTI alignment, unit tests',
          'step1': 'TopK SAEs (12 layers, k64 x16), quality', 'step2': 'screening, confirmation, causal weights',
          'step3': 'Concept IG preflight (method frozen)', 'step4': 'v0 graphs (smoke 2 + dev 32), adaptive feature circuit smoke',
          'step5': 'development check (9 methods, 64 rows)', 'step6': 'final evaluation (M1-M9, H1-H4), SST-2 comparison',
          'appendix': 'label-balanced appendix'}
TITLES7 = dict(TITLES, step4='v0 graphs: smoke 2 rows + 32 development rows, report',
               step5='timing (4 rows) + development check: seven methods on 64 rows, reproduction rule check',
               step6='final evaluation: M1 ALTI, M2-M4 Concept IG, M5-M7 graph tokens, reuse check, report (V1-V5, SST-2 side by side)',
               appendix='label-balanced appendix: seven methods (after the main results)')


class GateFailed(RuntimeError):
    pass


class CommandFailed(RuntimeError):
    pass


class Pipeline:
    def __init__(self, dataset, nonstop=False, retries=2, phase='seven'):
        self.dataset, self.nonstop, self.retries, self.phase = dataset, nonstop, retries, phase
        self.order = ORDERS[phase]
        self.titles = TITLES7 if phase == 'seven' else TITLES
        self.base = P.base_dir(dataset, ROOT)
        self.set_dir = P.topk_root(dataset, ROOT) / SAE_SET
        self.pipe = self.set_dir / 'concept_pipeline' / PIPE_RUN
        self.graph = self.set_dir / 'circuit_graphs' / GRAPH_RUN
        suffix = '' if phase == 'nine' else f'_{phase}'
        self.state_path = self.set_dir / f'dataset_pipeline_state{suffix}.json'
        self.log_dir = P.topk_root(dataset, ROOT) / '_notebook_logs' / f'pipeline_{dataset}{suffix}'
        self.py = sys.executable

    # ------------------------------------------------------------ logging / state
    def say(self, x):
        line = time.strftime('%Y-%m-%d %H:%M:%S ') + str(x)
        print(line, flush=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        with open(self.log_dir / 'pipeline.log', 'a', encoding='utf-8') as f:
            f.write(line + '\n')

    def state(self):
        return json.loads(self.state_path.read_text()) if self.state_path.exists() else {'steps': {}, 'accepted': {}, 'commands': []}

    def save(self, st):
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_name(self.state_path.name + f'.tmp-{os.getpid()}')
        tmp.write_text(json.dumps(st, indent=2, ensure_ascii=False))
        os.replace(tmp, self.state_path)

    def mark(self, step, **kw):
        st = self.state()
        st['steps'].setdefault(step, {}).update(kw, updated=time.strftime('%Y-%m-%d %H:%M:%S'))
        self.save(st)

    def report(self):
        """run_report.md: one page to check the whole run."""
        st = self.state()
        L = [f'# {self.dataset.upper()} full pipeline: run report', '', f"updated {time.strftime('%Y-%m-%d %H:%M:%S')}; "
             f"mode {'non-stop (--all)' if st.get('mode') == 'nonstop' else st.get('mode', '')}; driver log `pipeline.log` (same folder)", '',
             '| step | content | state | hours | started | finished |', '|---|---|---|---:|---|---|']
        for s in self.order:
            v = st['steps'].get(s, {})
            L.append(f"| {s} | {self.titles[s]} | {v.get('state', 'not started')} | {v.get('seconds', 0) / 3600:.2f} | {v.get('started', '')} | {v.get('finished', '')} |")
        L += ['', '## Gates', '', '| step | gate | passed | reasons |', '|---|---|---|---|']
        for s in self.order:
            for g, v in st['steps'].get(s, {}).get('gates', {}).items():
                L.append(f"| {s} | {g} | {'yes' if v['passed'] else '**NO** (' + v.get('action', '') + ')'} | {'; '.join(map(str, v['reasons'][:6]))} |")
        vr = self.set_dir / 'sae_versions' / 'comparison.md'
        if vr.exists():
            L += ['', '## SAE versions (step 1)', ''] + vr.read_text(encoding='utf-8').splitlines()[2:]
        soft = [c for c in st.get('commands', []) if c.get('soft_failure')]
        if soft:
            L += ['', '## Non-fatal failures (recorded, run continued)', ''] + [f"- {c['step']}: `{c['what']}` exit {c['exit']} — log `{c['log']}`" for c in soft]
        L += ['', '## Commands', '', '| # | step | command | attempt | exit | minutes | log |', '|---:|---|---|---:|---:|---:|---|']
        for c in st.get('commands', []):
            L.append(f"| {c['n']} | {c['step']} | {c['what']} | {c['attempt']} | {c.get('exit', 'running')} | {c.get('seconds', 0) / 60:.1f} | {c['log']} |")
        L += ['', '## Outputs to check', '']
        common = [('model, splits, evaluation rows', self.base / 'data_protocol.json'), ('model accuracy', self.base / 'model_check.json'),
                  ('SAE quality', self.pipe / 'quality' / 'quality_gate.json'), ('layer screening', self.pipe / 'selected_layers.json'),
                  ('confirmation / weights / preflight', self.pipe / 'concept_ig'), ('v0 graphs report', self.graph / 'report' / 'summary.md')]
        seven = self.set_dir / 'seven_methods'
        outs = common + [('smoke checks: thresholds and observed maxima', self.graph / 'smoke_checks.json'),
                         ('timing: measured seconds, projected total', seven / 'timing' / 'summary.md'),
                         ('development check (seven methods)', seven / SEVEN_DEV_RUN / 'report' / 'summary.md'),
                         ('ALTI baseline M1', P.alti_dir(self.dataset, 'official', ROOT) / 'summary.json'),
                         ('Concept IG M2-M4 (pipeline table)', self.pipe / 'comparison.md'),
                         ('graph tokens M5-M7 (pipeline table)', self.graph / 'report' / 'token_comp_suff.csv'),
                         ('reuse check (20 rows recomputed)', self.set_dir / 'token_sources' / VERIFY_RUN / 'verify' / 'reuse_check.json'),
                         ('final report: main table, V1-V5, SST-2 side by side', seven / 'report' / 'summary.md'),
                         ('balanced appendix', seven / APPENDIX7_RUN / 'report' / 'summary.md')]
        if self.phase == 'seven':
            L += [f"- {'✓' if p.exists() else '—'} {k}: `{p}`" for k, p in outs]
            self.log_dir.mkdir(parents=True, exist_ok=True)
            (self.log_dir / 'run_report.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
            return
        outs = common + [
                ('adaptive circuit smoke', self.graph / 'fo_smoke' / 'summary.json'),
                ('development check', self.set_dir / 'token_sources' / DEV_RUN / 'report' / 'summary.md'),
                ('ALTI baseline M1', P.alti_dir(self.dataset, 'official', ROOT) / 'summary.json'),
                ('Concept IG M2', self.pipe / 'comparison.md'), ('final evaluation', self.set_dir / 'token_sources' / TEST_RUN / 'report' / 'summary.md'),
                ('SST-2 vs dataset', self.set_dir / 'sst2_vs_dataset' / 'summary.md'),
                ('appendix', self.set_dir / 'token_sources' / APPX_RUN / 'report' / 'summary.md')]
        L += [f"- {'✓' if p.exists() else '—'} {k}: `{p}`" for k, p in outs]
        self.log_dir.mkdir(parents=True, exist_ok=True)
        (self.log_dir / 'run_report.md').write_text('\n'.join(L) + '\n', encoding='utf-8')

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

    def test1000(self, stage, *a, run=TEST_RUN):
        return self.adapter('run_token_test1000', '--sae-set', SAE_SET, '--pipeline-run', PIPE_RUN, '--stage-a-run', GRAPH_RUN,
                            '--dev-source', DEV_RUN, '--dev-source-rows', DEV_RUN, '--run-id', run, '--stage', stage, *a)

    @staticmethod
    def gpu_busy():
        try:
            out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return []
        return [x.strip() for x in out.stdout.splitlines() if x.strip()]

    @staticmethod
    def what(cmd):
        """Short label of a command for logs: script / tool and its stage."""
        c = [str(x) for x in cmd]
        name = next((Path(x).stem for x in c if x.endswith('.py') and 'dataset_adapter' not in x), None)
        tool = next((x for x in c if x in ('train_topk_sae', 'evaluate_sae_stack', 'topk_concept_pipeline', 'run_circuit_graph', 'run_token_test1000')), None)
        if '-m' in c and 'unittest' in c:
            return 'unittest'
        stage = c[c.index('--stage') + 1] if '--stage' in c else ''
        extra = ' '.join(x for x in c[c.index('--stage') + 2:] if x.startswith('--') or x.isdigit()) if '--stage' in c else ''
        return ' '.join(x for x in (tool or name, stage, extra) if x)

    def run_once(self, step, cmd, attempt):
        # scripts run from the workspace root ('SFC-ALTI/scripts/...'); unit tests import the 'tests' package of SFC-ALTI
        cwd = ROOT if ('-m' in map(str, cmd) and 'unittest' in map(str, cmd)) else WORKSPACE
        waited = 0
        while self.gpu_busy():
            if waited % 600 == 0:
                self.say(f'GPU in use by other processes {self.gpu_busy()}: waiting (one GPU job at a time)')
            time.sleep(60); waited += 60
        env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8', OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS', '4'))
        for k, sub in (('TMPDIR', 'tmp'), ('XDG_CACHE_HOME', '.cache'), ('MPLCONFIGDIR', '.cache/matplotlib')):
            env.setdefault(k, str(WORKSPACE / sub))
            Path(env[k]).mkdir(parents=True, exist_ok=True)
        st = self.state()
        n = len(st.setdefault('commands', [])) + 1
        label = self.what(cmd)
        log = self.log_dir / f"cmd_{n:03d}_{step}_{re.sub(r'[^A-Za-z0-9]+', '_', label).strip('_')[:60]}.log"
        entry = dict(n=n, step=step, what=label, attempt=attempt, log=log.name, started=time.strftime('%Y-%m-%d %H:%M:%S'), command=list(map(str, cmd)))
        st['commands'].append(entry)
        self.save(st); self.report()
        self.say(f'[{step}] START #{n} {label} (attempt {attempt}) -> {log.name}')
        t0 = time.time()
        with open(log, 'w', encoding='utf-8') as f:
            f.write(f"===== {entry['started']}\ncwd={cwd}\n$ {' '.join(map(str, cmd))}\n\n"); f.flush()
            proc = subprocess.Popen([str(c) for c in cmd], cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding='utf-8', errors='replace', bufsize=1)
            for line in proc.stdout:
                print(line, end='', flush=True)
                f.write(line); f.flush()
            code = proc.wait()
            f.write(f'\n===== exit {code} after {time.time() - t0:.0f}s\n')
        st = self.state()
        st['commands'][n - 1].update(exit=code, seconds=time.time() - t0, finished=time.strftime('%Y-%m-%d %H:%M:%S'))
        self.save(st); self.report()
        self.say(f'[{step}] END   #{n} {label}: exit {code}, {(time.time() - t0) / 60:.1f} min')
        return code, n

    def run(self, step, cmd, soft=False):
        attempts = 1 + (self.retries if self.nonstop and not soft else 0)
        for attempt in range(1, attempts + 1):
            code, n = self.run_once(step, cmd, attempt)
            if code == 0:
                return
            if soft and self.nonstop:
                st = self.state(); st['commands'][n - 1]['soft_failure'] = True; self.save(st); self.report()
                self.say(f'[{step}] NON-FATAL failure of {self.what(cmd)} (exit {code}) recorded; continuing (non-stop mode)')
                return
            if attempt < attempts:
                self.say(f'[{step}] {self.what(cmd)} failed (exit {code}); retry {attempt}/{attempts - 1} resumes from saved results')
                time.sleep(30)
        raise CommandFailed(f'command failed (exit {code}) after {attempts} attempt(s): {self.what(cmd)}; log in {self.log_dir}')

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
        ok = p.exists() and bool(self.jread(p).get('passed'))
        return ok, [] if ok else ['preflight gate missing or failed']

    def gate_smoke(self):
        """Smoke rows (first two development rows) and the official cross-check.  Thresholds: SMOKE_TOL (sources in
        SMOKE_SOURCE).  The observed maxima are written to <graph>/smoke_checks.json and to the gate record."""
        reasons, recs = [], []
        for row in self.jread(self.pipe / 'dev_samples.json')[:2]:          # the smoke rows: first two development rows
            p = self.graph / 'build' / f"{row['sample_id'].replace(':', '_')}.json"
            if p.exists():
                recs.append(self.jread(p))
        if len(recs) < 2:
            return False, ['fewer than 2 smoke build rows']
        live = [r for r in recs if not r.get('skipped')]
        if not live:
            reasons.append('both smoke rows have no active concept')
        cc = self.graph / 'official_crosscheck.json'
        d = self.jread(cc).get('max_abs_diff') if cc.exists() else None
        if not cc.exists():
            reasons.append('official cross-check missing')
        obs = dict(exactness=max((r['exactness']['max'] for r in live), default=None),
                   edge_residual=max((max(r['graph']['max_edge_residual'], r['graph']['out_residual']) for r in live), default=None),
                   route_violations=max((r['routes']['n_violations'] for r in live), default=None), crosscheck=d)
        names = dict(exactness='frozen model vs real model, max |diff|', edge_residual='edge / output residual, max',
                     route_violations='module-route sum violations', crosscheck='official run_with_ablations cross-check, max |diff|')
        checks = []
        for k, v in obs.items():
            ok = v is not None and v <= SMOKE_TOL[k]
            checks.append(dict(check=names[k], key=k, observed='—' if v is None else str(v) if k == 'route_violations' else f'{v:.2e}',
                               threshold=SMOKE_TOL[k], source=SMOKE_SOURCE[k], passed=bool(ok)))
            if v is not None and not ok:
                reasons.append(f"{names[k]}: {checks[-1]['observed']} > {SMOKE_TOL[k]}")
        (self.graph / 'smoke_checks.json').write_text(json.dumps(dict(rows=[r['sample_id'] for r in recs], live_rows=len(live), checks=checks,
                                                                      when=time.strftime('%Y-%m-%d %H:%M:%S')), indent=2, ensure_ascii=False))
        observed = ['observed maxima: ' + '; '.join(f"{c['check']} {c['observed']} (threshold {c['threshold']})" for c in checks)]
        return not reasons, reasons + observed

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
        """SST-2 reuse rule of run_token_test1000 verify: required settings consistent; 20 fixed rows: M5 / M6 token scores
        recomputed (< 1e-5) and the official evaluator re-run (< 1e-6) reproduce the saved results; the token table is
        reproduced digit by digit from the per-sample AUPC."""
        run = VERIFY_RUN if self.phase == 'seven' else TEST_RUN
        d = self.set_dir / 'token_sources' / run / 'verify'
        if not (d / 'consistency.json').exists() or not (d / 'reuse_check.json').exists():
            return False, ['verify outputs missing']
        g, r = self.jread(d / 'consistency.json'), self.jread(d / 'reuse_check.json')
        reasons = [f"{i['item']}: {i['last_week']} vs {i['this_run']}" for i in g['items'] if i['kind'] == 'required' and not i['consistent']]
        if self.phase == 'seven':
            if not r['scores_ok']:
                reasons.append(f"M5 / M6 recomputation differs (max {r['max_token_score_diff']:.2e} >= 1e-5)")
            if not r['evaluator_ok']:
                reasons.append(f"official evaluator re-run differs (max {r['max_comp_suff_diff']:.2e})")
            if not r['table_reproduced']:
                reasons.append(f"token table not reproduced from per-sample AUPC ({len(r['table_differences'])} differences)")
        return not reasons, reasons

    def gate_seven_dev(self):
        p = self.set_dir / 'seven_methods' / SEVEN_DEV_RUN / 'report' / 'checks.json'
        if not p.exists():
            return False, ['seven-method development check missing']
        g = self.jread(p)
        return g['passed'], g['reasons']

    def gate_seven_report(self):
        p = self.set_dir / 'seven_methods' / 'report' / 'complete.json'
        if not p.exists():
            return False, ['final report missing']
        g = self.jread(p)
        return g['passed'], g['reasons']

    def gate_seven_appendix(self):
        p = self.set_dir / 'seven_methods' / APPENDIX7_RUN / 'report' / 'complete.json'
        if not p.exists():
            return False, ['appendix report missing']
        g = self.jread(p)
        return g['passed'], g['reasons']

    # ------------------------------------------------------------ SAE versions (step 1, phase seven)
    GATE_KEYS = ('ve_ge_0.80', 'cls_ve_ge_0.80', 'agreement_ge_0.95', 'ce_change_le_0.10', 'dead_lt_0.10')

    @property
    def sae_backup(self):
        """First version (training steps aligned with SST-2), kept outside the results tree on the data disk."""
        return WORKSPACE / 'sae_backups' / f'bert_{self.dataset}_{SAE_SET}_aligned_steps'

    @property
    def sae_backup_epochs(self):
        return WORKSPACE / 'sae_backups' / f'bert_{self.dataset}_{SAE_SET}_epochs20'

    @property
    def versions_dir(self):
        return self.set_dir / 'sae_versions'

    def layer_records(self, root):
        """Per-layer quality and acceptance gates from <root>/checkpoints/layer_XX_*/complete.json."""
        recs = {}
        for c in sorted(Path(root).glob('checkpoints/layer_*/complete.json')):
            d = self.jread(c)
            q, tr = d['quality'], d['training']
            recs[d['layer']] = dict(layer=d['layer'], ve=q['reconstruction']['variance_explained'], cls_ve=q['cls_reconstruction']['variance_explained'],
                                    l0=q['l0'], agreement=q['prediction_agreement'], dce=q.get('ce_change'),
                                    alive_training_sample=tr.get('alive_fraction_on_training_sample'), steps=tr['steps'],
                                    epochs=d['parameters']['epochs'], gates=d['acceptance_gates'], sha256=d['checkpoint_sha256'])
        return recs

    def _move_dependent_outputs(self, dest):
        """Outputs whose identity pins the SAE hashes: moved with the SAE version they were computed from."""
        import shutil
        for sub in (Path('sae_stack_quality') / f'stack_{SAE_SET}', Path('concept_pipeline') / PIPE_RUN):
            src = self.set_dir / sub
            if src.exists():
                target = Path(dest) / str(sub).replace(os.sep, '__')
                if target.exists():
                    shutil.rmtree(target)
                shutil.copytree(src, target, symlinks=True)
                shutil.rmtree(src)
                self.say(f'[step1] moved {src} -> {target}')

    def backup_aligned_saes(self):
        import shutil
        b = self.sae_backup
        if (b / 'BACKUP_COMPLETE.json').exists():
            self.say(f'[step1] step-aligned SAE version already backed up: {b}'); return
        recs = self.layer_records(self.set_dir)
        if sorted(recs) != list(range(12)):
            raise CommandFailed(f'expected 12 trained layers to back up, found {sorted(recs)}')
        if any(abs(r['epochs'] - 20) < 1e-9 for r in recs.values()):
            raise CommandFailed('current SAEs already use 20 epochs: refusing to back them up as the step-aligned version')
        b.mkdir(parents=True, exist_ok=True)
        shutil.copytree(self.set_dir / 'checkpoints', b / 'checkpoints', dirs_exist_ok=True)
        for f in (self.set_dir / 'sae_quality.json', P.topk_root(self.dataset, ROOT) / 'train_log.txt'):
            if f.exists():
                shutil.copy2(f, b / f.name)
        if self.layer_records(b) != recs:
            raise CommandFailed('backup verification failed (complete.json differs)')
        for l in range(12):
            name = f'layer_{l:02d}_attention_output_ln'
            import hashlib
            if hashlib.sha256((b / 'checkpoints' / name / 'sae.pt').read_bytes()).hexdigest() != recs[l]['sha256']:
                raise CommandFailed(f'backup sae.pt hash mismatch at layer {l}')
        self._move_dependent_outputs(b)
        (b / 'BACKUP_COMPLETE.json').write_text(json.dumps(dict(
            when=time.strftime('%Y-%m-%d %H:%M:%S'), source=str(self.set_dir), version='training steps aligned with SST-2 (14,305 steps)',
            layers={str(l): dict(cls_ve=r['cls_ve'], ve=r['ve'], steps=r['steps'], epochs=r['epochs'], sha256=r['sha256']) for l, r in recs.items()}),
            indent=2))
        self.say(f'[step1] backed up the step-aligned SAEs (12 layers, hashes verified) to {b}')

    def train_epochs20(self):
        """train_topk_sae with SST-2's own default budget (--epochs 20); skipped once the version decision exists
        (otherwise a restored step-aligned version would be retrained on a resumed run)."""
        if (self.versions_dir / 'comparison.json').exists():
            self.say('[step1] SAE version decision exists; training skipped'); return
        self.run('step1', self.adapter('train_topk_sae', '--workspace-root', '.', '--ks', K, '--expansion', EXPANSION, '--epochs', 20))

    def gate_step1_versions(self):
        """Pre-agreed rule (2026-11-11): any failure of VE / agreement / dCE / dead in the 20-epoch version -> stop.
        Otherwise CLS-VE failures are accepted automatically (as --accept-gate step1); the version with the better
        CLS VE overall (mean over 12 layers; ties: higher minimum) becomes the main set; both versions are reported."""
        import shutil
        new, old = self.layer_records(self.set_dir), self.layer_records(self.sae_backup)
        if sorted(new) != list(range(12)):
            return False, [f'20-epoch version incomplete: layers {sorted(new)}']
        other = [f"L{l} failed {[k for k in self.GATE_KEYS if k != 'cls_ve_ge_0.80' and not r['gates'].get(k, False)]}"
                 for l, r in sorted(new.items()) if any(k != 'cls_ve_ge_0.80' and not r['gates'].get(k, False) for k in self.GATE_KEYS)]
        if other:
            return False, ['20-epoch SAEs fail a check other than CLS VE: ' + '; '.join(other)]
        decision_path = self.versions_dir / 'comparison.json'
        if decision_path.exists():
            dec = self.jread(decision_path)
        else:
            score = lambda R: (sum(r['cls_ve'] for r in R.values()) / len(R), min(r['cls_ve'] for r in R.values()))
            chosen = 'epochs20' if not old or score(new) >= score(old) else 'aligned_steps'
            if chosen == 'aligned_steps':
                bad_old = [l for l, r in old.items() if any(k != 'cls_ve_ge_0.80' and not r['gates'].get(k, False) for k in self.GATE_KEYS)]
                if bad_old:
                    chosen = 'epochs20'
            dec = dict(chosen=chosen, rule='higher mean CLS VE over the 12 layers (ties: higher minimum); only versions passing the four other checks',
                       mean_cls_ve=dict(aligned_steps=score(old)[0] if old else None, epochs20=score(new)[0]),
                       min_cls_ve=dict(aligned_steps=score(old)[1] if old else None, epochs20=score(new)[1]),
                       when=time.strftime('%Y-%m-%d %H:%M:%S'))
            if chosen == 'aligned_steps':
                # keep the 20-epoch version as a backup, restore the step-aligned checkpoints as the main set
                b2 = self.sae_backup_epochs
                b2.mkdir(parents=True, exist_ok=True)
                shutil.copytree(self.set_dir / 'checkpoints', b2 / 'checkpoints', dirs_exist_ok=True)
                shutil.copy2(self.set_dir / 'sae_quality.json', b2 / 'sae_quality.json')
                self._move_dependent_outputs(b2)
                shutil.copytree(self.sae_backup / 'checkpoints', self.set_dir / 'checkpoints', dirs_exist_ok=True)
                shutil.copy2(self.sae_backup / 'sae_quality.json', self.set_dir / 'sae_quality.json')
                if self.layer_records(self.set_dir) != old:
                    return False, ['restoring the step-aligned SAEs failed verification']
                dec['restored_from'] = str(self.sae_backup)
                dec['epochs20_backup'] = str(b2)
            self.versions_dir.mkdir(parents=True, exist_ok=True)
            dec['layers'] = {v: {str(l): {k: r[k] for k in ('ve', 'cls_ve', 'l0', 'agreement', 'dce', 'alive_training_sample', 'steps', 'epochs')} | dict(
                failed=[k for k in self.GATE_KEYS if not r['gates'].get(k, False)]) for l, r in R.items()} for v, R in (('aligned_steps', old), ('epochs20', new))}
            main = new if chosen == 'epochs20' else old
            dec['accepted_cls_ve_failures'] = [f"L{l} CLS VE {r['cls_ve']:.3f}" for l, r in sorted(main.items()) if r['cls_ve'] < .8]
            dec['acceptance'] = ('automatic (pre-agreed 2026-11-11, equivalent to --accept-gate step1): only CLS VE fails, the four other checks pass'
                                 if dec['accepted_cls_ve_failures'] else 'not needed: every check passes')
            dec['budget_note'] = self.budget_note(old, new)
            decision_path.write_text(json.dumps(dec, indent=2, ensure_ascii=False))
            self.write_version_report(dec)
            self.say(f"[step1] SAE version decision: main set = {chosen} (mean CLS VE aligned {dec['mean_cls_ve']['aligned_steps']}, "
                     f"20 epochs {dec['mean_cls_ve']['epochs20']:.4f}); {dec['acceptance']}")
            if chosen == 'aligned_steps':
                self.run('step1', self.adapter('evaluate_sae_stack', '--workspace-root', '.', '--run-id', f'stack_{SAE_SET}', '--sae-set', SAE_SET))
                self.run('step1', self.pipeline('quality'))
        if dec['accepted_cls_ve_failures']:
            st = self.state()
            st['accepted']['step1:gate_step1_versions'] = dict(when=dec['when'], note=dec['acceptance'], reasons=dec['accepted_cls_ve_failures'])
            self.save(st)
        return True, ([f"main set {dec['chosen']}; " + dec['acceptance'] + ': ' + ', '.join(dec['accepted_cls_ve_failures'])]
                      if dec['accepted_cls_ve_failures'] else [f"main set {dec['chosen']}; all checks pass"])

    def budget_note(self, old, new):
        """What was changed, when, and how the explanation is tested (recorded as it happened, 2026-11-11)."""
        def corpus(root):
            p = Path(root) / 'checkpoints' / 'layer_11_attention_output_ln' / 'complete.json'
            return self.jread(p)['corpus'] if p.exists() else None
        c = corpus(self.set_dir) or corpus(self.sae_backup)
        sst = self.jread(ROOT / 'results' / 'bert_topk' / 'bert_sst2' / SAE_SET / 'checkpoints' / 'layer_11_attention_output_ln' / 'complete.json')
        share = lambda cc: cc['total_sequences'] / cc['total_tokens']
        s_seen = sst['training']['steps'] * 4096 * share(sst['corpus'])
        o = next(iter(old.values()), None); n = next(iter(new.values()))
        note = (f"IMDB SAE training budget: changed from 'SST-2 step count aligned' ({o['steps'] if o else '—'} steps, "
                f"{o['epochs'] if o else 0:.2f} epochs) to 'SST-2's 20 epochs' ({n['steps']} steps). "
                "Record: this change was made AFTER seeing the CLS VE of the first (step-aligned) version; it was not planned beforehand. "
                f"The reason given is a hypothesis, not an established cause: [CLS] is only {100 * share(c):.2f}% of the IMDB SAE corpus tokens "
                f"(SST-2 {100 * share(sst['corpus']):.2f}%), so with aligned steps the SAE saw about "
                f"{(o['steps'] if o else 0) * 4096 * share(c) / s_seen:.2f} of SST-2's [CLS] samples, with 20 epochs "
                f"{n['steps'] * 4096 * share(c) / s_seen:.2f}. The two versions below test it.")
        if old:
            mo, mn = sum(r['cls_ve'] for r in old.values()) / len(old), sum(r['cls_ve'] for r in new.values()) / len(new)
            lo, ln = sum(r['cls_ve'] < .8 for r in old.values()), sum(r['cls_ve'] < .8 for r in new.values())
            outcome = ('consistent with the hypothesis (more [CLS] samples, higher CLS VE)' if mn > mo and ln < lo else
                       'only partly consistent with the hypothesis (CLS VE rose, but as many layers stay below 0.8)' if mn > mo else
                       'NOT consistent with the hypothesis (CLS VE did not rise with more [CLS] samples)')
            note += (f" Outcome: mean CLS VE over the 12 layers {mo:.4f} (step-aligned) -> {mn:.4f} (20 epochs); layers below 0.8: "
                     f"{lo} -> {ln}; {outcome}.")
        return note

    def write_version_report(self, dec):
        L = ['# TopK SAE: two training budgets compared (IMDB, k64 x16)', '', dec['budget_note'], '',
             f"**Main set: {dec['chosen']}** ({dec['rule']}). Mean CLS VE: step-aligned {dec['mean_cls_ve']['aligned_steps']:.4f}, "
             f"20 epochs {dec['mean_cls_ve']['epochs20']:.4f}; minimum: {dec['min_cls_ve']['aligned_steps']:.4f} / {dec['min_cls_ve']['epochs20']:.4f}.",
             f"Acceptance: {dec['acceptance']}" + (f" — layers below 0.8 in the main set: {', '.join(dec['accepted_cls_ve_failures'])}." if dec['accepted_cls_ve_failures'] else '.'), '',
             '| layer | VE aligned | VE 20 ep | CLS VE aligned | CLS VE 20 ep | agreement aligned | agreement 20 ep | dCE aligned | dCE 20 ep | alive aligned | alive 20 ep | failed (aligned / 20 ep) |',
             '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
        A, E = dec['layers']['aligned_steps'], dec['layers']['epochs20']
        f = lambda r, k, n=4: '—' if not r or r.get(k) is None else f'{r[k]:.{n}f}'
        for l in range(12):
            a, e = A.get(str(l)), E.get(str(l))
            L.append(f"| {l} | {f(a, 've')} | {f(e, 've')} | {f(a, 'cls_ve')} | {f(e, 'cls_ve')} | {f(a, 'agreement', 3)} | {f(e, 'agreement', 3)} | "
                     f"{f(a, 'dce')} | {f(e, 'dce')} | {f(a, 'alive_training_sample', 3)} | {f(e, 'alive_training_sample', 3)} | "
                     f"{', '.join(a['failed']) if a and a['failed'] else '—'} / {', '.join(e['failed']) if e['failed'] else '—'} |")
        any_l = next(iter(E.values()))
        L += ['', f"Steps per layer: step-aligned {next(iter(A.values()))['steps'] if A else '—'}, 20 epochs {any_l['steps']}. "
              f"Backups: step-aligned `{self.sae_backup}`" + (f"; 20 epochs `{dec.get('epochs20_backup')}`" if dec.get('epochs20_backup') else '') + '.']
        (self.versions_dir / 'comparison.md').write_text('\n'.join(L) + '\n', encoding='utf-8')

    def seven(self, stage):
        return self.script('run_seven_methods.py', '--dataset', self.dataset, '--sae-set', SAE_SET, '--pipeline-run', PIPE_RUN,
                           '--graph-run', GRAPH_RUN, '--dev-run', SEVEN_DEV_RUN, '--stage', stage)

    # ------------------------------------------------------------ steps
    def steps(self):
        unit = [self.py, '-m', 'unittest', 'tests.test_dataset_profile', 'tests.test_result_paths', 'tests.test_topk_sae', '-v']
        if self.phase == 'seven':
            return {
                'step0': [self.script('prepare_dataset_base.py', '--dataset', self.dataset),
                          self.script('official_alti_dataset.py', '--dataset', self.dataset, '--eval-set', 'official', '--stage', 'align'), unit],
                # SAE budget decided 2026-11-11: SST-2's 20 epochs (not the SST-2 step count); the step-aligned version
                # is kept as a backup and compared; see sae_versions/comparison.md
                'step1': [('call', self.backup_aligned_saes), ('call', self.train_epochs20),
                          self.adapter('evaluate_sae_stack', '--workspace-root', '.', '--run-id', f'stack_{SAE_SET}', '--sae-set', SAE_SET),
                          self.pipeline('quality'), ('gate', self.gate_step1_versions)],
                'step2': [self.pipeline('screen', '--layers', *range(12)), self.pipeline('confirm'), self.pipeline('weights'),
                          ('gate', self.gate_step2)],
                'step3': [self.pipeline('preflight'), ('gate', self.gate_step3)],
                'step4': [[self.py, '-m', 'unittest', 'tests.test_attribution_graph', 'tests.test_token_sources', '-v'],
                          self.circuit('build', '--samples', 2), ('gate', self.gate_smoke),
                          self.circuit('build', '--samples', 32), self.circuit('report')],
                # timing first: 4 development rows of different lengths, projected total of step 6 and of the appendix
                # (they are devcheck rows, so devcheck reuses them); no test row is touched before step 6
                'step5': [self.seven('timing'), self.seven('devcheck'), self.seven('devcheck_report'), ('gate', self.gate_seven_dev)],
                'step6': [self.script('official_alti_dataset.py', '--dataset', self.dataset, '--eval-set', 'official', '--stage', 'all'),
                          self.pipeline('formal'), self.pipeline('report'),
                          self.circuit('tokens'), self.circuit('report'),
                          self.test1000('verify', run=VERIFY_RUN), ('gate', self.gate_verify),
                          self.seven('report'), ('gate', self.gate_seven_report)],
                # label-balanced rows, the same seven methods; after the main results (decided 2026-11-11)
                'appendix': [self.seven('appendix'), self.seven('appendix_report'), ('gate', self.gate_seven_appendix)],
            }
        return {
            'step0': [self.script('prepare_dataset_base.py', '--dataset', self.dataset),
                      self.script('official_alti_dataset.py', '--dataset', self.dataset, '--eval-set', 'official', '--stage', 'align'),
                      ('soft', unit)],
            'step1': [self.adapter('train_topk_sae', '--workspace-root', '.', '--ks', K, '--expansion', EXPANSION, align=True),
                      self.adapter('evaluate_sae_stack', '--workspace-root', '.', '--run-id', f'stack_{SAE_SET}', '--sae-set', SAE_SET),
                      self.pipeline('quality'), ('gate', self.gate_step1)],
            'step2': [self.pipeline('screen', '--layers', *range(12)), self.pipeline('confirm'), self.pipeline('weights'),
                      ('gate', self.gate_step2)],
            'step3': [self.pipeline('preflight'), ('gate', self.gate_step3)],
            'step4': [('soft', [self.py, '-m', 'unittest', 'tests.test_attribution_graph', 'tests.test_adaptive_circuit', 'tests.test_token_sources', '-v']),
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
        if st['steps'].get(step, {}).get('state') in DONE:
            self.say(f'{step}: already {st["steps"][step]["state"]}, skipped'); return
        began = time.time()
        self.mark(step, state='running', started=time.strftime('%Y-%m-%d %H:%M:%S'), finished='')
        self.say(f'########## {step}: {self.titles[step]}')
        self.report()
        failed_gates = False
        for item in self.steps()[step]:
            if isinstance(item, tuple) and item[0] == 'gate':
                try:
                    ok, reasons = item[1]()
                except Exception as exc:                     # a gate that cannot be evaluated counts as failed
                    ok, reasons = False, [f'gate evaluation error: {exc!r}']
                name = item[1].__name__
                gates = self.state()['steps'][step].get('gates', {})
                acc = self.state()['accepted'].get(f'{step}:{name}')
                action = '' if ok else ('accepted by user' if acc else 'continued (non-stop mode)' if self.nonstop else 'stopped')
                gates[name] = dict(passed=bool(ok), reasons=reasons, action=action, when=time.strftime('%Y-%m-%d %H:%M:%S'))
                self.mark(step, gates=gates); self.report()
                if ok:
                    self.say(f'[{step}] gate {name} PASSED'); continue
                failed_gates = True
                self.say(f'[{step}] GATE {name} FAILED: {reasons}')
                if acc or self.nonstop:
                    self.say(f'[{step}] {action}: the failure is recorded in run_report.md / dataset_pipeline_state.json')
                    continue
                self.mark(step, state='gate_failed', seconds=time.time() - began); self.report()
                self.say(f'Stopped. Review, then either fix and resubmit, or accept: --accept-gate {step}.')
                raise GateFailed(step)
            elif isinstance(item, tuple) and item[0] == 'call':
                try:
                    item[1]()
                except CommandFailed as exc:
                    self.mark(step, state='failed', error=str(exc), seconds=time.time() - began); self.report()
                    raise
            else:
                soft = isinstance(item, tuple) and item[0] == 'soft'
                try:
                    self.run(step, item[1] if soft else item, soft=soft)
                except CommandFailed as exc:
                    self.mark(step, state='failed', error=str(exc), seconds=time.time() - began); self.report()
                    raise
        self.mark(step, state='done_with_gate_failures' if failed_gates else 'done', seconds=time.time() - began,
                  finished=time.strftime('%Y-%m-%d %H:%M:%S'))
        self.report()
        self.say(f'{step} DONE in {(time.time() - began) / 3600:.2f} h' + (' (with recorded gate failures)' if failed_gates else ''))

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
        gates = [(s, g, v) for s, x in self.state()['steps'].items() for g, v in x.get('gates', {}).items() if not v['passed']]
        if gates:
            lines += ['', '**Gates that failed during this run (non-stop mode, results computed anyway):** '
                      + '; '.join(f'{s} {g}: {v["reasons"][:3]}' for s, g, v in gates)]
        (out / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        self.say(f"COMPARISON -> {out / 'summary.md'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True, choices=sorted(P.PROFILES))
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--all', action='store_true', help='run every step of the phase (seven: step0 .. step6, appendix) without pausing; '
                   'stops at the first failed gate / check / command (unless --keep-going)')
    g.add_argument('--through', choices=ORDER[:6], help='phase nine: run step0 .. this step, stop on a failed gate')
    g.add_argument('--step', choices=['step6', 'appendix', 'compare'], help='phase nine only')
    g.add_argument('--status', action='store_true')
    g.add_argument('--accept-gate', choices=ORDER[:7])
    ap.add_argument('--phase', choices=sorted(ORDERS), default='seven', help='seven = generalisation of the seven SST-2 methods (current phase)')
    ap.add_argument('--keep-going', action='store_true', help='with --all: record failed gates and continue, retry crashed commands')
    ap.add_argument('--confirm-step6', action='store_true', help='required for --step step6')
    ap.add_argument('--retries', type=int, default=2, help='--keep-going: retries of a crashed command (each resumes from saved results)')
    ap.add_argument('--note', default='', help='reason recorded with --accept-gate')
    a = ap.parse_args()
    if a.keep_going and not a.all:
        ap.error('--keep-going needs --all')
    if a.phase == 'seven' and (a.through or a.step):
        ap.error('phase seven runs with --all (stops at the first failure)')
    pl = Pipeline(a.dataset, nonstop=a.keep_going, retries=a.retries, phase=a.phase)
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
    st = pl.state()
    st['mode'] = 'nonstop' if a.keep_going else 'stop-on-failure'
    st['phase'] = a.phase
    pl.save(st)
    pl.say(f'===== dataset_full_pipeline {" ".join(sys.argv[1:])} (pid {os.getpid()}); logs in {pl.log_dir}')
    began = time.time()
    try:
        if a.all:
            for step in pl.order:
                pl.execute(step)
            pl.say(f'ALL STEPS FINISHED in {(time.time() - began) / 3600:.2f} h; see run_report.md')
        elif a.through:
            for step in ORDER[:ORDER.index(a.through) + 1]:
                pl.execute(step)
            if a.through == 'step5':
                pl.say('STEP 5 DONE: stopped as required. Review the development check, then submit step6 with --confirm-step6.')
        elif a.step == 'step6':
            if pl.state()['steps'].get('step5', {}).get('state') not in DONE:
                raise SystemExit('step5 is not done')
            if not a.confirm_step6:
                raise SystemExit('step6 needs --confirm-step6 (explicit confirmation after reviewing step 5)')
            pl.mark('step6', confirmed=time.strftime('%Y-%m-%d %H:%M:%S'))
            pl.execute('step6')
        elif a.step == 'appendix':
            if pl.state()['steps'].get('step6', {}).get('state') not in DONE:
                raise SystemExit('the appendix runs after the main results (step6) are complete')
            pl.execute('appendix')
        elif a.step == 'compare':
            pl.compare()
    except GateFailed as exc:
        pl.say(f'RUN STOPPED at {exc}: a gate / check failed (details: run_report.md, pipeline.log)')
        raise SystemExit(3)
    except CommandFailed as exc:
        pl.say(f'RUN ENDED: {exc}')
        raise SystemExit(1)
    except BaseException as exc:
        pl.say(f'RUN ENDED unexpectedly: {exc!r}')
        raise
    finally:
        pl.report()


if __name__ == '__main__':
    main()
