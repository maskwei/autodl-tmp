"""Report of run_idea4_ifp.py (--stage report): CSV tables + report/idea4_report.md.  Reads only."""
import numpy as np
from sfc_alti.io_utils import read_json
import run_idea4_ifp as X

HELDOUT_LABEL = 'ALTI protocol set (GLUE SST-2 test first 1000), NOT blind'

STEP0 = """## Step 0: existing components (file:line)

1. **Clean pass and frozen quantities.** `FrozenBert.__init__` (sfc_alti/attribution_graph.py:50-93), the real model at x0 with
   the SAEs only read.  Frozen: attention softmax probabilities P (:69, :102-105); LayerNorm **denominator only**
   sigma = sqrt(var + eps) (:77, :96-97; mean subtraction, gamma and beta stay live in `_ln`, :113-114); GELU gate
   Phi(u) = 0.5 (1 + erf(u / sqrt 2)) = **GELU(u) / u** (:75); pooler tanh(v) / v (:81-83, margin root only); TopK active
   set = nonzero codes (:120-130); SAE error e = h - decode(z) (:78).  TopK codes = relu(W_enc (h - b_dec) + b_enc), top k
   (sfc_alti/topk_sae.py:44-56); in the frozen graph the active codes are the linear pre-activation (:144-146).
2. **Frozen pass, M5 / M6.** M5 = `total_frozen_token_scores` (:531-535) through `chain_to_root` (:164-170): **no SAE in
   the chain**, the error is implicit and carries gradient.  M6 = `replacement_token_scores` (:538-563): every layer
   h <- D pre_A(h) + c + e.detach() (clean active set, constant error).
3. **Token scoring.** Input = x0 = `model.bert.embeddings(input_ids)` (:63): the **embedding-layer output** (word + position
   + segment embeddings, then the embedding LayerNorm; segment ids all 0, sfc_alti/model_loader.py:68-69).  Baseline 0 in
   x0 space: score = <grad, x0> summed over the hidden dim (:535, :563).  Every row is scored incl. [CLS] / [SEP]; the
   official evaluator removes both from the ranking (transformer-contributions/aupc.py:102-103) and ranks signed scores
   (rankdata dense, ties by token order).
4. **Roots.** Concept root = sum_c w_c pre_c(h_11[CLS]) over the Top-32 L11 concepts **active at x** with w != 0 (:90-92,
   :153-158), class-specific weights `frozen_causal_weights.json` (scripts/run_token_test1000.py:179-184): SAE
   **pre-activations** (pre-TopK, pre-ReLU).  Margin root: `FrozenBert(concepts=None)` -> `margin_from_h` (:148-151).
5. **C-8** ("C" = round-1 group C, secant; "8" = v1 method 8 = feature paths = today's M6; C-6 = the same on method 6 / M5;
   scripts/run_token_round1.py:67-68; M8 in scripts/run_token_test1000.py:58).  It computes `TS.secant_frozen(fb, base)`
   (sfc_alti/token_sources.py:104-116) and ONE gradient of `chain_root(mode='linear')` x (x0 - base) (run_token_round1.py:
   261-266), base = x0 of the [MASK] baseline (token_sources.py:266-271).  Attention P and LN sigma = **arithmetic mean**
   of two real-model forwards (x0 and base, no SAE); GELU multiplier = **secant** (GELU(u) - GELU(u_b)) / (u - u_b); TopK
   active set, codes and SAE errors **at the clean x**.  One affine graph.  Not Idea 4: IFP averages gradients over m
   re-frozen graphs (mean of products != product of means, already for m = 2), re-freezes the TopK active sets and the
   errors at every point, and uses the zero baseline by default.
6. **Official evaluator.** `official_evaluate` (scripts/sfc_concept_ig_workflow.py:336; :345 is the payload line) calls the
   unmodified upstream `aupc.main` (scripts/official_comp_suff.py:55-75): bins 1/5/10/20/50 % of the content tokens
   (ceil), physical deletion with [CLS]/[SEP] re-added, predicted class (label -1, no labels used), Comp running minimum /
   Suff running maximum, score = sum of the five drops / 6 (official_comp_suff.py:93-110), max_len 200.
7. **Splits.** SAE training / discovery / causal selection: hash partitions of GLUE train.  Token-attribution dev:
   token_sources/v1 = 240 GLUE-validation rows without GLUE-test text overlap (scripts/run_token_sources.py:137-194), where
   C-8 was selected (v2_round1).  GLUE test first 1000: the ALTI protocol set, where the existing tables (Stage A, Part 1)
   were evaluated: not blind for the baselines, but no labels or test information enter any method.  GLUE test rows
   1000-1820: untouched (blind set).
"""


def csv_write(path, rows):
    """CSV with the union of the keys of all rows (wf.csv_write takes the first row's keys only)."""
    import csv, os
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def fmt(v, n=4):
    return '—' if v is None else f'{v:.{n}f}'


def ci(d, n=4):
    return f"{fmt(d['mean'], n)} [{fmt(d['ci_low'], n)}, {fmt(d['ci_high'], n)}]"


def aopc(curves):
    """Five-bin mean drop (= 6/5 x the official aggregation) per row."""
    return np.array([np.mean([c[0] - v for v in c[1:]]) for c in curves], float)


def condition_table(R, set_name, rows, conds, refs=()):
    keys = [c['key'] for c in conds]
    vals, keep = R.load_metrics(set_name, rows, keys)
    out = []
    for c in conds:
        k = c['key']
        r = dict(condition=X.label(c), key=k, method=c['method'], root=c['root'], m=c['m'], baseline=c['baseline'], rule=c['rule'], N=len(keep))
        if not keep:
            out.append(r); continue
        for kind, arr in (('comp', vals[k]['comp']), ('suff', vals[k]['suff']), ('aopc_comp', aopc([x['comp'] for x in vals[k]['curves']])),
                          ('aopc_suff', aopc([x['suff'] for x in vals[k]['curves']]))):
            b = X.boot(arr)
            r.update({kind: b['mean'], f'{kind}_ci_low': b['ci_low'], f'{kind}_ci_high': b['ci_high']})
        for ref in refs:
            if ref == k or ref not in vals:
                continue
            for kind in ('comp', 'suff'):
                d = vals[k][kind] - vals[ref][kind]
                b = X.boot(d)
                r.update({f'd_{kind}_vs_{ref}': b['mean'], f'd_{kind}_vs_{ref}_ci_low': b['ci_low'], f'd_{kind}_vs_{ref}_ci_high': b['ci_high'],
                          f'p_{kind}_vs_{ref}': X.wilcoxon_p(d)})
        sec = [read_json(R.row_dir(set_name, row) / 'scores' / f'{k}.json')['seconds'] for row in keep]
        r['seconds_per_example'] = float(np.mean(sec))
        out.append(r)
    return out, vals, keep


def table_md(tab, refs=(), ref_names=None):
    ref_names = ref_names or {}
    head = '| condition | N | Comp ↑ [95% CI] | Suff ↓ [95% CI] | AOPC-Comp | AOPC-Suff | ' + ''.join(
        f'ΔComp vs {ref_names.get(r, r)} (p) | ΔSuff vs {ref_names.get(r, r)} (p) | ' for r in refs) + 's / example |'
    L = [head, '|' + '---|' * (7 + 2 * len(refs))]
    for r in tab:
        if 'comp' not in r:
            continue
        cells = [r['condition'], str(r['N']), f"{fmt(r['comp'])} [{fmt(r['comp_ci_low'])}, {fmt(r['comp_ci_high'])}]",
                 f"{fmt(r['suff'])} [{fmt(r['suff_ci_low'])}, {fmt(r['suff_ci_high'])}]", fmt(r['aopc_comp']), fmt(r['aopc_suff'])]
        for ref in refs:
            for kind in ('comp', 'suff'):
                k = f'd_{kind}_vs_{ref}'
                cells.append('—' if k not in r else f"{fmt(r[k])} [{fmt(r[k + '_ci_low'])}, {fmt(r[k + '_ci_high'])}] (p={r['p_' + kind + '_vs_' + ref]:.3g})")
        cells.append(f"{r['seconds_per_example']:.3f}")
        L.append('| ' + ' | '.join(cells) + ' |')
    return L


def family_tests(vals, fam):
    rows = []
    for a, b, name in fam:
        for kind in ('comp', 'suff'):
            d = vals[a][kind] - vals[b][kind]
            bb = X.boot(d)
            rows.append(dict(comparison=name, metric=kind, a=a, b=b, mean_diff=bb['mean'], ci_low=bb['ci_low'], ci_high=bb['ci_high'],
                             p_raw=X.wilcoxon_p(d), better=(bb['mean'] > 0) if kind == 'comp' else (bb['mean'] < 0)))
    for r, p in zip(rows, X.holm([r['p_raw'] for r in rows])):
        r['p_holm'] = p
        r['significant'] = p < .05
    return rows


def family_md(rows):
    L = ['| comparison | metric | Δ mean (IFP − other) [95% CI] | Wilcoxon p | Holm p | direction |', '|---|---|---|---:|---:|---|']
    for r in rows:
        sig = 'significant ' if r['significant'] else 'n.s. '
        L.append(f"| {r['comparison']} | {r['metric'].capitalize()} | {fmt(r['mean_diff'])} [{fmt(r['ci_low'])}, {fmt(r['ci_high'])}] | "
                 f"{r['p_raw']:.3g} | {r['p_holm']:.3g} | {sig}{'IFP better' if r['better'] else 'IFP worse'} |")
    return L


def beats_row(rows, hyp):
    """Pre-registered 'beats' for one confirmatory hypothesis (rows of family_tests named '<H>: ...')."""
    r = {x['metric']: x for x in rows if x['comparison'].startswith(hyp + ':')}
    win = lambda x: x['significant'] and x['better']
    loss = lambda x: x['significant'] and not x['better']
    return bool((win(r['comp']) and not loss(r['suff'])) or (win(r['suff']) and not loss(r['comp'])))


def decision(rows):
    by = {(r['comparison'].split(' (')[0], r['metric']): r for r in rows}

    def beats(name):
        c, s = by[(name, 'comp')], by[(name, 'suff')]
        win = lambda r: r['significant'] and r['better']
        loss = lambda r: r['significant'] and not r['better']
        return (win(s) and not loss(c)) or (win(c) and not loss(s))
    ifull = [r for r in rows if r['comparison'].startswith('IFP vs IFull')]
    fp = not any(r['significant'] and not r['better'] for r in ifull)
    return dict(beats_M6=beats('IFP vs M6'), beats_C8=beats('IFP vs C-8'), feature_path_not_worse_than_IFull=fp,
                success=beats('IFP vs M6') and beats('IFP vs C-8') and fp)


def completeness_rows(R, set_name, rows, conds):
    out = []
    for c in conds:
        bkey = 'c8_mask' if c['method'] in ('C8', 'D8') else c['baseline']
        recs = []
        for row in rows:
            d = R.row_dir(set_name, row)
            p, q = d / 'scores' / f"{c['key']}.json", d / 'roots.json'
            if not p.exists() or not q.exists():
                continue
            roots = read_json(q).get(c['root'])
            if roots is None:
                continue
            s = read_json(p)['scores']
            rr = roots[bkey]
            rec = dict(key=c['key'], condition=X.label(c), sum_scores=float(np.sum(s[1:-1])))
            if c['root'] == 'concept':
                rec.update(delta_preact=rr['preact'][0] - rr['preact'][1], delta_topk=rr['topk'][0] - rr['topk'][1])
            else:
                rec.update(delta_preact=rr['margin'][0] - rr['margin'][1], delta_topk=rr['margin'][0] - rr['margin'][1])
            recs.append(rec)
        if recs:
            s = X.completeness_summary(recs, ('condition',))[0]
            out.append(s)
    return out


def completeness_md(rows):
    L = ['| condition | N | median abs(Σ / ΔR) (preact, primary) | median rel. gap (preact) | mean abs(Σ − ΔR) (preact) | median abs(Σ / ΔR) (TopK) |',
         '|---|---:|---:|---:|---:|---:|']
    for r in rows:
        L.append(f"| {r['condition']} | {r['n']} | {fmt(r['median_ratio_preact'], 3)} | {fmt(r['median_rel_gap_preact'], 3)} | "
                 f"{fmt(r['mean_abs_gap_preact'], 3)} | {fmt(r['median_ratio_topk'], 3)} |")
    return L


def locality(R, set_name, rows, conds):
    out = []
    for c in conds:
        rho = []
        for row in rows:
            d = R.row_dir(set_name, row)
            if not (d / 'locality.json').exists() or not (d / 'scores' / f"{c['key']}.json").exists():
                continue
            rec = read_json(d / 'scores' / f"{c['key']}.json")
            if rec['extra'].get('skipped'):
                continue
            v = X.spearman(rec['scores'], read_json(d / 'locality.json')['delete_drop'])
            if v is not None:
                rho.append(v)
        if rho:
            out.append(dict(condition=X.label(c), key=c['key'], n=len(rho), mean_spearman=float(np.mean(rho)), median_spearman=float(np.median(rho))))
    return out


def reference_check(R, set_name, rows):
    """Recomputed M5 / M6 / C-8 vs the saved existing runs (read only)."""
    checks = []
    if set_name == 'heldout':
        srcs = [('M5__concept', lambda r: R.set_dir / 'circuit_graphs' / 'v1' / 'tokens' / f"sample_{r['original_index']:05d}" / 'scores.json', 'graph_total', 'Stage A (circuit_graphs/v1)'),
                ('M6__concept', lambda r: R.set_dir / 'circuit_graphs' / 'v1' / 'tokens' / f"sample_{r['original_index']:05d}" / 'scores.json', 'graph_feature_paths', 'Stage A (circuit_graphs/v1)'),
                ('C8__concept', lambda r: R.set_dir / 'token_sources' / 'test1000_final' / 'rows' / f"sample_{r['original_index']:05d}" / 'scores.json', 'secant_feature_paths', 'token_sources/test1000_final (M8)')]
    else:
        f = lambda run: (lambda r: R.set_dir / 'token_sources' / run / 'rows' / r['sample_id'].replace(':', '_') / 'scores.json')
        srcs = [('M5__concept', f('v1'), 'graph_total', 'token_sources/v1'), ('M6__concept', f('v1'), 'graph_feature_paths', 'token_sources/v1'),
                ('C8__concept', f('v2_round1'), 'secant_feature_paths', 'token_sources/v2_round1'),
                ('D8__concept', f('v2_round1'), 'ig_ln_detached_feature_paths', 'token_sources/v2_round1')]
    for key, path, name, src in srcs:
        n, worst, bad, missing = 0, 0., 0, 0
        for row in rows:
            p, q = path(row), R.row_dir(set_name, row) / 'scores' / f'{key}.json'
            if not q.exists():
                continue
            if not p.exists():
                missing += 1; continue
            old = read_json(p)
            meth = old.get('methods', {}).get(name)
            if meth is None:
                missing += 1; continue
            new = read_json(q)['scores']
            if len(new) != len(meth['scores']):
                bad += 1; n += 1; continue
            dmax = float(np.max(np.abs(np.asarray(new) - np.asarray(meth['scores']))))
            worst, n = max(worst, dmax), n + 1
            bad += dmax >= 1e-5
        checks.append(dict(condition=key, source=src, method=name, rows_compared=n, rows_missing_in_source=missing, max_abs_diff=worst if n else None,
                           rows_with_diff_ge_1e5=bad))
    return checks


def build_report(R):
    rep = R.out / 'report'
    rep.mkdir(parents=True, exist_ok=True)
    L = ['# Idea 4: Integrated Feature-Path attribution (IFP): report', '',
         f'Run `{R.args.run_id}`, SAE set `{R.args.sae_set}`, Part-1 pipeline `{R.args.pipeline_run}`.  Output: `{R.out}`.', '',
         'Input space: the **embedding-layer output** x0 (word + position + segment embeddings after the embedding LayerNorm), as M5 / M6.  '
         'Only content rows are interpolated; [CLS] / [SEP] stay at x0 for every baseline (they score 0; the evaluator ignores them).', '',
         STEP0]
    # ---- sanity
    sp = R.out / 'sanity' / 'sanity.json'
    if sp.exists():
        L += [X.sanity_markdown(read_json(sp)).replace('# Idea 4: sanity checks (Step 2)', '## Sanity checks (Step 2)'), '']
    else:
        L += ['## Sanity checks', '', 'not run yet.', '']
    # ---- dev
    dev = R.dev_rows()
    info = read_json(R.out / 'dev' / 'rows.json')['info']
    L += ['## Development set', '', f"GLUE SST-2 validation: {info['n_validation']} rows; duplicates skipped {info['duplicates_skipped']}, "
          f"text overlap with GLUE test skipped {info['test_text_overlap_skipped']}, longer than {info['max_length']} tokens skipped "
          f"{info['longer_than_max_length_skipped']} -> **{info['n_rows']} dev rows** (of which in token_sources/v1: {info['in_token_sources_v1']}).", '']
    main, abl, curve = X.dev_conditions()
    refs = ('M6__concept', 'C8__concept')
    names = {'M6__concept': 'M6', 'C8__concept': 'C-8', 'M6__margin': 'M6', 'C8__margin': 'C-8'}
    tab, vals, keep = condition_table(R, 'dev', dev, main + abl, refs)
    csv_write(rep / 'dev_conditions.csv', tab)
    skipped = sum(1 for row in keep if read_json(R.row_dir('dev', row) / 'scores' / 'M6__concept.json')['extra'].get('skipped'))
    L += [f'### Dev: main conditions and ablations (concept root; {len(keep)} paired rows, {skipped} without an active concept: '
          'concept-root scores 0, kept as in the existing test-1000 tables)', ''] + table_md(tab, refs, names) + ['']
    abl_rows = []
    for title, ks in (('Baseline ablation (IFP-16, midpoint)', [X.cond('IFP', m=16, baseline=b)['key'] for b in ('zero', 'pad', 'mask')]),
                      ('Quadrature-rule ablation (IFP-16, zero baseline)', [X.cond('IFP', m=16, rule=r)['key'] for r in ('midpoint', 'left_riemann', 'right_riemann')])):
        L += [f'### {title}', '', '| condition | Comp | Suff | Comp − Suff | ΔComp vs default [CI] | ΔSuff vs default [CI] |', '|---|---:|---:|---:|---|---|']
        for k in ks:
            if k not in vals or not len(vals[k]['comp']):
                continue
            dc, ds = X.boot(vals[k]['comp'] - vals[ks[0]]['comp']), X.boot(vals[k]['suff'] - vals[ks[0]]['suff'])
            c, s = float(vals[k]['comp'].mean()), float(vals[k]['suff'].mean())
            abl_rows.append(dict(ablation=title, key=k, comp=c, suff=s, objective=c - s, d_comp=dc['mean'], d_comp_ci_low=dc['ci_low'], d_comp_ci_high=dc['ci_high'],
                                 d_suff=ds['mean'], d_suff_ci_low=ds['ci_low'], d_suff_ci_high=ds['ci_high']))
            L.append(f"| {k} | {fmt(c)} | {fmt(s)} | {fmt(c - s)} | {'—' if k == ks[0] else ci(dc)} | {'—' if k == ks[0] else ci(ds)} |")
        L.append('')
    csv_write(rep / 'dev_ablations.csv', abl_rows)
    # m curve
    cp = R.out / 'dev' / 'curve_rows.json'
    if cp.exists():
        sub = set(read_json(cp))
        crow = [r for r in dev if r['sample_id'] in sub]
        ctab, cvals, ckeep = condition_table(R, 'dev', crow, curve)
        comp = {r['condition']: r for r in completeness_rows(R, 'dev', ckeep, curve)}
        for r in ctab:
            r.update({k: comp.get(r['condition'], {}).get(k) for k in ('median_ratio_preact', 'median_rel_gap_preact')})
        csv_write(rep / 'dev_m_curve.csv', ctab)
        L += [f'### m curve (dev subset of {len(ckeep)} rows, zero baseline, midpoint)', '',
              '| method | m | Comp [95% CI] | Suff [95% CI] | AOPC-Comp | AOPC-Suff | median abs(Σ / ΔR) | s / example |', '|---|---:|---|---|---:|---:|---:|---:|']
        for r in ctab:
            if 'comp' in r:
                L.append(f"| {r['method']} | {r['m']} | {fmt(r['comp'])} [{fmt(r['comp_ci_low'])}, {fmt(r['comp_ci_high'])}] | "
                         f"{fmt(r['suff'])} [{fmt(r['suff_ci_low'])}, {fmt(r['suff_ci_high'])}] | {fmt(r['aopc_comp'])} | {fmt(r['aopc_suff'])} | "
                         f"{fmt(r['median_ratio_preact'], 3)} | {r['seconds_per_example']:.3f} |")
        L.append('')
    # ---- choice
    chp = R.out / 'frozen_choice.json'
    L += ['## Dev choice of m / baseline / rule (pre-registered rule, fixed before any dev result)', '',
          f"Rule: {X.SELECTION['objective']}; each factor one at a time ({X.SELECTION['combination']}); ties within "
          f"{X.SELECTION['tie_tolerance']} -> default / cheaper in the order m {X.SELECTION['m']['order']}, baseline "
          f"{X.SELECTION['baseline']['order']}, rule {X.SELECTION['rule']['order']}.", '']
    choice = None
    if chp.exists():
        ch = read_json(chp)
        choice = ch['choice']
        for f, dd in ch['details'].items():
            L.append(f"- {f}: " + ', '.join(f"{t['value']}: Comp {t['comp']:.4f} / Suff {t['suff']:.4f} / obj {t['objective']:.4f}" for t in dd['table'])
                     + f" -> **{dd['chosen']}**")
        L += ['', f"**Frozen choice: m = {choice['m']}, baseline = {choice['baseline']}, rule = {choice['rule']}** (frozen_choice.json).", '']
    else:
        L += ['not chosen yet.', '']
    gp = R.out / 'dev_gate.json'
    if gp.exists():
        g = read_json(gp)
        d = g['decision']
        L += ['## Automatic dev gate (go / no-go for the held-out run)', '', g['rule'] + '.', '',
              f"Dev ({g['n_rows']} rows): beats M6 {d['beats_M6']}, beats C-8 {d['beats_C8']}, not worse than IFull "
              f"{d['feature_path_not_worse_than_IFull']} -> **{'GO: held-out run' if g['go'] else 'NO-GO: held-out NOT run (test set untouched)'}**.", '']
    # ---- final sets
    decisions, confirm = {}, {}
    if choice:
        con, mar = X.final_conditions(choice)
        for set_name, rows, title in (('dev', dev, 'Dev at the chosen setting (descriptive; the setting was chosen here)'),
                                      ('heldout', R.test_rows(0, 1000), f'Held-out: {HELDOUT_LABEL}'),
                                      ('blind', None, 'Blind set (GLUE test rows 1000-1820)')):
            if set_name == 'blind':
                if not (R.out / 'blind' / 'started.json').exists():
                    L += [f'## {title}', '', 'Not run (config: configs/idea4_blind_sst2_test1000_1820.yaml; check: blind_check.json).', '']
                    continue
                bc = R.blind_config()
                rows = R.test_rows(bc['start'], bc['stop'])
            if set_name != 'dev' and not (R.out / set_name / 'started.json').exists():
                L += [f'## {title}', '', 'not run yet.', '']
                continue
            L += [f'## {title}', '']
            for root, conds in (('concept', con), ('margin', mar)):
                rr = (f'M6__{root}', f'C8__{root}')
                t, v, k = condition_table(R, set_name, rows, conds, rr)
                if not k:
                    L += [f'{root} root: no complete rows yet.', '']; continue
                csv_write(rep / f'{set_name}_{root}_table.csv', t)
                L += [f"### {'Concept root (main)' if root == 'concept' else 'Margin root (secondary)'}: {len(k)} paired rows", ''] + table_md(t, rr, names) + ['']
                ifp, fam = X.family(choice, root)
                fr = family_tests(v, fam)
                csv_write(rep / f'{set_name}_{root}_family.csv', fr)
                L += [f"**{'Primary' if root == 'concept' else 'Secondary'} Holm family** ({len(fr)} two-sided Wilcoxon signed-rank tests, Holm-corrected; "
                      f"bootstrap 95% CIs, {X.REPS:,} resamples)" + ('' if set_name != 'dev' else ' — descriptive on dev') + ':', ''] + family_md(fr) + ['']
                if root == 'concept':
                    dec = decision(fr)
                    decisions[set_name] = dec
                    cf = family_tests(v, X.confirm_family())
                    csv_write(rep / f'{set_name}_confirmatory_family.csv', cf)
                    hv = {h: beats_row(cf, h) for h, *_ in X.CONFIRMATORY['hypotheses']}
                    cl = {c: all(hv[h] for h in hs) for c, hs in X.CONFIRMATORY['claims'].items()}
                    confirm[set_name] = (hv, cl)
                    L += [f"**Confirmatory family** (pre-registered {X.CONFIRMATORY['written']}; {X.CONFIRMATORY['test']})"
                          + (' — descriptive on dev (the hypotheses were derived from dev)' if set_name == 'dev' else '') + ':', ''] + family_md(cf) + [
                          '', '| hypothesis | beats |', '|---|---|'] + [f"| {h}: {d} | **{hv[h]}** |" for h, _, _, d in X.CONFIRMATORY['hypotheses']] + [
                          '', '| claim | supported |', '|---|---|'] + [f'| {c} | **{v_}** |' for c, v_ in cl.items()] + ['']
                    # descriptive extras: [MASK]-baseline IFP next to C-8, D-8
                    mk = X.cond('IFP', m=choice['m'], baseline='mask', rule=choice['rule'])['key']
                    ex = []
                    for a, b, name in ((mk, 'C8__concept', 'IFP [mask] vs C-8 (same baseline)'), (ifp, 'D8__concept', 'IFP vs D-8'), (mk, ifp, 'IFP [mask] vs IFP (chosen)')):
                        if a in v and b in v and a != b:
                            for kind in ('comp', 'suff'):
                                d = v[a][kind] - v[b][kind]
                                ex.append(f"| {name} | {kind.capitalize()} | {ci(X.boot(d))} | {X.wilcoxon_p(d):.3g} |")
                    L += ['Descriptive (outside the Holm family):', '', '| comparison | metric | Δ mean [95% CI] | Wilcoxon p (raw) |', '|---|---|---|---:|'] + ex + ['']
            comp_rows = completeness_rows(R, set_name, rows, con + mar)
            csv_write(rep / f'{set_name}_completeness.csv', comp_rows)
            L += [f'### Completeness gap ({set_name}): Σ content scores vs real root(x) − root(b) of the method\'s own baseline', ''] + completeness_md(comp_rows) + ['']
            loc_rows = [r for r in rows if (R.row_dir(set_name, r) / 'locality.json').exists()]
            loc = locality(R, set_name, loc_rows, con)
            csv_write(rep / f'{set_name}_locality.csv', loc)
            L += [f'### Locality ({set_name}, {len(loc_rows)} rows): Spearman(token score, real margin drop when deleting only that token)', '',
                  '| condition | n | mean ρ | median ρ |', '|---|---:|---:|---:|'] + [f"| {r['condition']} | {r['n']} | {r['mean_spearman']:.3f} | {r['median_spearman']:.3f} |" for r in loc] + ['']
            chk = reference_check(R, set_name, rows)
            csv_write(rep / f'{set_name}_reference_check.csv', chk)
            L += [f'### Recomputed M5 / M6 / C-8 vs the saved existing runs ({set_name})', '',
                  '| condition | source | rows compared | missing in source | max abs diff | rows with diff ≥ 1e-5 |', '|---|---|---:|---:|---:|---:|']
            for c in chk:
                md = '—' if c['max_abs_diff'] is None else '%.2e' % c['max_abs_diff']
                L.append(f"| {c['condition']} | {c['source']} | {c['rows_compared']} | {c['rows_missing_in_source']} | {md} | {c['rows_with_diff_ge_1e5']} |")
            L.append('')
    # ---- decision rule
    L += ['## Decision rule (fixed before looking at held-out results)', '',
          'Idea 4 succeeds if IFP (dev-chosen setting) beats both M6 and C-8 on held-out Suff or Comp with Holm p < 0.05 without a '
          'significant loss on the other metric, and IFP is no worse than IFull at the same m (no significant loss on either metric).', '']
    if 'heldout' in decisions:
        d = decisions['heldout']
        L += [f"**On the {HELDOUT_LABEL} — PROVISIONAL** (final confirmation: the single blind run): beats M6: {d['beats_M6']}; beats C-8: "
              f"{d['beats_C8']}; no worse than IFull: {d['feature_path_not_worse_than_IFull']} -> **decision rule {'MET' if d['success'] else 'NOT MET'} (provisional)**.", '']
    if 'blind' in decisions:
        d = decisions['blind']
        L += [f"**Blind set (confirmatory)**: beats M6: {d['beats_M6']}; beats C-8: {d['beats_C8']}; no worse than IFull: "
              f"{d['feature_path_not_worse_than_IFull']} -> **decision rule {'MET' if d['success'] else 'NOT MET'}**.", '']
    if 'heldout' in confirm:
        hv, cl = confirm['heldout']
        L += ['## Confirmatory result on the held-out set (pre-registered after the dev gate, before the held-out run)', '',
              f'{HELDOUT_LABEL}; hypotheses fixed in run_idea4_ifp.py: CONFIRMATORY and stored in heldout/started.json.', '']
        L += [f"- {c}: **{'SUPPORTED' if v_ else 'NOT SUPPORTED'}**" for c, v_ in cl.items()] + ['']
    L += ['## Deviations from the spec and why', '',
          '- Input = embedding-layer output x0 (not the word embedding), so that m = 1 reproduces M5 / M6 exactly; pad / mask baselines are x0 of '
          'those ids at each content position (as C-8).  IG-m uses the same x0 space, baseline, alphas and root.',
          '- [CLS] / [SEP] rows are kept at x0 for every baseline, so they score exactly 0 (M5 / M6 give them <g, x0>); the evaluator never uses '
          'these two scores, so Comp / Suff are unaffected.  The m = 1 reproduction check compares content tokens.',
          '- The concept root uses SAE pre-activations (as the existing root); a concept inactive at some x(alpha) needs no special handling; its rate '
          'is reported (sanity check 5).',
          '- C-8 with the margin root did not exist; it is defined here (secant pooler tanh, layer-11 SAE spliced as in M6 margin).  D-8 is '
          'concept-root only, [MASK] baseline, 128 Gauss-Legendre nodes, exactly as round 1.',
          '- Rows without an active concept at CLS keep zero concept-root scores (as the existing test-1000 tables); they are paired and counted.',
          '- AOPC is reported as the five-bin mean drop (= 6/5 × the official aggregation, which is itself a bins AOPC).',
          '- m candidates for the selection are {8, 16} (the conditions of the main table); the m curve (1-32) is descriptive.', '']
    (rep / 'idea4_report.md').write_text('\n'.join(L), encoding='utf-8')
    X.say(f"REPORT {rep / 'idea4_report.md'}")
    print('\n'.join(L))
