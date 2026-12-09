#!/usr/bin/env python3
"""Experiment 5: Qualitative Case Study Extractor for Human-Readable SAE QK Feature Pairs.

1. Selects 3-5 diverse candidate samples from dev-128 (or test-256) containing rich linguistic cues
   (contrast: but/however/yet/although; negation: not/never/no/n't/without; strong sentiment)
   AND strong Stage 3 QK-only causal intervention effect.
2. Exports each candidate's Stage 1 Top-1 critical attention edge (l, h, q_token, k_token) and
   Stage 2 Top-3 feature pairs (i, j) with C_ij contribution.
3. Scans the corpus activations at the upstream SAE layer m = l - 1 to retrieve the Top-5
   highest-activating text snippets for every involved Query feature i and Key feature j,
   highlighting the exact triggering token and activation value in a publication-ready Markdown report.

Stages:
  sanity    first --sanity-rows (10) corpus rows, 2 cases -> sanity/passed.json + sanity_summary.md.
  evaluate  full --rows (128 dev or 256 test) corpus rows, --n-cases (5) -> evaluate/case_study_report.md.
"""
import argparse
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402
import run_deletion_split as RS                       # noqa: E402
import run_token_test1000 as T                        # noqa: E402
from sfc_alti.io_utils import read_json, write_json   # noqa: E402
from sfc_alti import qk_feature_interactions as QFI   # noqa: E402

STAGES = ['sanity', 'evaluate']
CONTRAST_RE = re.compile(r"\b(but|however|yet|although|though|despite|while|instead)\b", re.I)
NEGATION_RE = re.compile(r"\b(not|never|no|none|nothing|neither|nor|without|hardly|barely)\b|n't\b", re.I)

say = RS.say
rid = RS.rid


def linguistic_tags(text):
    tags = []
    if CONTRAST_RE.search(text):
        tags.append('contrast')
    if NEGATION_RE.search(text):
        tags.append('negation')
    if not tags:
        tags.append('sentiment')
    return tags


def format_snippet(tokens, trigger_pos, act_val, window=6):
    """Render a clean human-readable snippet around `trigger_pos`, highlighting the triggering token."""
    lo = max(0, trigger_pos - window)
    hi = min(len(tokens), trigger_pos + window + 1)
    parts = []
    for p in range(lo, hi):
        tok = tokens[p]
        if p == trigger_pos:
            parts.append(f"**{tok}** (`{act_val:.2f}`)")
        else:
            parts.append(tok)
    prefix = '... ' if lo > 0 else ''
    suffix = ' ...' if hi < len(tokens) else ''
    return prefix + ' '.join(parts) + suffix


def select_candidate_cases(records, n_cases=5):
    """Select diverse high-impact cases covering contrast, negation, and strong sentiment."""
    scored = []
    for rec in records:
        if rec.get('skipped_no_concepts'):
            continue
        s1_edges = rec['stage1'].get('top_edges', [])
        s2_edges = rec['stage2'].get('edges', [])
        cum = rec['stage3'].get('cumulative', {})
        if not s1_edges or not s2_edges or '1' not in cum:
            continue
        e0 = s1_edges[0]
        d0 = s2_edges[0]
        if len(d0.get('top_pairs', [])) < 3:
            continue
        dc1 = abs(float(cum['1']['top']['delta_concept'] or 0.0))
        dc10 = abs(float(cum.get('10', cum['1'])['top']['delta_concept'] or 0.0))
        dp1 = abs(float(cum['1']['top']['mean_delta_p'] or 0.0))
        tags = linguistic_tags(rec['text'])
        # Prefer strong K=1 causal impact + strong K=10 impact
        score = dc1 * 3.0 + dc10 + 0.1 * dp1
        scored.append(dict(rec=rec, tags=tags, score=score, dc1=dc1, dc10=dc10, dp1=dp1, e0=e0, d0=d0))

    scored.sort(key=lambda x: -x['score'])
    picked = []
    picked_ids = set()

    # First pick at least 1 contrast, 1 negation, 1 sentiment if available
    for want in ('contrast', 'negation', 'sentiment'):
        for item in scored:
            sid = item['rec']['sample_id']
            if sid in picked_ids:
                continue
            if want in item['tags']:
                picked.append(item)
                picked_ids.add(sid)
                break
        if len(picked) >= n_cases:
            break

    # Fill remaining slots by highest causal score
    for item in scored:
        if len(picked) >= n_cases:
            break
        sid = item['rec']['sample_id']
        if sid not in picked_ids:
            picked.append(item)
            picked_ids.add(sid)
    return picked


class Runner(RS.Runner):
    def identity_dict(self):
        a, c = self.args, self.common_identity()
        return dict(
            kind='qk_case_study',
            **c,
            source=a.source,
            qfi_run=a.qfi_run,
            rows=a.rows,
            sanity_rows=a.sanity_rows,
            n_cases=a.n_cases,
            top_snippets=a.top_snippets,
            lam=a.lam,
        )

    def corpus_rows(self, limit):
        if self.args.source == 'dev128':
            return self.rows(limit)
        all_test = T.Runner.test_rows(self)
        rng = np.random.default_rng(int(self.args.sample_seed))
        n = min(int(self.args.rows), len(all_test))
        pick = sorted(int(i) for i in rng.choice(len(all_test), size=n, replace=False))
        return [all_test[i] for i in pick][:limit]

    def load_or_compute_qfi(self, row, cache_stage):
        """Reuse cached qk_feat_inter_v1 / qk_shuffled_v1 record if available; else compute on the fly."""
        qfi_dir = self.set_dir / 'token_sources' / self.args.qfi_run
        for st in ('evaluate', 'sanity'):
            p = qfi_dir / st / 'rows' / rid(row) / 'record.json'
            if p.exists():
                rec = read_json(p)
                if not rec.get('skipped_no_concepts') and 'stage1' in rec:
                    rec['text'] = row['text']
                    return rec

        local_p = self.out / cache_stage / 'qfi_cache' / rid(row) / 'record.json'
        if local_p.exists():
            rec = read_json(local_p)
            rec['text'] = row['text']
            return rec

        fb, _, batch = self.graphs(row)
        if not fb.concepts:
            rec = dict(sample_id=row['sample_id'], text=row['text'], skipped_no_concepts=True)
        else:
            rec = QFI.row_analysis(
                fb,
                root='concept',
                lam=self.args.lam,
                top_edges=10,
                top_heads=5,
                top_pairs=10,
                ks=(1, 10),
                n_rand=2,
                pad_token_id=self.tokenizer.pad_token_id,
                seed=20261201,
            )
            rec['sample_id'] = row['sample_id']
            rec['text'] = row['text']
            rec['tokens'] = self.tokenizer.convert_ids_to_tokens(batch['input_ids'][0].tolist())
            rec['skipped_no_concepts'] = False
        local_p.parent.mkdir(parents=True, exist_ok=True)
        write_json(local_p, rec)
        return rec

    def collect_feature_snippets(self, rows, target_feats_by_layer, top_k=5):
        """Scan corpus rows to find Top-k highest-activating token snippets for each (sae_layer, feat_id)."""
        # heap-like list per (sae_layer, feat_id)
        hits = {(l, f): [] for l, fset in target_feats_by_layer.items() for f in fset}
        needed_layers = sorted(target_feats_by_layer.keys())
        if not needed_layers:
            return hits

        for row in rows:
            fb, _, batch = self.graphs(row)
            toks = self.tokenizer.convert_ids_to_tokens(batch['input_ids'][0].tolist())
            vm = fb.batch['attention_mask'][0].bool().detach().cpu().tolist()
            with torch.no_grad():
                for l in needed_layers:
                    z = fb.saes[l].encode(fb.h[l])  # [T, d_sae]
                    for f in target_feats_by_layer[l]:
                        col = z[:, f].detach().cpu().tolist()
                        # Take the strongest valid position in this sentence so snippets come from diverse sentences
                        best_pos = -1
                        best_val = 0.0
                        for pos, val in enumerate(col):
                            if vm[pos] and val > best_val:
                                best_val = float(val)
                                best_pos = pos
                        if best_pos >= 0 and best_val > 0.0:
                            hits[(l, f)].append(dict(
                                sample_id=row['sample_id'],
                                token=toks[best_pos],
                                pos=best_pos,
                                act=best_val,
                                snippet=format_snippet(toks, best_pos, best_val),
                                text=row['text'],
                            ))

        for k in hits:
            hits[k].sort(key=lambda x: -x['act'])
            hits[k] = hits[k][: int(top_k)]
        return hits

    def run_extraction(self, stage_name, limit, n_cases):
        rows = self.corpus_rows(limit)
        t0 = time.time()
        records = []
        for idx, row in enumerate(rows, 1):
            rec = self.load_or_compute_qfi(row, stage_name)
            records.append(rec)
            if idx % 32 == 0 or idx == len(rows):
                say(f'{stage_name.upper()} loaded/computed QFI {idx}/{len(rows)}')

        picked = select_candidate_cases(records, n_cases=n_cases)
        target_feats_by_layer = {}
        for item in picked:
            sae_layer = int(item['e0']['layer']) - 1  # Stage 2 decomposes layer l using SAE layer m = l - 1
            for p in item['d0']['top_pairs'][:3]:
                target_feats_by_layer.setdefault(sae_layer, set()).add(int(p['q_feat']))
                target_feats_by_layer.setdefault(sae_layer, set()).add(int(p['k_feat']))

        say(f'Scanning {len(rows)} corpus rows for {sum(len(v) for v in target_feats_by_layer.values())} unique SAE features...')
        hits = self.collect_feature_snippets(rows, target_feats_by_layer, top_k=self.args.top_snippets)

        cases_out = []
        for rank_idx, item in enumerate(picked, 1):
            rec = item['rec']
            e0 = item['e0']
            d0 = item['d0']
            toks = rec['tokens']
            sae_layer = int(e0['layer']) - 1
            pairs_out = []
            for p in d0['top_pairs'][:3]:
                qf = int(p['q_feat'])
                kf = int(p['k_feat'])
                pairs_out.append(dict(
                    q_feat=qf,
                    k_feat=kf,
                    q_act=float(p['q_act']),
                    k_act=float(p['k_act']),
                    c_ij=float(p['c_ij']),
                    c_over_abs_scentered=(float(p['c_ij']) / abs(float(d0['s_centered_clean']))) if abs(float(d0['s_centered_clean'])) > 1e-6 else None,
                    q_top_snippets=hits.get((sae_layer, qf), []),
                    k_top_snippets=hits.get((sae_layer, kf), []),
                ))
            cum = rec['stage3']['cumulative']
            cases_out.append(dict(
                rank=rank_idx,
                sample_id=rec['sample_id'],
                text=rec['text'],
                tags=item['tags'],
                pred_class=rec['stage3']['ref_pred'],
                ref_concept=rec['stage3']['ref_concept'],
                ref_margin=rec['stage3']['ref_margin'],
                k1_effect=cum['1']['top'],
                k10_effect=cum.get('10', cum['1'])['top'],
                top1_edge=dict(
                    attn_layer=int(e0['layer']),
                    sae_layer=sae_layer,
                    head=int(e0['head']),
                    q_pos=int(e0['q_pos']),
                    k_pos=int(e0['k_pos']),
                    q_token=toks[int(e0['q_pos'])],
                    k_token=toks[int(e0['k_pos'])],
                    loading=float(e0['loading']),
                    attn_weight=float(e0['attn_weight']),
                    s_clean=float(d0['s_clean']),
                    s_centered_clean=float(d0['s_centered_clean']),
                    ff_centered_abs_share=float(d0['centered_shares']['ff_abs_share']),
                ),
                top3_pairs=pairs_out,
            ))

        elapsed = time.time() - t0
        return dict(
            identity=self.id_hash,
            source=self.args.source,
            corpus_rows=len(rows),
            n_cases=len(cases_out),
            elapsed_seconds=elapsed,
            cases=cases_out,
        )

    def stage_sanity(self):
        data = self.run_extraction('sanity', self.args.sanity_rows, min(2, self.args.n_cases))
        n_feats_total = sum(2 * len(c['top3_pairs']) for c in data['cases'])
        n_feats_with_snips = sum(
            (1 if p['q_top_snippets'] else 0) + (1 if p['k_top_snippets'] else 0)
            for c in data['cases'] for p in c['top3_pairs']
        )
        passed = (len(data['cases']) >= 1) and (n_feats_total > 0) and (n_feats_with_snips == n_feats_total)
        res = dict(
            identity=self.id_hash,
            corpus_rows=data['corpus_rows'],
            n_cases=data['n_cases'],
            n_feats_total=n_feats_total,
            n_feats_with_snips=n_feats_with_snips,
            elapsed_seconds=data['elapsed_seconds'],
            passed=passed,
        )
        d = self.out / 'sanity'
        d.mkdir(parents=True, exist_ok=True)
        write_json(d / 'summary.json', res)
        write_json(d / 'case_study.json', data)
        (d / 'sanity_summary.md').write_text(sanity_markdown(res), encoding='utf-8')
        if passed:
            write_json(d / 'passed.json', dict(identity=self.id_hash, written_unix=time.time()))
        say(f"SANITY {'PASSED' if passed else 'FAILED'}: {data['n_cases']} cases, {n_feats_with_snips}/{n_feats_total} features with snippets")
        if not passed:
            raise SystemExit('Case study sanity failed; see sanity/sanity_summary.md')

    def stage_evaluate(self):
        self.require('sanity')
        data = self.run_extraction('evaluate', self.args.rows, self.args.n_cases)
        d = self.out / 'evaluate'
        d.mkdir(parents=True, exist_ok=True)
        write_json(d / 'case_study.json', data)
        md = case_study_markdown(data)
        (d / 'case_study_report.md').write_text(md, encoding='utf-8')
        (d / 'summary.md').write_text(md, encoding='utf-8')
        write_json(
            d / 'complete.json',
            dict(
                identity=self.id_hash,
                written_unix=time.time(),
                n_cases=data['n_cases'],
                sample_ids=[c['sample_id'] for c in data['cases']],
            ),
        )
        say(f"EVALUATE complete: wrote {d / 'case_study_report.md'} ({data['n_cases']} cases)")


def sanity_markdown(res):
    L = [
        '# Experiment 5 — Qualitative Case Study Extractor: sanity checks',
        '',
        f"Corpus rows scanned: {res['corpus_rows']}, cases extracted: {res['n_cases']}.",
        '',
        '| check | observed | limit | passed |',
        '|---|---|---|---|',
        f"| extracted cases >= 1 | {res['n_cases']} | >= 1 | {'yes' if res['n_cases'] >= 1 else 'NO'} |",
        f"| every involved feature has Top-k snippets | {res['n_feats_with_snips']} / {res['n_feats_total']} | all | {'yes' if res['n_feats_with_snips'] == res['n_feats_total'] and res['n_feats_total'] > 0 else 'NO'} |",
        '',
        f"**Sanity passed: {res['passed']}**",
        '',
        f"Elapsed: {res['elapsed_seconds']:.1f} s.",
    ]
    return '\n'.join(L) + '\n'


def case_study_markdown(data):
    L = [
        '# Experiment 5: Qualitative Case Studies of SAE QK Feature-Pair Circuits',
        '',
        f"Corpus: `{data['source']}` ({data['corpus_rows']} rows scanned for Top-activating feature snippets). Cases: {data['n_cases']}.",
        '',
    ]
    for c in data['cases']:
        e = c['top1_edge']
        k1 = c['k1_effect']
        k10 = c['k10_effect']
        pred_lbl = 'Positive (1)' if c['pred_class'] == 1 else 'Negative (0)'
        L += [
            '---',
            f"## Case {c['rank']}: `{c['sample_id']}` ({', '.join(c['tags'])})",
            '',
            f"> **Text**: {c['text']}",
            '',
            f"- **Prediction**: {pred_lbl} | clean $R_{{\\text{{concept}}}} = {c['ref_concept']:.3f}$, $R_{{\\text{{margin}}}} = {c['ref_margin']:.3f}$",
            f"- **Stage 3 QK-only Intervention**:",
            f"  - $K=1$ edge: $\\Delta P = {k1['mean_delta_p']:+.4f}$, $\\Delta R_{{\\text{{concept}}}} = {k1['delta_concept']:+.4f}$, $\\Delta R_{{\\text{{margin}}}} = {k1['delta_margin']:+.4f}$",
            f"  - $K=10$ edges: $\\Delta P = {k10['mean_delta_p']:+.4f}$, $\\Delta R_{{\\text{{concept}}}} = {k10['delta_concept']:+.4f}$, $\\Delta R_{{\\text{{margin}}}} = {k10['delta_margin']:+.4f}$",
            f"- **Stage 1 Top-1 Critical Edge**: Layer `L{e['attn_layer']}` Head `H{e['head']}`: "
            f"`{e['q_token']}` (pos {e['q_pos']}) $\\rightarrow$ `{e['k_token']}` (pos {e['k_pos']}) "
            f"| $L = {e['loading']:.4f}$, $P = {e['attn_weight']:.4f}$, $\\tilde{{s}}_h = {e['s_centered_clean']:+.3f}$, "
            f"Feature-Feature share = `{e['ff_centered_abs_share']:.1%}` (upstream SAE Layer `L{e['sae_layer']}`)",
            '',
            '### Stage 2 Top-3 Supporting QK Feature Pairs ($C_{ij}$)',
            '',
            '| rank | Query feat ($i$, L{sl}) | Key feat ($j$, L{sl}) | $a_i$ | $a_j$ | $C_{ij}$ | $C_{ij} / |\\tilde{s}_h|$ |'.replace('{sl}', str(e['sae_layer'])),
            '|---:|---:|---:|---:|---:|---:|---:|',
        ]
        for pidx, p in enumerate(c['top3_pairs'], 1):
            ratio = f"{p['c_over_abs_scentered']:.2%}" if p['c_over_abs_scentered'] is not None else '—'
            L.append(
                f"| {pidx} | `F{p['q_feat']}` | `F{p['k_feat']}` | {p['q_act']:.2f} | {p['k_act']:.2f} | "
                f"{p['c_ij']:+.4f} | {ratio} |"
            )

        # Deduplicate features within this case for crisp snippet display
        seen_f = {}
        for p in c['top3_pairs']:
            seen_f.setdefault(('Query', p['q_feat']), p['q_top_snippets'])
            seen_f.setdefault(('Key', p['k_feat']), p['k_top_snippets'])

        L += ['', f"### Top-Activating Corpus Snippets (SAE Layer `L{e['sae_layer']}`)", '']
        for (role, fid), snips in seen_f.items():
            L.append(f"- **{role} Feature `L{e['sae_layer']}.F{fid}`** *(Label: `TODO`)*:")
            for sidx, s in enumerate(snips, 1):
                L.append(f"  {sidx}. `{s['sample_id']}` — {s['snippet']}")
        L.append('')
    return '\n'.join(L) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', default='sst2', choices=['sst2', 'imdb'])
    p.add_argument('--sae-set', default='topk_k64_x16')
    p.add_argument('--pipeline-run', default='v1')
    p.add_argument('--stage-a-run', default='v1')
    p.add_argument('--dev-source-rows', default='v1')
    p.add_argument('--diag-run', default='qk_diag_v1')
    p.add_argument('--qfi-run', default='qk_feat_inter_v1')
    p.add_argument('--source', choices=('dev128', 'test256'), default='dev128')
    p.add_argument('--run-id', default='qk_case_study_v1')
    p.add_argument('--stage', choices=STAGES, required=True)
    p.add_argument('--rows', type=int, default=128)
    p.add_argument('--sanity-rows', type=int, default=10)
    p.add_argument('--sample-seed', type=int, default=20261201)
    p.add_argument('--n-cases', type=int, default=5)
    p.add_argument('--top-snippets', type=int, default=5)
    p.add_argument('--lam', type=float, default=1e-6)
    p.add_argument('--exactness-tolerance', type=float, default=1e-4)
    p.add_argument('--device', default='auto')
    args = p.parse_args()
    from sfc_alti.imdb_compat import activate_dataset
    activate_dataset(args.dataset)
    runner = Runner(args)
    say(f'===== stage {args.stage} =====')
    began = time.time()
    getattr(runner, f'stage_{args.stage}')()
    say(f'stage {args.stage} done in {time.time() - began:.0f} s')


if __name__ == '__main__':
    main()
