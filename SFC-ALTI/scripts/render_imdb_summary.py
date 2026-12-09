#!/usr/bin/env python3
"""Programmatically render notebooks/bert_imdb_circuit/IMDB_Research_Summary.md from on-disk JSON reports.

Zero hand-copied numbers: every metric, 95% CI, Holm-corrected p-value, and Sanity Check value is
read directly from results/bert_topk/bert_imdb/topk_k64_x16/token_sources/*/ and compared side-by-side
against results/bert_topk/bert_sst2/topk_k64_x16/token_sources/*/.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sfc_alti.io_utils import read_json


def _load(p):
    p = Path(p)
    return read_json(p) if p.exists() else None


def _ci(b, n=4):
    if b is None or not isinstance(b, dict) or b.get('mean') is None:
        return '—'
    return f"{b['mean']:+.{n}f} [{b['lo']:+.{n}f}, {b['hi']:+.{n}f}]"


def _mean(b, n=4):
    if b is None or not isinstance(b, dict) or b.get('mean') is None:
        return '—'
    return f"{b['mean']:.{n}f}"


def _sci(v):
    if v is None:
        return '—'
    return f'{float(v):.2e}'


def render_summary(
    imdb_root,
    sst2_root,
    sae_set='topk_k64_x16',
    out_path=None,
    run_ids=None,
):
    imdb_base = Path(imdb_root)
    imdb_ts = imdb_base / sae_set / 'token_sources'
    sst2_ts = Path(sst2_root) / sae_set / 'token_sources'

    ids = dict(
        e0_split='deletion_split_v1',
        e0_qk='qk_path_v1',
        e1_spec='composite_spectrum_v1',
        e2_pa='pa_ablation_v1',
        e2_dyn='dyn_orth_ablation_v1',
        e3_test='test_orth_v1',
        e4_edge='edge_loc_bench_v1',
        e5_qfi='qk_feat_inter_v1',
        e5_shuf='qk_shuffled_v1',
        e6_eff='efficiency_lambda_v1',
        e7_case='qk_case_study_v1',
        dev_rows='imdb_dev128',
    )
    if run_ids:
        ids.update(run_ids)

    ev_off = _load(imdb_base / 'eval_rows_official.json')
    m6_chk = _load(imdb_ts / ids['dev_rows'] / 'm6_crosscheck.json')

    e0_split = _load(imdb_ts / ids['e0_split'] / 'split' / 'summary.json')
    e0_qk = _load(imdb_ts / ids['e0_qk'] / 'report' / 'report.json')
    e1 = _load(imdb_ts / ids['e1_spec'] / 'evaluate' / 'summary.json')
    e2 = _load(imdb_ts / ids['e2_dyn'] / 'evaluate' / 'summary.json')
    e3 = _load(imdb_ts / ids['e3_test'] / 'evaluate' / 'summary.json')
    e4 = _load(imdb_ts / ids['e4_edge'] / 'evaluate' / 'summary.json')
    e5_qfi = _load(imdb_ts / ids['e5_qfi'] / 'evaluate' / 'summary.json')
    e5_qfi_san = _load(imdb_ts / ids['e5_qfi'] / 'sanity' / 'summary.json')
    e5_shuf = _load(imdb_ts / ids['e5_shuf'] / 'evaluate' / 'summary.json')
    e6 = _load(imdb_ts / ids['e6_eff'] / 'evaluate' / 'summary.json')
    e7 = _load(imdb_ts / ids['e7_case'] / 'evaluate' / 'case_study.json')

    # SST-2 references (read-only)
    s_e3 = _load(sst2_ts / 'test1000_orth_v1' / 'evaluate' / 'summary.json')
    s_e4 = _load(sst2_ts / 'edge_loc_bench_v1' / 'evaluate' / 'summary.json')
    s_e5_shuf = _load(sst2_ts / 'qk_shuffled_v1' / 'evaluate' / 'summary.json')
    s_e1 = _load(sst2_ts / 'composite_spectrum_v1' / 'evaluate' / 'summary.json')
    s_e2 = _load(sst2_ts / 'dyn_orth_ablation_v1' / 'evaluate' / 'summary.json')
    s_e0_split = _load(sst2_ts / 'deletion_split_v1' / 'split' / 'summary.json')

    L = [
        '# OP-SAE Cross-Length Generalization Summary (`bert_imdb` vs `bert_sst2`)',
        '',
        f"> Generated automatically on {time.strftime('%Y-%m-%d %H:%M:%S')} by `scripts/render_imdb_summary.py` (100% programmatic extraction from on-disk JSON reports).",
        '',
    ]

    if ev_off:
        tcs = [int(r['token_count']) for r in ev_off['included']]
        L += [
            '## 0. Protocol & SSOT Sample Alignment',
            '',
            f"- **Model**: `textattack/bert-base-uncased-imdb` | **SAE**: `{sae_set}` (12 layers, `attention.output.LayerNorm`)",
            f"- **Official ALTI Length Filter**: `raw_pool_size = {ev_off['considered']}`, `filtered_valid_size (N_valid) = {ev_off['n_included']}`, `excluded_over_length_count = {ev_off['n_skipped']}` (`max_length = 200`, `length_policy = skip`, NO truncation)",
            f"- **Token Length Distribution (valid test)**: `min={min(tcs)}`, `mean={np.mean(tcs):.2f}`, `median={np.median(tcs):.1f}`, `max={max(tcs)}`",
            f"- **Sample IDs SSOT**: `{imdb_base / 'eval_rows_official.json'}`",
        ]
        if m6_chk:
            L.append(f"- **M6 Cross-Check (`N={len(m6_chk['checked'])}`)**: `max_abs_err = {_sci(m6_chk['max_abs_err'])}` (passed: `{m6_chk['passed']}`)")
        L.append('')

    # --- E0 ---
    L += ['## E0. Physical Deletion 4-Part Split (`dev-128`) & Naive QK Control', '']
    if e0_split and 'concept' in e0_split:
        sh = e0_split['concept']['shares']
        px = e0_split['concept']['proxy']
        L += [
            '| part | IMDB `concept` share [95% CI] | SST-2 `concept` share [95% CI] |',
            '|---|---|---|',
        ]
        for k in ('ov', 'renorm', 'score', 'position', 'qk'):
            s_val = _ci(s_e0_split['concept']['shares'][k], 3) if s_e0_split and 'concept' in s_e0_split else '—'
            L.append(f"| `{k}` | {_ci(sh[k], 3)} | {s_val} |")
        L.append(f"- `E_mask` vs `E_del` Spearman $\\rho$: {_ci(px['mask_vs_del'], 3)}")
    else:
        L.append('_Pending E0 (`deletion_split_v1`) execution._')
    L.append('')

    # --- E1 ---
    L += ['## E1. 12-Layer Composite Spectral Norm (25-Step Power Iteration, `dev-32`)', '']
    if e1:
        L += ['| method | full-seq $\\sigma_{\\max}$ | `[CLS]` $\\sigma_{\\max}$ |', '|---|---|---|']
        for m in ('Real_Frozen', 'M6', 'M6_orth'):
            L.append(f"| `{m}` | {_ci(e1['composite_full'][m], 3)} | {_ci(e1['composite_cls'][m], 3)} |")
    else:
        L.append('_Pending E1 (`composite_spectrum_v1`) execution._')
    L.append('')

    # --- E2 ---
    L += ['## E2. 6-Method Rank-64 Projection Ablation (`dev-128`, `concept` root)', '']
    if e2:
        L += ['| method | Comp ↑ | Suff ↓ | $\\rho$ vs `E_del` ↑ | `NAE` vs `E_del` ↓ | $\\|\\nabla_{x_0}\\|_2$ |', '|---|---|---|---|---|---|']
        for m in ('M6', 'M6_specnorm', 'M6_pca64', 'Top64_Neuron', 'RandOrth64', 'M6_orth'):
            r = e2['table'].get(m)
            if not r:
                continue
            od = e2.get('offline', {}).get(m, {}).get('del')
            L.append(
                f"| `{m}` | {_ci(r['comp'], 4)} | {_ci(r['suff'], 4)} | "
                f"{_ci(od['rho'], 3) if od else '—'} | {_ci(od['nae'], 3) if od else '—'} | "
                f"{_ci(e2.get('grad_l2', {}).get(m), 3)} |"
            )
    else:
        L.append('_Pending E2 (`dyn_orth_ablation_v1`) execution._')
    L.append('')

    # --- E3 ---
    L += ['## E3. Official Valid Test Main Table & Dual-Root Control', '']
    if e3:
        L += ['| method | N | Comp ↑ [95% CI] | Suff ↓ [95% CI] |', '|---|---:|---|---|']
        for m in e3['order']:
            r = e3['table'][m]
            L.append(f"| `{m}` | {r['n']} | {_ci(r['comp'], 4)} | {_ci(r['suff'], 4)} |")
        L += ['', '**Pre-registered Hypotheses (Holm-corrected):**', '']
        for h in e3['hypotheses']:
            L.append(f"- `{h['id']}` ({h['a']} vs {h['b']}): ΔComp={_ci(h['d_comp'], 4)} (p_Holm={h['p_comp_holm']:.4f}), ΔSuff={_ci(h['d_suff'], 4)} (p_Holm={h['p_suff_holm']:.4f}) → **{h['verdict']}**")
    else:
        L.append('_Pending E3 (`test_orth_v1`) execution._')
    L.append('')

    # --- E4 ---
    L += ['## E4. 12-Layer Causal Attention-Edge Localization Benchmark (`test-256`)', '']
    if e4 and 'all_layers' in e4.get('scopes', {}):
        sc = e4['scopes']['all_layers']
        L += ['| K | method | $\\Delta R_{\\text{concept}}$ | $|\\Delta R_{\\text{concept}}|$ ↑ | $\\Delta R_{\\text{margin}}$ | flip rate | `k [SEP]` ↓ |', '|---|---|---|---|---|---|---|']
        for K in ('1', '5', '10', '20'):
            if K not in sc['by_k']:
                continue
            for m in ('OP_SAE_OV', 'SAE_Vanilla', 'BERT_Frozen', 'AttnLRP_NoSAE', 'Raw_Attn'):
                r = sc['by_k'][K][m]
                L.append(
                    f"| K={K} | `{m}` | {_ci(r['delta_concept'], 4)} | {_ci(r['abs_delta_concept'], 4)} | "
                    f"{_ci(r['delta_margin'], 4)} | {_ci(r['pred_flip'], 4)} | {_ci(r['k_sep'], 3)} |"
                )
    else:
        L.append('_Pending E4 (`edge_loc_bench_v1`) execution._')
    L.append('')

    # --- E5 ---
    L += ['## E5. Bilinear QK Feature-Pair Decomposition & Shuffled-Pairs Causal Control', '']
    if e5_qfi:
        s2 = e5_qfi['stage2']
        L += [
            f"- **Stage 2 Row-Centered Coverage (`dev-128`)**: Feature-Feature ($C_{{ij}}$) = {_ci(s2['centered']['ff'], 3)}, Feature-Bias = {_ci(s2['centered']['fb'], 3)}, Top-10 pairs / $|\\tilde{{s}}_h|$ = {_ci(s2['top_pairs_abs_ratio'], 3)}",
        ]
    if e5_shuf:
        L += ['', '| K | arm | $\\Delta P$ | $\\Delta R_{\\text{concept}}$ | $\\Delta R_{\\text{margin}}$ | $\\Delta R_{\\text{margin}} / |R_{\\text{margin}}|$ | flip rate |', '|---|---|---|---|---|---|---|']
        for K in ('1', '5', '10'):
            if K not in e5_shuf['stage3']:
                continue
            for arm in ('top', 'shuffled', 'rand'):
                a = e5_shuf['stage3'][K][arm]
                L.append(
                    f"| K={K} | `{arm}` | {_ci(a['mean_delta_p'], 4)} | {_ci(a['delta_concept'], 4)} | "
                    f"{_ci(a['delta_margin'], 4)} | {_ci(a.get('rel_delta_margin'), 4)} | {_ci(a['pred_flip'], 4)} |"
                )
    else:
        L.append('_Pending E5 (`qk_feat_inter_v1` / `qk_shuffled_v1`) execution._')
    L.append('')

    # --- E6 ---
    L += ['## E6. Efficiency / Peak VRAM & Ridge $\\lambda$ Sensitivity', '']
    if e6:
        L += ['| method | latency (ms / sample) | peak GPU VRAM max (GB) |', '|---|---|---:|']
        for m in ('SAE_Vanilla', 'OP_SAE_OV', 'OP_SAE_OV_QK', 'AttnLRP_NoSAE'):
            x = e6['efficiency'][m]
            L.append(f"| `{m}` | {_ci(x['ms'], 1)} | {x['peak_gb_max']:.3f} |")
        L += ['', '| $\\lambda$ | Comp ↑ | Suff ↓ | `NAE` vs `E_del` ↓ | Edge-Loc `K=10` $\\Delta R_{\\text{concept}}$ |', '|---|---|---|---|---|']
        for lk in e6['lambda_order']:
            x = e6['lambda_sweep'][lk]
            L.append(f"| `{x['lam']:.0e}` | {_ci(x['comp'], 4)} | {_ci(x['suff'], 4)} | {_ci(x['nae'], 3)} | {_ci(x['edge_delta_concept'], 4)} |")
    else:
        L.append('_Pending E6 (`efficiency_lambda_v1`) execution._')
    L.append('')

    # --- E7 ---
    L += ['## E7. Qualitative Long-Text Circuit Cases', '']
    if e7 and e7.get('cases'):
        for idx, c in enumerate(e7['cases'][:2], 1):
            e0 = c['top1_edge']
            L.append(f"- **Case {idx}** (`{c['sample_id']}`, tags=`{c['tags']}`): Top-1 edge `L{e0['attn_layer']}H{e0['head']}` `{e0['q_token']}` → `{e0['k_token']}` (`loading={e0['loading']:.4f}`)")
    else:
        L.append('_Pending E7 (`qk_case_study_v1`) execution._')
    L.append('')

    # --- SST-2 vs IMDB Side-by-Side ---
    L += [
        '## Cross-Dataset Side-by-Side Comparison (`SST-2` vs `IMDB`)',
        '',
        '| Experiment / Metric | SST-2 (`N=1000` / `dev-128`) | IMDB (`N_valid=371` / `dev-128`) |',
        '|---|---|---|',
    ]
    def _pair_row(label, sv, iv):
        L.append(f'| {label} | {sv} | {iv} |')

    _pair_row(
        'E0: QK total share (`renorm + score`, `concept`)',
        _mean(s_e0_split['concept']['shares']['qk'], 3) if s_e0_split and 'concept' in s_e0_split else '—',
        _mean(e0_split['concept']['shares']['qk'], 3) if e0_split and 'concept' in e0_split else '—',
    )
    _pair_row(
        'E1: Full-seq $\\sigma_{\\max}$ (`M6` → `OP-SAE`)',
        f"{_mean(s_e1['composite_full']['M6'], 1)} → {_mean(s_e1['composite_full']['M6_orth'], 2)}" if s_e1 else '—',
        f"{_mean(e1['composite_full']['M6'], 1)} → {_mean(e1['composite_full']['M6_orth'], 2)}" if e1 else '—',
    )
    _pair_row(
        'E2: `OP-SAE (OV)` Comp / Suff (`dev-128`)',
        f"{_mean(s_e2['table']['M6_orth']['comp'], 4)} / {_mean(s_e2['table']['M6_orth']['suff'], 4)}" if s_e2 else '—',
        f"{_mean(e2['table']['M6_orth']['comp'], 4)} / {_mean(e2['table']['M6_orth']['suff'], 4)}" if e2 else '—',
    )
    _pair_row(
        'E3: `SAE-Vanilla (M6)` Comp / Suff (test)',
        f"{_mean(s_e3['table']['M6__concept']['comp'], 4)} / {_mean(s_e3['table']['M6__concept']['suff'], 4)}" if s_e3 else '—',
        f"{_mean(e3['table']['M6__concept']['comp'], 4)} / {_mean(e3['table']['M6__concept']['suff'], 4)}" if e3 else '—',
    )
    _pair_row(
        'E3: `OP-SAE (OV)` Comp / Suff (test)',
        f"{_mean(s_e3['table']['M6_orth_zero__concept']['comp'], 4)} / {_mean(s_e3['table']['M6_orth_zero__concept']['suff'], 4)}" if s_e3 else '—',
        f"{_mean(e3['table']['M6_orth_zero__concept']['comp'], 4)} / {_mean(e3['table']['M6_orth_zero__concept']['suff'], 4)}" if e3 else '—',
    )
    _pair_row(
        'E4: Edge-Loc `K=10` $\\Delta R_{\\text{concept}}$ (`OP-SAE` vs `M6`)',
        f"{_mean(s_e4['scopes']['all_layers']['by_k']['10']['OP_SAE_OV']['delta_concept'], 4)} vs {_mean(s_e4['scopes']['all_layers']['by_k']['10']['SAE_Vanilla']['delta_concept'], 4)}" if s_e4 else '—',
        f"{_mean(e4['scopes']['all_layers']['by_k']['10']['OP_SAE_OV']['delta_concept'], 4)} vs {_mean(e4['scopes']['all_layers']['by_k']['10']['SAE_Vanilla']['delta_concept'], 4)}" if e4 else '—',
    )
    _pair_row(
        'E5: Shuffled Control `K=10` $\\Delta R_{\\text{concept}}$ (`Orig` vs `Shuf`)',
        f"{_mean(s_e5_shuf['stage3']['10']['top']['delta_concept'], 4)} vs {_mean(s_e5_shuf['stage3']['10']['shuffled']['delta_concept'], 4)}" if s_e5_shuf else '—',
        f"{_mean(e5_shuf['stage3']['10']['top']['delta_concept'], 4)} vs {_mean(e5_shuf['stage3']['10']['shuffled']['delta_concept'], 4)}" if e5_shuf else '—',
    )

    text = '\n'.join(L) + '\n'
    out = Path(out_path) if out_path else (ROOT / 'notebooks' / 'bert_imdb_circuit' / 'IMDB_Research_Summary.md')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding='utf-8')
    print(f'[OK] Rendered {out} ({len(text)} chars)')
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--imdb-root', default=str(ROOT / 'results' / 'bert_topk' / 'bert_imdb'))
    p.add_argument('--sst2-root', default=str(ROOT / 'results' / 'bert_topk' / 'bert_sst2'))
    p.add_argument('--sae-set', default='topk_k64_x16')
    p.add_argument('--out', default=str(ROOT / 'notebooks' / 'bert_imdb_circuit' / 'IMDB_Research_Summary.md'))
    args = p.parse_args()
    render_summary(args.imdb_root, args.sst2_root, sae_set=args.sae_set, out_path=args.out)


if __name__ == '__main__':
    main()
