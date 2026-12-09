#!/usr/bin/env python3
"""Publication-grade 4-panel closed-loop case study figures for Experiment 5.

Reads real results from:
  results/bert_topk/bert_sst2/topk_k64_x16/token_sources/qk_case_study_v1/evaluate/case_study.json

Checks for OP-SAE (OV+QK) token-level attribution scores in:
  1) figures/plot_data.json (local offline cache for fast layout iteration)
  2) orth_sae_v1 / test1000_orth_v1 per-row caches (if present)
  3) Otherwise, computes them on-the-fly for the 2 case-study samples only
     (requires PyTorch + transformers + model/SAE checkpoints) and caches
     them to figures/plot_data.json.

If neither cached scores nor a working PyTorch runtime are available, exits
with an error rather than generating blank/placeholder figures.

Outputs (saved to .../qk_case_study_v1/figures/):
  - fig_case2_negation_comparative.{pdf,png}
  - fig_case1_contrastive_effort.{pdf,png}
  - fig_case_study_combined.{pdf,png}
  - plot_data.json
"""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch
from matplotlib.path import Path as MplPath
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOKEN_SOURCES_DIR = (
    ROOT / 'results' / 'bert_topk' / 'bert_sst2' / 'topk_k64_x16' / 'token_sources'
)
CASE_STUDY_DIR = TOKEN_SOURCES_DIR / 'qk_case_study_v1'
CASE_JSON = CASE_STUDY_DIR / 'evaluate' / 'case_study.json'
FIG_DIR = CASE_STUDY_DIR / 'figures'
PLOT_DATA_JSON = FIG_DIR / 'plot_data.json'

# Publication typography & editable PDF text settings
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['axes.unicode_minus'] = False

# Curated semantic subtitles for the SAE features in Case 1 and Case 2
# (derived directly from their Top-5 corpus-activating tokens in case_study.json)
FEATURE_SUBTITLES = {
    # Case 2 (L4)
    (4, 10066): 'Comparative / Degree',
    (4, 4945): 'Syntactic Connector',
    (4, 11300): 'General Negation',
    (4, 22): 'Strong Negation ("never")',
    # Case 1 (L5)
    (5, 4868): 'Contrastive "but"',
    (5, 21): 'Concessive Pivot',
    (5, 8542): 'Negation / Mixed Context',
    (5, 11002): 'Attempt / Effort',
}


def _build_truncated_rdbu():
    """Truncate RdBu_r to [0.15, 0.85] so extreme endpoints stay legible behind dark text."""
    base = plt.get_cmap('RdBu_r')
    colors = base(np.linspace(0.15, 0.85, 256))
    return LinearSegmentedColormap.from_list('RdBu_r_trunc', colors)


def _load_from_orth_caches(sample_ids):
    """Check orth_sae_v1 / test1000_orth_v1 per-row caches if they exist on disk."""
    out = {}
    want = set(sample_ids)
    for run_name in ('orth_sae_v1', 'test1000_orth_v1'):
        for stage in ('evaluate', 'sanity'):
            rows_dir = TOKEN_SOURCES_DIR / run_name / stage / 'rows'
            if not rows_dir.exists():
                continue
            for rec_path in rows_dir.glob('*/record.json'):
                try:
                    rec = json.load(open(rec_path, encoding='utf-8'))
                except Exception:
                    continue
                sid = rec.get('sample_id')
                if sid not in want or sid in out:
                    continue
                scores = (rec.get('scores') or {}).get('AsymAttnLRP_orth_stream_mask__concept')
                toks = rec.get('tokens')
                if scores is not None and toks is not None:
                    valid = [(t, float(s)) for t, s in zip(toks, scores) if t != '[PAD]']
                    out[sid] = {
                        'tokens': [t for t, _ in valid],
                        'scores': [s for _, s in valid],
                    }
                    print(f'[INFO] Loaded cached OP-SAE (OV+QK) scores for {sid} from {rec_path}')
    return out


def compute_op_sae_ov_qk_scores(sample_ids):
    """Compute OP-SAE (OV+QK) token attributions for specific sample_ids using PyTorch."""
    try:
        import torch  # noqa: F401
        sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
        import run_deletion_split as RS
        import run_token_test1000 as T
        from sfc_alti import orth_sae_attribution as OS
        from sfc_alti.io_utils import read_json
        from sfc_alti.model_loader import load_model
        from sfc_alti.topk_sae import completion_path, load_any_sae, sae_set_root
    except Exception as exc:
        print(f'[ERROR] Cannot import torch/project runtime to compute OP-SAE (OV+QK) scores: {exc}')
        return {}

    manifest_path = T.BASE / 'manifest.json'
    if not manifest_path.exists():
        print(f'[ERROR] Manifest not found at {manifest_path}.')
        return {}

    manifest = read_json(manifest_path)
    cfg = dict(manifest['config'])
    cfg['activation_floor'] = float(cfg['activation_floor'])
    cfg['revision'] = manifest['model']['resolved_revision']
    cfg['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'

    set_dir = sae_set_root(T.BASE, 'topk_k64_x16')
    pipe = set_dir / 'concept_pipeline' / 'v1'
    stage_a = set_dir / 'circuit_graphs' / 'v1'

    model, tokenizer, metadata = load_model(cfg)
    completions = {l: read_json(completion_path(T.BASE, cfg, l, 'topk_k64_x16')) for l in range(12)}
    saes = {l: load_any_sae(c, metadata, cfg['device']) for l, c in completions.items()}
    weights = read_json(pipe / 'concept_ig' / 'frozen_causal_weights.json')
    sel = read_json(pipe / 'layers' / 'layer_11' / 'causal_selection.json')['feature_sets']
    selected = [int(f) for f in sel['selected']['11']]
    matched = [int(f) for f in sel['activation_matched']['11']]

    class _MiniRunner(RS.Runner):
        def __init__(self):
            self.args = argparse.Namespace(
                sae_set='topk_k64_x16',
                pipeline_run='v1',
                stage_a_run='v1',
                dev_source_rows='v1',
                diag_run='qk_diag_v1',
                split_run='deletion_split_v1',
                run_id='qk_case_study_v1',
                device=cfg['device'],
                exactness_tolerance=1e-3,
            )
            self.cfg = cfg
            self.set_dir = set_dir
            self.pipe = pipe
            self.stage_a = stage_a
            self.out = CASE_STUDY_DIR
            self.engine = None
            self._f64 = None
            self.model = model
            self.tokenizer = tokenizer
            self.metadata = metadata
            self.completions = completions
            self.saes = saes
            self.weights = weights
            self.selected = selected
            self.matched = matched

    runner = _MiniRunner()
    rows = runner.rows(128)
    want = set(sample_ids)
    out = {}
    for row in rows:
        if row['sample_id'] not in want:
            continue
        fb, fb_m, batch = runner.graphs(row)
        sc, _, _ = OS.row_scores(fb, fb_m, tokenizer, lam=1e-6, check_tol=1e-3)
        toks = tokenizer.convert_ids_to_tokens(batch['input_ids'][0].tolist())
        attn_mask = batch['attention_mask'][0].tolist()
        scores = sc['AsymAttnLRP_orth_stream_mask__concept'].tolist()
        valid_toks = [t for t, m in zip(toks, attn_mask) if m == 1]
        valid_scores = [float(s) for s, m in zip(scores, attn_mask) if m == 1]
        out[row['sample_id']] = {
            'tokens': valid_toks,
            'scores': valid_scores,
        }
        print(f'[INFO] Computed OP-SAE (OV+QK) token attributions for {row["sample_id"]} ({len(valid_toks)} tokens).')
        if len(out) == len(want):
            break
    return out


def merge_wordpieces(tokens, scores, q_pos, k_pos):
    """Merge WordPiece '##' subwords and SST-2 \"n't\" contractions, remapping (q_pos, k_pos)."""
    merged_tokens = []
    merged_scores = []
    idx_map = {}

    for i, tok in enumerate(tokens):
        if tok == '[PAD]':
            continue
        if tok.startswith('##') and merged_tokens:
            merged_tokens[-1] = merged_tokens[-1] + tok[2:]
            merged_scores[-1] += float(scores[i])
            idx_map[i] = len(merged_tokens) - 1
        else:
            merged_tokens.append(tok)
            merged_scores.append(float(scores[i]))
            idx_map[i] = len(merged_tokens) - 1

    final_tokens = []
    final_scores = []
    remap = {}
    i = 0
    while i < len(merged_tokens):
        if (
            i + 2 < len(merged_tokens)
            and merged_tokens[i] == 'n'
            and merged_tokens[i + 1] == "'"
            and merged_tokens[i + 2] == 't'
        ):
            new_i = len(final_tokens)
            final_tokens.append("n't")
            final_scores.append(merged_scores[i] + merged_scores[i + 1] + merged_scores[i + 2])
            remap[i] = remap[i + 1] = remap[i + 2] = new_i
            i += 3
        else:
            new_i = len(final_tokens)
            final_tokens.append(merged_tokens[i])
            final_scores.append(merged_scores[i])
            remap[i] = new_i
            i += 1

    return final_tokens, final_scores, remap[idx_map[q_pos]], remap[idx_map[k_pos]]


def load_or_build_plot_data():
    """Load case_study.json and populate/cache plot_data.json with real OP-SAE (OV+QK) scores."""
    raw = json.load(open(CASE_JSON, encoding='utf-8'))
    cases_by_rank = {int(c['rank']): c for c in raw['cases']}
    target_cases = [cases_by_rank[2], cases_by_rank[1]]  # Case 2 (primary) and Case 1

    cached = {}
    if PLOT_DATA_JSON.exists():
        cached = json.load(open(PLOT_DATA_JSON, encoding='utf-8'))

    missing_ids = [
        c['sample_id'] for c in target_cases
        if c['sample_id'] not in cached or cached[c['sample_id']].get('scores') is None
    ]

    if missing_ids:
        from_disk = _load_from_orth_caches(missing_ids)
        cached.update(from_disk)
        still_missing = [sid for sid in missing_ids if sid not in cached or cached[sid].get('scores') is None]
        if still_missing:
            computed = compute_op_sae_ov_qk_scores(still_missing)
            cached.update(computed)

    final_missing = [
        c['sample_id'] for c in target_cases
        if c['sample_id'] not in cached or cached[c['sample_id']].get('scores') is None
    ]
    if final_missing:
        raise SystemExit(
            f'[ABORT] Missing OP-SAE (OV+QK) token attribution scores for {final_missing}. '
            'Run this script in the PyTorch environment with model/SAE checkpoints to populate plot_data.json.'
        )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(PLOT_DATA_JSON, 'w', encoding='utf-8') as f:
        json.dump(cached, f, indent=2, ensure_ascii=False)

    return target_cases, cached


def verify_and_print_summary(cases, cached):
    """Print all exact numbers (including per-token OP-SAE (OV+QK) attributions) for verification."""
    print('=' * 76)
    print('DATA CONSISTENCY VERIFICATION (case_study.json + plot_data.json)')
    print('=' * 76)
    for c in cases:
        e = c['top1_edge']
        k1 = c['k1_effect']
        k10 = c['k10_effect']
        pred_str = 'Positive (1)' if c['pred_class'] == 1 else 'Negative (0)'
        print(f"\n[Case {c['rank']}] Text: {c['text'].strip()}")
        print(f"  Prediction: {pred_str} | Clean R_concept = {c['ref_concept']:.3f}, R_margin = {c['ref_margin']:.3f}")
        print(
            f"  Stage 1 OP-SAE (OV) Top-1 Edge: L{e['attn_layer']}.H{e['head']} "
            f"{e['q_token']} (pos {e['q_pos']}) -> {e['k_token']} (pos {e['k_pos']}) | "
            f"P = {e['attn_weight']:.4f}, L = {e['loading']:.4f}, "
            f"FF share = {e['ff_centered_abs_share'] * 100:.1f}% (upstream SAE L{e['sae_layer']})"
        )

        tok_cache = cached[c['sample_id']]
        m_toks, m_scores, _, _ = merge_wordpieces(
            tok_cache['tokens'], tok_cache['scores'], int(e['q_pos']), int(e['k_pos'])
        )
        print('  Stage 1 OP-SAE (OV+QK) Per-Token Attributions (merged words):')
        tok_str = '    ' + ', '.join(f'{t}: {s:+.4f}' for t, s in zip(m_toks, m_scores))
        print(tok_str)

        print('  Stage 2 OP-SAE-QK Top-3 Feature Pairs:')
        for idx, p in enumerate(c['top3_pairs'][:3], 1):
            print(
                f"    #{idx}: L{e['sae_layer']}.F{p['q_feat']} (a_i={p['q_act']:.2f}) <-> "
                f"L{e['sae_layer']}.F{p['k_feat']} (a_j={p['k_act']:.2f}) | "
                f"C_ij = +{p['c_ij']:.4f} ({p['c_over_abs_scentered']*100:.2f}%)"
            )
            q_top = ', '.join(f"{s['token']} ({s['act']:.2f})" for s in p['q_top_snippets'][:5])
            k_top = ', '.join(f"{s['token']} ({s['act']:.2f})" for s in p['k_top_snippets'][:5])
            print(f"        Q Top-5: {q_top}")
            print(f"        K Top-5: {k_top}")
        print('  Stage 3 OP-SAE-QK Intervention (OV Frozen):')
        print(
            f"    Top-1 Edge (K=1)   : Mean dP = {k1['mean_delta_p']:+.4f}, "
            f"dR_concept = {k1['delta_concept']:+.4f}, dR_margin = {k1['delta_margin']:+.4f}, "
            f"flip = {k1['pred_flip']}"
        )
        print(
            f"    Cumul. Top-10 (K=10): Mean dP = {k10['mean_delta_p']:+.4f}, "
            f"dR_concept = {k10['delta_concept']:+.4f}, dR_margin = {k10['delta_margin']:+.4f}, "
            f"flip = {k10['pred_flip']}"
        )
    print('=' * 76)


def _format_top5_tokens(snippets):
    items = [f"{s['token']} ({s['act']:.2f})" for s in snippets[:5]]
    return 'Top-5 corpus: ' + ', '.join(items[:3]) + '\n' + ', '.join(items[3:])


def _relative_luminance(rgb):
    r, g, b = rgb[:3]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _draw_top_zone(ax, case, tok_cache):
    """Zone 1: OP-SAE (OV+QK) token attribution heatmap + OP-SAE (OV) Top-1 attention arc."""
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 10)
    ax.axis('off')

    e = case['top1_edge']
    tokens, scores, q_idx, k_idx = merge_wordpieces(
        tok_cache['tokens'], tok_cache['scores'], int(e['q_pos']), int(e['k_pos'])
    )

    n_tok = len(tokens)
    if case['rank'] == 2:
        split_idx = 14  # Row 1: 0..13, Row 2: 14..n_tok (includes never & more)
        row_y = [6.35, 2.15]
    else:
        split_idx = 12  # Row 1: 0..11 (includes tries & but), Row 2: 12..n_tok
        row_y = [5.15, 1.75]

    rows = [(0, split_idx), (split_idx, n_tok)]
    if split_idx >= n_tok:
        row_y = [4.5]

    ax.text(
        0.5, 9.65,
        'Stage 1: Token Attribution  [OP-SAE (OV+QK)]  &  Critical Edge  [OP-SAE (OV)]',
        fontsize=9.5, fontweight='bold', color='#1A202C', va='top', ha='left',
    )

    pred_pos = (case['pred_class'] == 1)
    pred_label = 'Positive' if pred_pos else 'Negative'
    pill_fc = '#EDF7ED' if pred_pos else '#FFF5F5'
    pill_ec = '#2F855A' if pred_pos else '#C53030'
    pill_tc = '#22543D' if pred_pos else '#9B2C2C'
    ax.text(
        99.5, 9.65,
        f"Pred: {pred_label}   |   $R_{{\\mathrm{{concept}}}}={case['ref_concept']:.3f}$,  $R_{{\\mathrm{{margin}}}}={case['ref_margin']:.3f}$",
        fontsize=8.2, fontweight='bold', color=pill_tc, va='top', ha='right',
        bbox=dict(boxstyle='round,pad=0.30', facecolor=pill_fc, edgecolor=pill_ec, linewidth=1.0),
    )

    cmap = _build_truncated_rdbu()
    vmax = max(abs(float(s)) for s in scores)
    vmax = max(vmax, 1e-6)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    chip_centers = {}
    chip_tops = {}
    for r_idx, (lo, hi) in enumerate(rows):
        if lo >= hi:
            continue
        sub = tokens[lo:hi]
        raw_widths = [max(2.8, len(t) * 0.72 + 1.45) for t in sub]
        gap = 0.75
        total_w = sum(raw_widths) + gap * (len(sub) - 1)
        max_avail = 76.5 if r_idx == 0 else 96.0
        scale = min(1.0, max_avail / total_w)
        widths = [w * scale for w in raw_widths]
        gap_s = gap * scale
        x_cur = 1.0
        y_c = row_y[r_idx]
        chip_h = 1.65

        for local_i, (tok, w) in enumerate(zip(sub, widths)):
            g_idx = lo + local_i
            rgba = cmap(norm(scores[g_idx]))
            fc = rgba[:3]
            lum = _relative_luminance(fc)

            is_q = (g_idx == q_idx)
            is_k = (g_idx == k_idx)
            if is_q:
                ec, lw = '#2B6CB0', 1.9
            elif is_k:
                ec, lw = '#2F855A', 1.9
            else:
                ec, lw = '#A0AEC0', 0.8

            box = FancyBboxPatch(
                (x_cur, y_c - chip_h / 2), w, chip_h,
                boxstyle='round,pad=0.08,rounding_size=0.28',
                facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
            )
            ax.add_patch(box)

            fw = 'bold' if (is_q or is_k) else 'normal'
            if lum < 0.42:
                tc = 'white'
            elif tok in ('[CLS]', '[SEP]'):
                tc = '#4A5568'
            else:
                tc = '#1A202C'

            ax.text(
                x_cur + w / 2, y_c, tok,
                fontsize=8.3, fontweight=fw, color=tc,
                ha='center', va='center', zorder=4,
            )
            chip_centers[g_idx] = (x_cur + w / 2, y_c)
            chip_tops[g_idx] = y_c + chip_h / 2
            x_cur += w + gap_s

    # Compact horizontal Colorbar at top-right below prediction pill
    cax = ax.inset_axes([0.805, 0.71, 0.185, 0.065])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = plt.colorbar(sm, cax=cax, orientation='horizontal')
    cb.ax.tick_params(labelsize=7.0, length=2.2, pad=1.5)
    cb.set_ticks([-vmax, 0.0, vmax])
    cb.set_ticklabels([f'− ({-vmax:.2f})', '0', f'+ (+{vmax:.2f})'])
    cax.set_title('OP-SAE (OV+QK) Attribution', fontsize=7.4, fontweight='bold', pad=3.5, color='#2D3748')

    # Critical attention arc from Query -> Key
    qx, _ = chip_centers[q_idx]
    kx, _ = chip_centers[k_idx]
    qy = chip_tops[q_idx]
    ky = chip_tops[k_idx]

    span_x = abs(qx - kx)
    mag_rad = min(0.42, max(0.16, 4.8 / max(1.0, span_x)))
    rad = mag_rad if qx > kx else -mag_rad
    arrow = FancyArrowPatch(
        (qx, qy + 0.05), (kx, ky + 0.05),
        connectionstyle=f'arc3,rad={rad}',
        arrowstyle='-|>,head_length=6.0,head_width=3.6',
        color='#C53030', linewidth=2.2, zorder=5,
    )
    ax.add_patch(arrow)

    mid_x = 0.5 * (qx + kx)
    apex_lift = min(2.05, max(1.35, 0.25 * mag_rad * span_x + 0.95))
    apex_y = max(qy, ky) + apex_lift
    edge_lbl = (
        f"OP-SAE (OV) Top-1 Edge: L{e['attn_layer']}.H{e['head']}  "
        f"({e['q_token']} → {e['k_token']},  $P={e['attn_weight']:.3f}$)"
    )
    ax.text(
        mid_x, apex_y, edge_lbl,
        fontsize=8.2, fontweight='bold', color='#9B2C2C',
        ha='center', va='center', zorder=6,
        bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='#C53030', linewidth=1.1),
    )


def _draw_middle_zone(ax, case):
    """Zone 2: Stage 2 Bilinear QK Feature-Pair Bipartite Graph + Top-5 Corpus Snippets."""
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 10)
    ax.axis('off')

    e = case['top1_edge']
    sae_l = int(e['sae_layer'])
    pairs = case['top3_pairs'][:3]

    ax.text(
        0.5, 9.65,
        f"Stage 2: Bilinear QK Feature-Pair Decomposition  [OP-SAE-QK, Upstream SAE L{sae_l}]",
        fontsize=9.5, fontweight='bold', color='#1A202C', va='top', ha='left',
    )
    ax.text(
        99.5, 9.65,
        f"Feature–Feature Share: {e['ff_centered_abs_share'] * 100:.1f}% of $|\\tilde{{s}}_h|$",
        fontsize=8.0, fontweight='bold', color='#2D3748', va='top', ha='right',
        bbox=dict(boxstyle='round,pad=0.26', facecolor='#EDF2F7', edgecolor='#CBD5E0', lw=0.8),
    )

    ax.text(19.0, 8.75, f"Query Features  ('{e['q_token']}')", fontsize=8.8, fontweight='bold', color='#2B6CB0', ha='center')
    ax.text(50.0, 8.75, 'Bilinear Interaction ($C_{ij}$)', fontsize=8.8, fontweight='bold', color='#9B2C2C', ha='center')
    ax.text(81.0, 8.75, f"Key Features  ('{e['k_token']}')", fontsize=8.8, fontweight='bold', color='#2F855A', ha='center')

    q_feats, k_feats = [], []
    q_info, k_info = {}, {}
    for p in pairs:
        qf, kf = int(p['q_feat']), int(p['k_feat'])
        if qf not in q_info:
            q_feats.append(qf)
            q_info[qf] = (p['q_act'], p['q_top_snippets'])
        if kf not in k_info:
            k_feats.append(kf)
            k_info[kf] = (p['k_act'], p['k_top_snippets'])

    def _layout_cards(feat_list, info_dict, x0, x1, fc, ec, title_c):
        n = len(feat_list)
        top_y, bot_y = 8.2, 0.40
        gap = 0.42
        card_h = (top_y - bot_y - gap * (n - 1)) / n
        anchors = {}
        for idx, fid in enumerate(feat_list):
            y_top = top_y - idx * (card_h + gap)
            y_bot = y_top - card_h
            y_mid = 0.5 * (y_top + y_bot)
            act, snippets = info_dict[fid]

            card = FancyBboxPatch(
                (x0, y_bot), x1 - x0, card_h,
                boxstyle='round,pad=0.06,rounding_size=0.35',
                facecolor=fc, edgecolor=ec, linewidth=1.25, zorder=2,
            )
            ax.add_patch(card)

            sub_lbl = FEATURE_SUBTITLES.get((sae_l, fid), 'Corpus Feature')
            ax.text(
                x0 + 1.2, y_top - 0.32,
                f"L{sae_l}.F{fid}  ({sub_lbl})",
                fontsize=8.2, fontweight='bold', color=title_c, va='top', ha='left', zorder=3,
            )
            ax.text(
                x1 - 1.1, y_top - 0.32,
                f"$a={act:.2f}$",
                fontsize=7.8, fontweight='bold', color='#2D3748', va='top', ha='right', zorder=3,
            )
            ax.text(
                x0 + 1.2, y_bot + 0.28,
                _format_top5_tokens(snippets),
                fontsize=7.5, color='#2D3748', va='bottom', ha='left', linespacing=1.30, zorder=3,
            )
            anchors[fid] = (x0, x1, y_mid)
        return anchors

    q_anchors = _layout_cards(q_feats, q_info, 0.8, 37.2, '#EBF3FA', '#2B6CB0', '#1A365D')
    k_anchors = _layout_cards(k_feats, k_info, 62.8, 99.2, '#EDF7ED', '#2F855A', '#1C4532')

    max_c = max(float(p['c_ij']) for p in pairs)
    t_positions = [0.43, 0.55, 0.49]
    for idx, p in enumerate(pairs):
        qf, kf = int(p['q_feat']), int(p['k_feat'])
        cij = float(p['c_ij'])
        share = float(p['c_over_abs_scentered']) * 100.0

        _, x_start, y_start = q_anchors[qf]
        x_end, _, y_end = k_anchors[kf]
        dx = x_end - x_start

        verts = [
            (x_start, y_start),
            (x_start + 0.45 * dx, y_start),
            (x_end - 0.45 * dx, y_end),
            (x_end, y_end),
        ]
        codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]
        lw = 1.6 + 2.8 * (cij / max_c)
        alpha = 0.65 + 0.35 * (cij / max_c)
        color = '#C53030' if idx == 0 else ('#D64545' if idx == 1 else '#DD6B20')

        patch = PathPatch(
            MplPath(verts, codes),
            facecolor='none', edgecolor=color, linewidth=lw, alpha=alpha, zorder=4,
        )
        ax.add_patch(patch)

        t = t_positions[idx % len(t_positions)]
        mt = 1.0 - t
        bx = (mt**3) * verts[0][0] + 3 * (mt**2) * t * verts[1][0] + 3 * mt * (t**2) * verts[2][0] + (t**3) * verts[3][0]
        by = (mt**3) * verts[0][1] + 3 * (mt**2) * t * verts[1][1] + 3 * mt * (t**2) * verts[2][1] + (t**3) * verts[3][1]

        ax.text(
            bx, by,
            f"$C_{{ij}} = +{cij:.3f}$ ({share:.1f}%)",
            fontsize=7.6, fontweight='bold', color='#742A2A',
            ha='center', va='center', zorder=5,
            bbox=dict(boxstyle='round,pad=0.22', facecolor='white', edgecolor=color, linewidth=0.9),
        )


def _draw_bottom_zone(fig, sub_gs, case):
    """Zone 3: Stage 3 QK-Only Causal Intervention (OV Frozen) across 3 clean metric panels."""
    k1 = case['k1_effect']
    k10 = case['k10_effect']
    e = case['top1_edge']
    p_clean = float(e['attn_weight'])
    p_k1_after = p_clean + float(k1['mean_delta_p'])

    inner_gs = sub_gs.subgridspec(3, 3, height_ratios=[0.22, 0.68, 0.10], hspace=0.40, wspace=0.32)

    hdr_ax = fig.add_subplot(inner_gs[0, :])
    hdr_ax.axis('off')
    hdr_ax.text(
        0.005, 0.95,
        'Stage 3: QK-Only Causal Intervention  [OP-SAE-QK, OV Path Frozen]',
        fontsize=9.5, fontweight='bold', color='#1A202C', va='top', ha='left',
        transform=hdr_ax.transAxes,
    )
    if int(k10['pred_flip']) == 1:
        hdr_ax.text(
            0.995, 0.95,
            'Cumul. Top-10 Flips Prediction!',
            fontsize=8.0, fontweight='bold', color='#9B2C2C', va='top', ha='right',
            transform=hdr_ax.transAxes,
            bbox=dict(boxstyle='round,pad=0.25', facecolor='#FFF5F5', edgecolor='#C53030', lw=0.9),
        )

    metrics = [
        (
            f"Mean Target Edge Attention (Mean $\\Delta P$)\nTop-1 Clean $P$: {p_clean:.3f} → {p_k1_after:.3f}",
            [float(k1['mean_delta_p']), float(k10['mean_delta_p'])],
        ),
        (
            'L11 Concept Activation ($\\Delta R_{\\mathrm{concept}}$)',
            [float(k1['delta_concept']), float(k10['delta_concept'])],
        ),
        (
            'Classification Margin ($\\Delta R_{\\mathrm{margin}}$)',
            [float(k1['delta_margin']), float(k10['delta_margin'])],
        ),
    ]

    labels = ['Top-1 Edge (K=1)', 'Cumul. Top-10 (K=10)']
    colors = ['#3182CE', '#C53030']
    y_pos = np.array([1, 0])

    for col_idx, (title, vals) in enumerate(metrics):
        ax = fig.add_subplot(inner_gs[1, col_idx])
        ax.barh(y_pos, vals, height=0.52, color=colors, edgecolor='#2D3748', linewidth=0.7, zorder=3)
        ax.axvline(0.0, color='#4A5568', linewidth=0.9, linestyle='--', zorder=2)

        vmin = min(0.0, min(vals))
        vmax = max(0.0, max(vals))
        span = max(0.25, vmax - vmin)
        ax.set_xlim(vmin - 0.36 * span, vmax + 0.36 * span)
        ax.set_ylim(-0.55, 1.55)
        ax.set_yticks(y_pos)
        if col_idx == 0:
            ax.set_yticklabels(labels, fontsize=8.0, fontweight='bold', color='#1A202C')
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis='y', length=0)

        ax.set_title(title, fontsize=8.1, fontweight='bold', color='#2D3748', pad=5)
        ax.tick_params(axis='x', labelsize=7.5)
        ax.grid(axis='x', linestyle=':', alpha=0.45, zorder=1)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        for yp, v in zip(y_pos, vals):
            ha = 'right' if v < 0 else 'left'
            offset = -0.04 * span if v < 0 else 0.04 * span
            ax.text(
                v + offset, yp, f"{v:+.3f}",
                fontsize=8.0, fontweight='bold', color='#1A202C',
                va='center', ha=ha, zorder=4,
            )

    note_ax = fig.add_subplot(inner_gs[2, :])
    note_ax.axis('off')
    note_ax.text(
        0.005, 0.20,
        'Note: Cumul. Top-10 includes the Top-1 edge.',
        fontsize=7.4, color='#718096', style='italic', va='bottom', ha='left',
        transform=note_ax.transAxes,
    )


def draw_case_panel(fig, parent_gs, case, tok_cache, panel_prefix=''):
    """Draw a complete 3-zone closed-loop case panel inside parent_gs."""
    gs = parent_gs.subgridspec(3, 1, height_ratios=[1.05, 1.38, 0.88], hspace=0.14)

    e = case['top1_edge']
    if case['rank'] == 2:
        case_title = f"{panel_prefix}Case 2 (Primary): Negation–Comparative Circuit  (\"{e['q_token']}\" → \"{e['k_token']}\")"
    else:
        case_title = f"{panel_prefix}Case 1: Contrastive–Effort Circuit  (\"{e['q_token']}\" → \"{e['k_token']}\")"

    ax_top = fig.add_subplot(gs[0, 0])
    _draw_top_zone(ax_top, case, tok_cache)
    ax_top.text(
        0.5, 10.55, case_title,
        fontsize=11.5, fontweight='bold', color='#1A202C', ha='left', va='bottom',
    )

    ax_mid = fig.add_subplot(gs[1, 0])
    _draw_middle_zone(ax_mid, case)

    _draw_bottom_zone(fig, gs[2, 0], case)


def save_figure(fig, stem):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f'{stem}.pdf'
    png_path = FIG_DIR / f'{stem}.png'
    fig.savefig(pdf_path, format='pdf', bbox_inches='tight', pad_inches=0.12)
    fig.savefig(png_path, format='png', dpi=300, bbox_inches='tight', pad_inches=0.12)
    plt.close(fig)
    print(f'[SAVED] {pdf_path} ({pdf_path.stat().st_size} bytes)')
    print(f'[SAVED] {png_path} ({png_path.stat().st_size} bytes)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    cases, cached = load_or_build_plot_data()
    verify_and_print_summary(cases, cached)

    case2, case1 = cases[0], cases[1]

    # 1. Standalone Case 2
    fig2 = plt.figure(figsize=(11.5, 8.8), facecolor='white')
    outer2 = GridSpec(1, 1, figure=fig2, top=0.92, bottom=0.04, left=0.03, right=0.97)
    draw_case_panel(fig2, outer2[0, 0], case2, cached[case2['sample_id']])
    save_figure(fig2, 'fig_case2_negation_comparative')

    # 2. Standalone Case 1
    fig1 = plt.figure(figsize=(11.5, 8.2), facecolor='white')
    outer1 = GridSpec(1, 1, figure=fig1, top=0.92, bottom=0.04, left=0.03, right=0.97)
    draw_case_panel(fig1, outer1[0, 0], case1, cached[case1['sample_id']])
    save_figure(fig1, 'fig_case1_contrastive_effort')

    # 3. Combined Two-Case Main Figure: (a) Case 2 + (b) Case 1 (tightened vertical spacing)
    fig_comb = plt.figure(figsize=(11.5, 16.2), facecolor='white')
    outer_c = GridSpec(2, 1, figure=fig_comb, height_ratios=[1.04, 0.96], hspace=0.15,
                       top=0.96, bottom=0.025, left=0.03, right=0.97)
    draw_case_panel(fig_comb, outer_c[0, 0], case2, cached[case2['sample_id']], panel_prefix='(a) ')
    draw_case_panel(fig_comb, outer_c[1, 0], case1, cached[case1['sample_id']], panel_prefix='(b) ')
    save_figure(fig_comb, 'fig_case_study_combined')


if __name__ == '__main__':
    main()
