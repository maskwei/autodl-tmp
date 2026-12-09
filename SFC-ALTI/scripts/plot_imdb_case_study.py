#!/usr/bin/env python3
"""Export publication-ready PDF vector figures for IMDB E7 QK Case Studies."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sfc_alti.io_utils import read_json


def plot_cases(case_json_path, out_dir, max_cases=2):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    data = read_json(case_json_path)
    cases = data.get('cases', [])[:max_cases]
    if not cases:
        raise ValueError(f'No cases found in {case_json_path}')

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    for idx, c in enumerate(cases, 1):
        e0 = c['top1_edge']
        pairs = c.get('top3_pairs', [])[:5]
        sae_l = e0['sae_layer']
        attn_l = e0['attn_layer']
        labels = [f"L{sae_l}.F{p['q_feat']} -> F{p['k_feat']}" for p in pairs]
        vals = [float(p['c_ij']) for p in pairs]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.6), gridspec_kw={'width_ratios': [1.3, 1.0]})
        y = np.arange(len(labels))
        ax1.barh(y, vals, color='#2b6cb0', edgecolor='#1a365d', alpha=0.9)
        ax1.set_yticks(y)
        ax1.set_yticklabels(labels, fontsize=9)
        ax1.invert_yaxis()
        ax1.set_xlabel('Bilinear QK Contribution $C_{ij}$', fontsize=10)
        ax1.set_title(
            f"IMDB Case {idx}: L{attn_l}H{e0['head']} ({e0['q_token']} -> {e0['k_token']})",
            fontsize=10.5,
            fontweight='bold',
        )
        ax1.grid(axis='x', linestyle='--', alpha=0.4)

        k1 = c.get('k1_effect', {})
        k10 = c.get('k10_effect', {})
        arms = ['K=1 Edge\n(Top Pairs)', 'K=10 Edges\n(Top Pairs)']
        d_vals = [abs(float(k1.get('delta_concept') or 0.0)), abs(float(k10.get('delta_concept') or 0.0))]
        ax2.bar(arms, d_vals, color=['#2b6cb0', '#c53030'], edgecolor='#2d3748', width=0.5)
        ax2.set_ylabel('$|\\Delta R_{\\mathrm{concept}}|$ (QK-only)', fontsize=10)
        ax2.set_title(f"Causal Impact ({c['sample_id']})", fontsize=10.5, fontweight='bold')
        ax2.grid(axis='y', linestyle='--', alpha=0.4)

        fig.tight_layout()
        pdf_p = out_dir / f'fig_imdb_case{idx}.pdf'
        png_p = out_dir / f'fig_imdb_case{idx}.png'
        fig.savefig(pdf_p, format='pdf', bbox_inches='tight')
        fig.savefig(png_p, dpi=200, bbox_inches='tight')
        plt.close(fig)
        saved.append(str(pdf_p))
        print(f'[OK] Saved {pdf_p} and {png_p}')

    return saved


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case-json', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--max-cases', type=int, default=2)
    args = p.parse_args()
    plot_cases(args.case_json, args.out_dir, max_cases=args.max_cases)


if __name__ == '__main__':
    main()
