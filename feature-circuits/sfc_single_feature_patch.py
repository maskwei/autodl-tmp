#!/usr/bin/env python3
"""Screen candidate SAE nodes from SFC with paired single-feature activation patching.

Run from feature-circuits repo root with that repository's existing environment.
Does NOT modify any original repository code or regenerate circuits.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch as t

# Resolve imports relative to this file's *execution cwd*, the repository root.
# Add cwd for invocation with an absolute script path from an AutoDL notebook.
sys.path.insert(0, str(Path.cwd()))
from nnsight import LanguageModel
from ablation import run_with_ablations
from activation_utils import SparseAct
from dictionary_loading_utils import load_saes_and_submodules
try:
    from data_loading_utils import load_examples
except ImportError:
    from loading_utils import load_examples


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--candidates', default='circuits/figures/rc_top20_candidates.csv')
    p.add_argument('--data', default='data/rc_test.json')
    p.add_argument('--output-dir', default='results/sfc_single_feature')
    p.add_argument('--top', type=int, default=3)
    p.add_argument('--examples', type=int, default=40)
    p.add_argument('--batch-size', type=int, default=10)
    p.add_argument('--min-layer', type=int, default=2)
    p.add_argument('--device', default='cuda:0')
    return p.parse_args()


def metric_fn(model, clean_ids, patch_ids):
    logits = model.output.logits[:, -1, :]
    clean = t.gather(logits, -1, clean_ids.reshape(-1, 1)).squeeze(-1)
    patch = t.gather(logits, -1, patch_ids.reshape(-1, 1)).squeeze(-1)
    return clean - patch


def main():
    a = get_args()
    t.manual_seed(12)
    rng = np.random.default_rng(12)
    assert a.top > 0 and a.examples > 0 and a.batch_size > 0
    assert Path(a.candidates).is_file(), f'Missing candidates: {a.candidates}'
    assert Path(a.data).is_file(), f'Missing test data: {a.data}'
    out_dir = Path(a.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates = pd.read_csv(a.candidates)
    required = {'module', 'position', 'feature_id', 'sfc_effect'}
    assert required.issubset(candidates.columns), f'Missing CSV columns {required - set(candidates.columns)}'
    candidates = candidates.copy()
    candidates['layer'] = candidates['module'].str.extract(r'_(\d+)$').astype(int)
    candidates = candidates[candidates['layer'] >= a.min_layer].copy()
    candidates = candidates.sort_values('sfc_effect', key=lambda s: s.abs(), ascending=False)
    candidates = candidates.head(a.top).reset_index(drop=True)
    assert not candidates.empty, 'No candidate nodes matched the layer filter'

    print('Loading model and SAEs (once) ...', flush=True)
    model = LanguageModel('EleutherAI/pythia-70m-deduped',
                          attn_implementation='eager', torch_dtype=t.float32,
                          device_map=a.device, dispatch=True)
    submodules, dictionaries = load_saes_and_submodules(
        model, include_embed=False, dtype=t.float32, device=a.device)
    by_name = {m.name: m for m in submodules}

    # The official SFC loader filters to fixed equal-token-length examples.
    examples = load_examples(a.data, a.examples, model, use_min_length_only=True)
    assert examples, 'No usable examples from this test split'
    clean = [e['clean_prefix'] for e in examples]
    patch = [e['patch_prefix'] for e in examples]
    n = len(examples)
    tok = model.tokenizer
    seq_lengths = [len(tok(x).input_ids) for x in clean]
    patch_lengths = [len(tok(x).input_ids) for x in patch]
    assert len(set(seq_lengths)) == 1, f'Clean input lengths not fixed: {set(seq_lengths)}'
    assert seq_lengths == patch_lengths, 'Clean/patch token counts do not match per example'
    seqlen = seq_lengths[0]
    print(f'Test examples: {n}  Fixed input token length: {seqlen}', flush=True)
    print('Example:', repr(clean[0]), flush=True)
    print('Indexed tokens:', list(enumerate(tok.convert_ids_to_tokens(tok(clean[0]).input_ids))), flush=True)
    print('Important: positions are 0-based token positions (not semantic labels).', flush=True)

    clean_answer_ids = t.tensor([tok(e['clean_answer']).input_ids[-1] for e in examples],
                                dtype=t.long, device=a.device)
    patch_answer_ids = t.tensor([tok(e['patch_answer']).input_ids[-1] for e in examples],
                                dtype=t.long, device=a.device)

    def batches():
        for lo in range(0, n, a.batch_size):
            hi = min(n, lo + a.batch_size)
            yield lo, hi, clean[lo:hi], patch[lo:hi], clean_answer_ids[lo:hi], patch_answer_ids[lo:hi]

    # Baseline margin, once for each test example.
    baseline = np.empty(n, dtype=float)
    with t.no_grad():
        for lo, hi, cb, pb, ci, pi in batches():
            with model.trace(cb):
                v = metric_fn(model, ci, pi).save()
            baseline[lo:hi] = v.value.detach().cpu().numpy().reshape(-1)
    print(f'Unintervened mean logit margin: {baseline.mean():.6f}', flush=True)

    # No-op control: patch routine must preserve output when all features are kept.
    first = candidates.iloc[0]
    target = by_name[str(first.module)]
    keep_all = SparseAct(
        act=t.ones((seqlen, dictionaries[target].dict_size), dtype=t.bool),
        resc=t.ones(1, dtype=t.bool),
    ).to(a.device)
    lo, hi, cb, pb, ci, pi = next(batches())
    with t.no_grad():
        no_op = run_with_ablations(cb, pb, model, [target], dictionaries,
                                   {target: keep_all}, metric_fn,
                                   metric_kwargs={'clean_ids': ci, 'patch_ids': pi},
                                   ablation_fn=lambda x: x,
                                   handle_errors='keep')
    drift = float(np.max(np.abs(no_op.detach().cpu().numpy() - baseline[lo:hi])))
    print(f'All-keep no-op max |margin drift|: {drift:.6g}', flush=True)
    if not np.isfinite(drift) or drift >= 1e-2:
        raise RuntimeError('No-op control failed: verify local SFC hooks/SAE reconstruction before interpreting interventions')

    summary, details = [], []
    for rank, (_, row) in enumerate(candidates.iterrows(), start=1):
        module_name = str(row.module)
        sub = by_name[module_name]
        pos, feat = int(row.position), int(row.feature_id)
        dict_size = dictionaries[sub].dict_size
        if not (0 <= pos < seqlen and 0 <= feat < dict_size):
            raise ValueError(f'Out-of-bounds feature {module_name}/{pos}/{feat} (seq_len={seqlen}, width={dict_size})')

        # All original features and SAE reconstruction residual are preserved,
        # except EXACTLY ONE feature at EXACTLY ONE token position.
        keep = t.ones((seqlen, dict_size), dtype=t.bool)
        keep[pos, feat] = False
        keep_mask = SparseAct(act=keep, resc=t.ones(1, dtype=t.bool)).to(a.device)
        intervened = np.empty(n, dtype=float)
        with t.no_grad():
            for lo, hi, cb, pb, ci, pi in batches():
                m = run_with_ablations(cb, pb, model, [sub], dictionaries,
                                       {sub: keep_mask}, metric_fn,
                                       metric_kwargs={'clean_ids': ci, 'patch_ids': pi},
                                       ablation_fn=lambda x: x,
                                       handle_errors='keep')
                intervened[lo:hi] = m.detach().cpu().numpy().reshape(-1)
        effect = baseline - intervened   # positive => patching decreases clean-answer margin
        boot = rng.choice(effect, size=(1000, n), replace=True).mean(axis=1)
        ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
        summary.append({
            'module': module_name, 'position': pos, 'feature_id': feat,
            'sfc_effect': float(row.sfc_effect), 'mean_delta_margin': float(effect.mean()),
            'median_delta_margin': float(np.median(effect)),
            'frac_positive': float((effect > 0).mean()),
            'bootstrap_ci_low': float(ci_lo), 'bootstrap_ci_high': float(ci_hi),
            'n_test': n, 'patch_type': 'paired_clean_corrupted', 'sae_error': 'keep'
        })
        for i in range(n):
            details.append({
                'module': module_name, 'position': pos, 'feature_id': feat,
                'example_index': i, 'clean_prefix': clean[i], 'patch_prefix': patch[i],
                'base_margin': baseline[i], 'patched_margin': intervened[i],
                'delta_margin': effect[i],
            })
        pd.DataFrame(summary).to_csv(out_dir / 'single_feature_summary.csv', index=False)
        pd.DataFrame(details).to_csv(out_dir / 'single_feature_per_example.csv', index=False)
        print(f'[{rank}/{len(candidates)}] {module_name} pos={pos} fid={feat}: '
              f'mean_delta={effect.mean():+.5f} CI=[{ci_lo:+.5f},{ci_hi:+.5f}] '
              f'positive={((effect > 0).mean()):.1%}', flush=True)

    print('\nDone. Results:', (out_dir / 'single_feature_summary.csv').resolve(), flush=True)
    print(pd.DataFrame(summary).sort_values('mean_delta_margin', ascending=False).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
