#!/usr/bin/env python3
"""Prepare IMDB dev-128 rows and run N=4 M6 cross-check against cached circuit_graphs/v1/tokens."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

import numpy as np                                          # noqa: E402
from sfc_alti.io_utils import read_json, write_json         # noqa: E402
from sfc_alti import attribution_graph as AG                # noqa: E402
from sfc_alti import dataset_profile as P                   # noqa: E402
from sfc_alti.imdb_compat import activate_dataset, ensure_imdb_dev128, check_valid_alignment  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sae-set', default='topk_k64_x16')
    p.add_argument('--pipeline-run', default='v1')
    p.add_argument('--stage-a-run', default='v1')
    p.add_argument('--dev-run', default='imdb_dev128')
    p.add_argument('--n-check', type=int, default=4)
    p.add_argument('--tol', type=float, default=1e-5)
    p.add_argument('--device', default='auto')
    args = p.parse_args()

    base = P.base_dir('imdb', ROOT)
    dev_path, dev_payload = ensure_imdb_dev128(base, sae_set=args.sae_set, dev_run=args.dev_run)
    print(f"[OK] dev-128 ready: {dev_path} (n={dev_payload['n_rows']}, labels={dev_payload['label_counts']})")

    activate_dataset('imdb')
    import run_token_test1000 as T
    from types import SimpleNamespace

    runner = T.Runner(SimpleNamespace(
        sae_set=args.sae_set,
        pipeline_run=args.pipeline_run,
        stage_a_run=args.stage_a_run,
        dev_source='v1',
        dev_source_rows=args.dev_run,
        run_id='m6_verify_tmp',
        device=args.device,
        exactness_tolerance=1e-3,
    ))
    rows = runner.test_rows()
    align = check_valid_alignment('imdb', base, rows)
    print(f"[OK] Official test alignment verified: N_valid={align['filtered_valid_size']}, "
          f"N_skipped={align['excluded_over_length_count']}, raw={align['raw_pool_size']}, "
          f"len_mean={align['token_len_mean']:.2f}, len_med={align['token_len_median']:.1f}, len_max={align['token_len_max']}")

    max_err = 0.0
    checked = []
    for row in rows[: args.n_check]:
        fb, batch = runner.frozen(row['text'])
        recomp = AG.replacement_token_scores(fb).double().cpu().numpy()
        sdir = T.sample_dir(row)
        saved_p = runner.stage_a / 'tokens' / sdir / 'scores.json'
        saved = read_json(saved_p)
        saved_ids = saved['input_ids']
        got_ids = batch['input_ids'][0].tolist()
        if saved_ids != got_ids:
            raise AssertionError(f"Tokenization mismatch on {row['sample_id']}")
        saved_sc = np.asarray(saved['methods']['graph_feature_paths']['scores'], float)
        err = float(np.abs(recomp - saved_sc).max())
        max_err = max(max_err, err)
        checked.append(dict(sample_id=row['sample_id'], T=fb.T, max_abs_err=err))
        print(f"  {row['sample_id']} (T={fb.T}): max |recomp - cached M6| = {err:.2e}")

    print(f"[RESULT] N={args.n_check} max abs error vs cached M6 = {max_err:.2e} (tol={args.tol:.1e})")
    out_p = base / args.sae_set / 'token_sources' / args.dev_run / 'm6_crosscheck.json'
    write_json(out_p, dict(alignment=align, checked=checked, max_abs_err=max_err, passed=(max_err < args.tol)))
    if max_err >= args.tol:
        raise SystemExit(f'M6 cross-check FAILED: {max_err:.2e} >= {args.tol:.1e}')


if __name__ == '__main__':
    main()
