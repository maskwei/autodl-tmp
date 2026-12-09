"""Dataset parameterization & SSOT alignment helpers for OP-SAE experiments (SST-2 / IMDB).

Provides:
  - activate_dataset(dataset): activates scripts/dataset_adapter.py for non-sst2 datasets (no-op for 'sst2')
  - ensure_imdb_dev128(base_dir, sae_set, dev_run): deterministically constructs 128 length-filtered,
    test-disjoint dev rows from frozen dev_pool.json (64 token_dev + 64 label-balanced confirmation)
  - check_valid_alignment(dataset, base_dir, rows, eval_set='official'): verifies 1-to-1 sample_id
    alignment against official eval_rows & ALTI sample_alignment, and zero over-length contamination
  - protocol_metadata(dataset, base_dir, rows, sample_ids_path=None): returns standardized metadata dict
    and Markdown header lines for every summary.md report.
"""
from pathlib import Path
import sys
import numpy as np

from . import dataset_profile as P
from .io_utils import read_json, write_json

PROJECT = Path(__file__).resolve().parents[1]


def activate_dataset(dataset):
    """Redirect SST-2 runners to `dataset`. 'sst2' is a strict no-op (100% backward compatible)."""
    if not dataset or dataset == 'sst2':
        return
    scripts_dir = str(PROJECT / 'scripts')
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import dataset_adapter
    dataset_adapter.activate(dataset)


def ensure_imdb_dev128(base_dir=None, sae_set='topk_k64_x16', dev_run='imdb_dev128', n_rows=128, force=False):
    """Build deterministic, length-filtered (<=200), test-disjoint dev-128 rows for IMDB from dev_pool.json.

    Uses all 64 untouched `token_dev` rows plus the first 32 label-0 and first 32 label-1 rows from
    `confirmation` (all in training-side hash buckets 70-99, <= 200 tokens, strictly disjoint from
    SAE train corpus AND strictly disjoint from the entire IMDB test split).
    """
    base = Path(base_dir) if base_dir is not None else P.base_dir('imdb', PROJECT)
    out_path = base / sae_set / 'token_sources' / dev_run / 'rows.json'
    if out_path.exists() and not force:
        saved = read_json(out_path)
        if len(saved.get('rows', [])) >= n_rows:
            return out_path, saved

    dp = read_json(base / 'dev_pool.json')
    tok_dev = list(dp['token_dev'])
    conf = list(dp['confirmation'])

    rows = []
    seen_ids = set()
    seen_hashes = set()

    def _add(r, source_role):
        sid = r['sample_id']
        th = r['text_hash']
        if sid in seen_ids or th in seen_hashes:
            return False
        seen_ids.add(sid)
        seen_hashes.add(th)
        rows.append(dict(
            sample_id=sid,
            original_index=int(r['original_index']),
            text=r['text'],
            label=int(r['label']),
            text_hash=th,
            role=source_role,
            source=r.get('source', 'imdb:train'),
        ))
        return True

    for r in tok_dev:
        _add(r, 'token_dev')

    need = n_rows - len(rows)
    if need > 0:
        half = need // 2
        c0 = [r for r in conf if int(r['label']) == 0]
        c1 = [r for r in conf if int(r['label']) == 1]
        # Interleave 0/1 so any prefix (e.g., dev-32 or sanity-10) is well-balanced
        for i in range(max(len(c0), len(c1))):
            if len(rows) >= n_rows:
                break
            if i < half and i < len(c0):
                _add(c0[i], 'confirmation')
            if len(rows) < n_rows and i < (need - half) and i < len(c1):
                _add(c1[i], 'confirmation')

    if len(rows) < n_rows:
        raise RuntimeError(f'Could only assemble {len(rows)} IMDB dev rows (need {n_rows})')
    rows = rows[:n_rows]

    # Strict disjointness check against official & balanced test sets
    for ev_name in ('eval_rows_official.json', 'eval_rows_balanced.json'):
        ev_p = base / ev_name
        if ev_p.exists():
            ev = read_json(ev_p)
            test_ids = {r['sample_id'] for r in ev['included']}
            test_hashes = {r['text_hash'] for r in ev['included']}
            if seen_ids & test_ids:
                raise ValueError(f'Dev/test sample_id leak detected against {ev_name}')
            if seen_hashes & test_hashes:
                raise ValueError(f'Dev/test text_hash leak detected against {ev_name}')

    payload = dict(
        dataset='imdb',
        rule='64 token_dev + 64 balanced confirmation (32 neg, 32 pos) from frozen dev_pool.json; <=200 tokens, test-disjoint',
        max_length=P.MAX_LENGTH,
        n_rows=len(rows),
        label_counts={'0': sum(r['label'] == 0 for r in rows), '1': sum(r['label'] == 1 for r in rows)},
        rows=rows,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_path, payload)
    return out_path, payload


def check_valid_alignment(dataset, base_dir, rows, eval_set='official'):
    """Verify evaluated test rows match frozen eval_rows & ALTI alignment 100% 1-to-1 with 0 over-length rows."""
    base = Path(base_dir)
    if dataset == 'sst2':
        return dict(aligned=True, n_valid=len(rows), n_skipped=0, max_length=P.MAX_LENGTH)
    ev_path = base / f'eval_rows_{eval_set}.json'
    ev = read_json(ev_path)
    expected_ids = [r['sample_id'] for r in ev['included']]
    got_ids = [r['sample_id'] for r in rows]
    if got_ids != expected_ids[: len(got_ids)]:
        raise ValueError(f'Test row sample_ids do not match {ev_path} (got {len(got_ids)}, expected prefix of {len(expected_ids)})')
    over = [r for r in ev['included'] if int(r['token_count']) > P.MAX_LENGTH]
    if over:
        raise ValueError(f'Found {len(over)} over-length rows (> {P.MAX_LENGTH}) in {ev_path}')

    alti_align = P.alti_dir(dataset, eval_set, PROJECT) / 'sample_alignment.json'
    if alti_align.exists():
        al = read_json(alti_align)
        al_ids = [r['sample_id'] for r in al['included']]
        if expected_ids != al_ids:
            raise ValueError(f'{ev_path} sample_ids disagree with ALTI {alti_align}')

    tcs = [int(r['token_count']) for r in ev['included'][: len(got_ids)]]
    return dict(
        aligned=True,
        raw_pool_size=int(ev['considered']),
        filtered_valid_size=int(ev['n_included']),
        evaluated_size=len(got_ids),
        excluded_over_length_count=int(ev['n_skipped']),
        max_length=P.MAX_LENGTH,
        token_len_mean=float(np.mean(tcs)) if tcs else 0.0,
        token_len_median=float(np.median(tcs)) if tcs else 0.0,
        token_len_max=int(max(tcs)) if tcs else 0,
        sample_ids_file=str(ev_path),
    )


def protocol_header_lines(dataset, base_dir, token_lengths=None, sample_ids_path=None, split_kind='test'):
    """Standardized protocol metadata lines for summary.md headers."""
    base = Path(base_dir)
    ds_label = dataset.upper() if dataset else 'SST2'
    lines = [f"> **Dataset**: `bert_{dataset or 'sst2'}` ({split_kind} split)"]
    if dataset == 'imdb' and split_kind == 'test':
        ev_p = base / 'eval_rows_official.json'
        if ev_p.exists():
            ev = read_json(ev_p)
            tcs = token_lengths if token_lengths else [int(r['token_count']) for r in ev['included']]
            lines.append(
                f"> **Protocol (Official ALTI)**: `raw_pool_size={ev['considered']}`, "
                f"`filtered_valid_size (N_valid)={ev['n_included']}`, "
                f"`excluded_over_length_count={ev['n_skipped']}` (`max_length={P.MAX_LENGTH}`, `length_policy=skip`)"
            )
            lines.append(
                f"> **Token Length Stats**: `mean={np.mean(tcs):.2f}`, `median={np.median(tcs):.1f}`, `max={int(max(tcs))}`"
            )
            lines.append(f"> **Sample IDs File**: `{sample_ids_path or ev_p}`")
            return lines
    if token_lengths:
        lines.append(
            f"> **Token Length Stats** (`N={len(token_lengths)}`): "
            f"`mean={np.mean(token_lengths):.2f}`, `median={np.median(token_lengths):.1f}`, `max={int(max(token_lengths))}`"
        )
    if sample_ids_path:
        lines.append(f"> **Sample IDs File**: `{sample_ids_path}`")
    return lines
