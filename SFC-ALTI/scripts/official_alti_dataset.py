#!/usr/bin/env python3
"""Original ALTI (M1) on the ALTI repository's evaluation protocol for another dataset (IMDB).

    python SFC-ALTI/scripts/official_alti_dataset.py --dataset imdb --eval-set official --stage all

The IMDB counterpart of scripts/official_comp_suff.py --methods original_alti (which is restricted to
SST-2 and is not modified): the same functions are called - official_scores (the 'ours' lines of the
upstream attributions.py), upstream_evaluator (upstream aupc.main, only methods_list replaced) and
notebook_metrics (upstream evaluation.ipynb: five drops / 6).  Protocol (dataset_profile.EVAL_SETS):
rows in original test order, tokenised without truncation, > 200 tokens (CLS/SEP included) skipped
without refill (attributions.py:107-116, aupc.py:48-62), target = argmax of the original model,
bins 1/5/10/20/50 %.  The evaluator receives exactly the considered raw rows in order, so its own
skip rule reproduces the alignment (checked).

Output (same layout as the SST-2 baseline, so the downstream scripts read it unchanged):
  results / bert_topk / bert_<dataset>/official_protocol/<set folder>/original_alti/
    identity.json  sample_alignment.json  attributions/sample_XXXXX.json  data/bert_<dataset>_attributions.npy
    data/AUPC/bert_<dataset>_{comp,suff}_bins.json  per_sample_metrics.json  summary.json
Stages: align (tokenisation only: alignment file needed by the Part-1 pipeline before any scoring),
attribute, evaluate, all.  Resumable (per-sample files), one writer (lock), identity-checked.
"""
import argparse
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from sfc_alti import dataset_profile as P      # noqa: E402


def say(x):
    print(time.strftime('%H:%M:%S ') + str(x), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True, choices=sorted(P.PROFILES))
    ap.add_argument('--eval-set', choices=sorted(P.EVAL_SETS), default='official')
    ap.add_argument('--stage', choices=['align', 'attribute', 'evaluate', 'all'], default='all')
    ap.add_argument('--device', default='auto')
    args = ap.parse_args()
    import fcntl
    import numpy as np
    import torch
    from datasets import Dataset
    from official_comp_suff import official_scores, upstream_evaluator, notebook_metrics, working_directory, file_hash
    from sfc_alti.io_utils import read_json, write_json
    from sfc_alti.model_loader import load_model

    base = P.base_dir(args.dataset, ROOT)
    manifest = read_json(base / 'manifest.json')
    rows_file = read_json(base / f'eval_rows_{args.eval_set}.json')
    out = P.alti_dir(args.dataset, args.eval_set, ROOT)
    out.mkdir(parents=True, exist_ok=True)
    lock = open(out / 'run.lock', 'a+')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit(f'another process is writing {out}')
    cfg = dict(manifest['config'])
    cfg['activation_floor'] = float(cfg['activation_floor'])
    cfg['revision'] = manifest['model']['resolved_revision']
    cfg['device'] = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if cfg['max_length'] != 200:
        raise ValueError('official ALTI length limit is 200')
    model, tokenizer, metadata = load_model(cfg)
    if metadata['model_fingerprint'] != manifest['model']['model_fingerprint']:
        raise ValueError('classifier differs from the base manifest')
    alti_root = Path(cfg['alti_root']).resolve()
    identity = dict(schema=1, dataset=args.dataset, eval_set=args.eval_set, description=rows_file['description'],
                    considered_indices=list(P.EVAL_SETS[args.eval_set]['indices']), eval_rows_sha256=file_hash(base / f'eval_rows_{args.eval_set}.json'),
                    order='original dataset order, no shuffling / dedup / refill', skip='tokenized length including CLS/SEP > 200',
                    model_fingerprint=metadata['model_fingerprint'], model_weights_sha256=metadata['weights_sha256'],
                    checkpoint=metadata['checkpoint'], resolved_revision=metadata['resolved_revision'], methods='original_alti',
                    bins=[0, .01, .05, .1, .2, .5], aggregation='upstream evaluation.ipynb: sum five drops / 6',
                    upstream_sources={n: file_hash(alti_root / n) for n in ('attributions.py', 'aupc.py', 'evaluation.ipynb',
                                                                              'src/contributions.py', 'src/utils_contributions.py')},
                    adapter_sha256=file_hash(Path(__file__)), shared_functions_sha256=file_hash(ROOT / 'scripts' / 'official_comp_suff.py'))
    if (out / 'identity.json').exists():
        if read_json(out / 'identity.json') != read_json_roundtrip(identity):
            raise SystemExit(f'{out}/identity.json differs: inputs or protocol changed; refusing to overwrite')
    else:
        write_json(out / 'identity.json', identity)
    device = next(model.parameters()).device
    from dataset_adapter import load_pinned
    test = load_pinned(args.dataset)[0]['test']
    considered = list(P.EVAL_SETS[args.eval_set]['indices'])
    included, skipped = [], []
    for i in considered:
        text = test[i]['text']
        ids = tokenizer(text, return_tensors='pt', return_token_type_ids=False)['input_ids'][0].tolist()
        if len(ids) > 200:
            skipped.append(dict(dataset_index=i, token_count=len(ids)))
            continue
        included.append(dict(dataset_index=i, sample_id=P.eval_sample_id(args.dataset, i), token_count=len(ids)))
    frozen = rows_file['included']
    if [r['sample_id'] for r in frozen] != [r['sample_id'] for r in included]:
        raise ValueError('frozen evaluation rows differ from the recomputed protocol rows')
    write_json(out / 'sample_alignment.json', dict(considered=len(considered), included=included, skipped=skipped))
    say(f'ALIGN {args.dataset}/{args.eval_set}: considered {len(considered)}, included {len(included)}, skipped {len(skipped)}')
    if args.stage == 'align':
        return
    by_index = {r['original_index']: r for r in frozen}
    records = []
    for n, inc in enumerate(included, 1):
        i = inc['dataset_index']
        row = by_index[i]
        batch = tokenizer(row['text'], return_tensors='pt', return_token_type_ids=False).to(device)
        ids = batch['input_ids'][0].tolist()
        path = out / 'attributions' / f'sample_{i:05d}.json'
        if path.exists():
            record = read_json(path)
            if record['input_ids'] != ids or record['sample_id'] != row['sample_id'] or record['text_hash'] != row['text_hash']:
                raise ValueError(f'cached attribution mismatch: {path}')
        else:
            if args.stage == 'evaluate':
                raise FileNotFoundError(f'missing attribution {path}')
            t0 = time.time()
            scores, logits = official_scores(model, batch, alti_root)
            target = int(logits.argmax(-1).item())
            record = dict(sample_id=row['sample_id'], role='test', text_hash=row['text_hash'], gold_label=row['label'],
                          input_ids=ids, tokens=tokenizer.convert_ids_to_tokens(ids), target_class=target,
                          original_probability=float(logits.softmax(-1)[0, target]), model_fingerprint=metadata['model_fingerprint'],
                          fixture_only=False, methods={'original_alti': {'scores': scores.tolist(), 'runtime_seconds': time.time() - t0}})
            write_json(path, record)
        records.append(record)
        if n == 1 or n % 25 == 0:
            say(f'OFFICIAL_ATTR {n}/{len(included)} {row["sample_id"]}')
    if args.stage == 'attribute':
        return
    if (out / 'summary.json').exists():
        say(f"summary exists: {read_json(out / 'summary.json')['methods']}"); return
    prefix = f'bert_{args.dataset}'
    (out / 'data').mkdir(exist_ok=True)
    npy = out / 'data' / f'{prefix}_attributions.npy'
    tmp = npy.with_suffix('.npy.tmp')
    with tmp.open('wb') as f:
        np.save(f, {'ours': [np.asarray(r['methods']['original_alti']['scores']) for r in records]})
    os.replace(tmp, npy)
    raw = Dataset.from_dict({'text': [test[i]['text'] for i in considered], 'label': [int(test[i]['label']) for i in considered]})
    evaluate = upstream_evaluator(alti_root, model, tokenizer, raw, ['ours'])
    for kind in ('comp', 'suff'):
        say(f'UPSTREAM_AUPC_START={kind}')
        with working_directory(out):
            evaluate(SimpleNamespace(model='bert', dataset=args.dataset, samples=len(considered), fidelity_type=kind,
                                     bins=True, max_len=200, max_skip=30, test=False))
    comp = read_json(out / 'data' / 'AUPC' / f'{prefix}_comp_bins.json')
    suff = read_json(out / 'data' / 'AUPC' / f'{prefix}_suff_bins.json')
    if len(comp['ours']) != len(records) or len(suff['ours']) != len(records):
        raise ValueError('upstream evaluator skipped a different number of rows than the alignment')
    metrics = notebook_metrics(comp, suff)
    targets = [r['target_class'] for r in records]
    gold = [r['gold_label'] for r in records]
    summary = dict(protocol=identity, sample_count=len(records), skipped_samples=len(skipped),
                   methods={'original_alti': {k: {'mean': metrics['ours'][k]['mean']} for k in ('comp', 'suff')}},
                   gold_label_counts={'0': gold.count(0), '1': gold.count(1)},
                   predicted_class_counts={'0': targets.count(0), '1': targets.count(1)},
                   accuracy_on_rows=sum(int(a == b) for a, b in zip(targets, gold)) / len(records))
    write_json(out / 'per_sample_metrics.json', metrics)
    write_json(out / 'summary.json', summary)
    say(f"OFFICIAL_SUMMARY {out / 'summary.json'}: {summary['methods']} predicted {summary['predicted_class_counts']} gold {summary['gold_label_counts']}")


def read_json_roundtrip(value):
    import json
    return json.loads(json.dumps(value, default=str))


if __name__ == '__main__':
    main()
