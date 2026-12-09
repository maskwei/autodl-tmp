#!/usr/bin/env python3
"""Freeze the base of the TopK workflow for another dataset (IMDB): model, data roles, evaluation rows.

    python SFC-ALTI/scripts/prepare_dataset_base.py --dataset imdb            (workspace root, GPU)

Writes only results / bert_topk / bert_<dataset>/ (refuses to overwrite different content):
  manifest.json        SST-2 manifest config (read-only source) with dataset / checkpoint / revision /
                       class mapping replaced; model identity of the loaded classifier
  data_partitions.json data_loader.load_data roles (same seed / hash buckets / test-text exclusion as SST-2):
                       train (cap train_samples, SAE-side), validation (SAE quality, cap 200), discovery 128,
                       causal_validation 128, test (200 held-out IMDB test rows for SAE-stack quality only; never
                       the evaluation rows).  Adaptation, as in the earlier IMDB run: the <= 200-token filter is
                       applied to a fixed reserve of RESERVE rows per role BEFORE the first N rows are taken.
  dev_pool.json        rows of buckets 70-99 that pass the filter and are in no role above, in salted-hash order:
                       concept development 256 / confirmation 256 (label-balanced) / token development 64
                       (dataset_profile.dev_pool_split; IMDB has no validation split, these replace GLUE validation)
  eval_rows_official.json, eval_rows_balanced.json   evaluation rows (dataset_profile.EVAL_SETS)
  data_protocol.json   counts, provenance, label composition, disjointness checks
  model_check.json     accuracy (reported only): SAE-quality rows, evaluation rows, full IMDB test (truncated at 512)
"""
import argparse
import copy
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
# Set before importing torch or loading a CUDA model with deterministic algorithms.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_DATASETS_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
from sfc_alti import dataset_profile as P      # noqa: E402


def say(x):
    print(time.strftime('%H:%M:%S ') + str(x), flush=True)


CODE_KEYS = ('profile_module_sha256',)       # code provenance, not data: may change while the frozen data stay identical


def freeze(path, value, force=False):
    """Write once; an existing file must be identical (frozen roles never change silently).  Code-provenance keys
    (CODE_KEYS) are not part of the comparison: when only they differ, the file keeps its original value and the
    new code hash is appended to 'code_versions' (one entry per distinct hash)."""
    from sfc_alti.io_utils import read_json, write_json
    import json
    norm = lambda v: json.loads(json.dumps(v, default=str))
    data = lambda v: {k: x for k, x in norm(v).items() if k not in CODE_KEYS and k != 'code_versions'} if isinstance(v, dict) else norm(v)
    if path.exists() and not force:
        old = read_json(path)
        if data(old) != data(value):
            diff = sorted(k for k in set(data(old)) | set(data(value)) if data(old).get(k) != data(value).get(k)) if isinstance(old, dict) else []
            raise SystemExit(f'{path} exists with different content{" in " + str(diff) if diff else ""}: frozen inputs changed '
                             '(investigate; never overwrite silently)')
        if isinstance(old, dict) and any(k in value for k in CODE_KEYS):
            versions = old.get('code_versions', [{k: old[k] for k in CODE_KEYS if k in old}])
            now = {k: value[k] for k in CODE_KEYS if k in value}
            if now not in versions:
                versions.append(now)
                write_json(path, dict(old, code_versions=versions))
                say(f'{path.name}: data identical; code version {now} recorded in code_versions')
        return
    write_json(path, value)


def accuracy(model, tokenizer, texts, labels, device, max_length, batch=32):
    import torch
    correct, preds = 0, []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            enc = tokenizer(texts[i:i + batch], return_tensors='pt', padding=True, truncation=True, max_length=max_length,
                            return_token_type_ids=False).to(device)
            p = model(**enc).logits.argmax(-1).tolist()
            preds += p
            correct += sum(int(a == b) for a, b in zip(p, labels[i:i + batch]))
    return dict(n=len(texts), accuracy=correct / max(1, len(texts)), predicted_positive=sum(preds), predicted_negative=len(preds) - sum(preds))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True, choices=sorted(P.PROFILES))
    ap.add_argument('--device', default='auto')
    ap.add_argument('--skip-full-test-accuracy', action='store_true', help='skip the 25k-row accuracy (reporting only)')
    args = ap.parse_args()
    import fcntl
    import torch
    from sfc_alti.io_utils import read_json, write_json, canonical_hash
    from sfc_alti.model_loader import load_model
    from sfc_alti.data_loader import load_data, validate_disjoint, text_hash
    from dataset_adapter import load_pinned
    if text_hash('A  b\nC ') != P.text_hash('A  b\nC '):
        raise AssertionError('dataset_profile.text_hash differs from data_loader.text_hash')

    prof = P.profile(args.dataset)
    base = P.base_dir(args.dataset, ROOT)
    base.mkdir(parents=True, exist_ok=True)
    lock = open(base / '.prepare.lock', 'a+')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit(f'another prepare process is writing {base}')

    # ---- configuration: the frozen SST-2 config, dataset-specific fields only
    sst2_manifest_path = ROOT / 'results' / 'bert' / 'bert_sst2' / 'manifest.json'
    sst2 = read_json(sst2_manifest_path)
    cfg = copy.deepcopy(sst2['config'])
    cfg.update(dataset=args.dataset, checkpoint=prof['checkpoint'], revision=prof['revision'],
               class_to_dataset_label=dict(prof['class_to_dataset_label']), experiment_id=f'bert_{args.dataset}')
    cfg['activation_floor'] = float(cfg['activation_floor'])
    if cfg['max_length'] != P.MAX_LENGTH or cfg['length_policy'] != 'skip':
        raise ValueError('SST-2 manifest is not max_length 200 / skip: the frozen protocol differs from expectation')
    run_cfg = dict(cfg, device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    model, tok, meta = load_model(run_cfg)
    if meta['weights_sha256'] != prof['weights_sha256']:
        raise ValueError(f"classifier weights differ from the earlier IMDB experiments ({meta['weights_sha256']})")
    say(f"model {meta['checkpoint']} @ {meta['resolved_revision']}  fingerprint {meta['model_fingerprint'][:16]} "
        f"(earlier runs {prof['model_fingerprint'][:16]}: {'same' if meta['model_fingerprint'] == prof['model_fingerprint'] else 'DIFFERENT'})")
    manifest = dict(schema='dataset_base_v1', dataset=args.dataset, config=cfg,
                    model={k: meta[k] for k in ('checkpoint', 'resolved_revision', 'requested_revision', 'model_type', 'layers', 'hidden_size',
                                                'num_attention_heads', 'id2label', 'class_to_dataset_label', 'weights_sha256', 'tokenizer',
                                                'vocabulary_sha256', 'special_token_ids', 'model_fingerprint')},
                    config_source=dict(path=str(sst2_manifest_path), sha256=canonical_hash(sst2['config']),
                                       replaced=['dataset', 'checkpoint', 'revision', 'class_to_dataset_label', 'experiment_id']),
                    model_provenance='notebooks/bert_imdb_only/14_BERT_IMDB_Only_SFC_Concept_IG.ipynb cell 1; CODE_REUSE_AUDIT.md',
                    earlier_fingerprint_match=meta['model_fingerprint'] == prof['model_fingerprint'])
    freeze(base / 'manifest.json', manifest)

    # ---- data
    data, prov = load_pinned(args.dataset)
    test = data['test']
    if len(test) != prof['test_size']:
        raise ValueError(f'unexpected test size {len(test)}')
    lo, hi = prof['test_negative_block']
    labels = test['label']
    if set(labels[lo:hi]) != {0} or set(labels[hi:]) != {1}:
        raise ValueError('IMDB test order is not label-0 block then label-1 block: the balanced appendix definition does not hold')
    fits = lambda t: len(tok(t)['input_ids']) <= cfg['max_length']
    ntok = lambda t: len(tok(t)['input_ids'])
    evals = {}
    for name in P.EVAL_SETS:
        inc, skip = P.select_eval_rows(args.dataset, name, lambda i: test[i]['text'], lambda i: test[i]['label'], ntok, cfg['max_length'])
        labs = [r['label'] for r in inc]
        evals[name] = dict(eval_set=name, description=P.EVAL_SETS[name]['description'], considered=len(P.EVAL_SETS[name]['indices']),
                           included=inc, skipped=skip, n_included=len(inc), n_skipped=len(skip),
                           gold_label_counts={'0': labs.count(0), '1': labs.count(1)})
        say(f"eval set {name}: considered {evals[name]['considered']}, included {len(inc)}, skipped {len(skip)}, gold labels {evals[name]['gold_label_counts']}")
    eval_indices = {i for s in P.EVAL_SETS.values() for i in s['indices']}

    reserve = dict(cfg, num_samples=P.RESERVE, discovery_samples=P.RESERVE, causal_samples=P.RESERVE)
    raw, source = load_data(reserve, source_datasets=data)
    take = lambda rows, n: [r for r in rows if fits(r['text'])][:n]
    n_val = max(cfg['sae_validation_samples'], cfg['num_samples'])
    parts = dict(train=raw['train'][:cfg['train_samples']], validation=take(raw['validation'], n_val),
                 discovery=take(raw['discovery'], cfg['discovery_samples']),
                 causal_validation=take(raw['causal_validation'], cfg['causal_samples']),
                 test=take([r for r in raw['test'] if int(r['sample_id'].rsplit(':', 1)[1]) not in eval_indices], cfg['num_samples']))
    for role, n in (('validation', n_val), ('discovery', cfg['discovery_samples']), ('causal_validation', cfg['causal_samples']),
                    ('test', cfg['num_samples'])):
        if len(parts[role]) != n:
            raise RuntimeError(f'only {len(parts[role])} eligible {role} rows (need {n}); raise the reserve')
    counts = validate_disjoint(parts)
    chosen = {r['sample_id'] for role in ('validation', 'discovery', 'causal_validation') for r in parts[role]}
    pool = [dict(r, original_index=int(r['sample_id'].rsplit(':', 1)[1]))
            for role in ('validation', 'discovery', 'causal_validation') for r in raw[role]
            if r['sample_id'] not in chosen and fits(r['text'])]
    pool = P.pool_order(pool, args.dataset)
    split = P.dev_pool_split(pool, args.dataset)
    # ---- disjointness: every frozen role vs every other and vs the whole test split
    test_hashes = {text_hash(t) for t in test['text']}
    role_hashes = {role: {r['text_hash'] for r in rows} for role, rows in parts.items()}
    pool_hashes = {k: {r['text_hash'] for r in split[k]} for k in ('dev', 'confirmation', 'token_dev')}
    for k, hs in pool_hashes.items():
        if hs & test_hashes or any(hs & v for v in role_hashes.values()):
            raise ValueError(f'{k} rows overlap the test split or a data partition')
    if pool_hashes['dev'] & pool_hashes['confirmation'] or pool_hashes['token_dev'] & (pool_hashes['dev'] | pool_hashes['confirmation']):
        raise ValueError('development pool roles overlap')
    if any(role_hashes[r] & test_hashes for r in ('train', 'validation', 'discovery', 'causal_validation')):
        raise ValueError('training-side role overlaps the test split')
    if role_hashes['test'] & {r['text_hash'] for e in evals.values() for r in e['included']}:
        raise ValueError('SAE held-out test role overlaps the evaluation rows')
    freeze(base / 'data_partitions.json', parts)
    freeze(base / 'dev_pool.json', dict(split, rule='dataset_profile.dev_pool_split', reserve_per_role=P.RESERVE,
                                        source_roles=['validation', 'discovery', 'causal_validation'], sizes=P.DEV_SIZES))
    for name, e in evals.items():
        freeze(base / f'eval_rows_{name}.json', e)
    from sfc_alti import dataset_profile
    freeze(base / 'data_protocol.json', dict(
        dataset=args.dataset, pinned_source=prov, load_data_source=source, reserve_per_role=P.RESERVE, counts=counts,
        dev_pool_counts={k: len(split[k]) for k in ('dev', 'confirmation', 'token_dev')}, dev_pool_available=split['available'],
        confirmation_labels={str(l): sum(r['label'] == l for r in split['confirmation']) for l in (0, 1)},
        eval_sets={k: {kk: v[kk] for kk in ('description', 'considered', 'n_included', 'n_skipped', 'gold_label_counts')} for k, v in evals.items()},
        rules=dict(max_length=cfg['max_length'], length_policy='skip (no truncation) for every role except the SAE corpus, '
                   'which train_topk_sae truncates at max_length as for SST-2',
                   partitions='data_loader.load_data: seed-42 hash buckets 70/10/10/10 of IMDB train, IMDB test texts excluded; '
                              'fixed reserve per role, <= max_length filter, then first N',
                   test_role='200 IMDB test rows outside the evaluation indices, for SAE-stack quality only',
                   sae_corpus='train_topk_sae.build_corpus: every bucket < 70 IMDB train text + wikitext-2 windows'),
        profile_module_sha256=__import__('hashlib').sha256(Path(dataset_profile.__file__).read_bytes()).hexdigest()))
    say(f"partitions {counts}; dev pool {split['available']}")

    # ---- accuracy (reported only)
    check_path = base / 'model_check.json'
    if not check_path.exists() or args.skip_full_test_accuracy is False and 'full_test_truncated_512' not in read_json(check_path):
        dev = run_cfg['device']
        check = dict(note='reported only; nothing is selected with these numbers',
                     sae_quality_rows=accuracy(model, tok, [r['text'] for r in parts['validation']], [r['label'] for r in parts['validation']], dev, 512),
                     **{f'eval_{k}': accuracy(model, tok, [r['text'] for r in e['included']], [r['label'] for r in e['included']], dev, 512)
                        for k, e in evals.items()})
        if not args.skip_full_test_accuracy:
            say('accuracy on the full test split (25k rows, truncated at 512) ...')
            check['full_test_truncated_512'] = accuracy(model, tok, test['text'], labels, dev, 512)
        write_json(check_path, check)
        say(f'model check: {check}')
    say(f'PREPARE_COMPLETE {base}')


if __name__ == '__main__':
    main()
