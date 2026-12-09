#!/usr/bin/env python3
"""Configured ALTI / ReLU-L1 Concept IG evaluation; no training or GPU queue.

The saved SST2 ConceptIG, causal-weight fitter, upstream aupc adapter and
bootstrap implementation remain the numerical authorities. This module handles
input discovery, separate SAE identities, fixed samples, stages and artifacts.
inspect/report import no Torch and never load a classifier.
"""
from __future__ import annotations

def _bert_paths():
    """Load the shared relocation helper without requiring a package install."""
    import importlib
    import sys
    from pathlib import Path
    project = next(p for p in Path(__file__).resolve().parents if (p / 'sfc_alti').is_dir())
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    return importlib.import_module('sfc_alti.result_paths')


import argparse
import ast
from contextlib import contextmanager, redirect_stdout
import copy
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
STAGES = ('inspect', 'causal', 'smoke', 'attribution', 'evaluation', 'report', 'all')
NAMES = {'original': 'original_sae_concept_ig', 'mixed': 'mixed_sae_concept_ig'}
RATIOS = [0.01, 0.05, 0.1, 0.2, 0.5]


class InputError(ValueError):
    pass


def read_json(path, default=None):
    if path is None or not Path(path).is_file():
        return default
    return _bert_paths().loads_result_json(Path(path).read_text(encoding='utf-8-sig'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
        separators=(',', ':'), default=str, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
        default=str, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, keys)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def mode_value(value, mode, modes):
    if isinstance(value, dict):
        return value.get(mode)
    if value is not None and len(modes) > 1 and not isinstance(value, int):
        raise InputError('Both SAE families require separate original/mixed feature paths/configs')
    return value


def find_catalog(project):
    """Discover from actual manifests, not a presumed experiment directory."""
    runs, scopes = [], []
    for path in sorted((project / 'results').glob('*/manifest.json')):
        value = read_json(path)
        if value and value.get('model') and not value['model'].get('fixture'):
            runs.append(dict(path=str(path.parent), manifest=value))
    for path in sorted((project / 'results').glob('*/sfc/*/analysis/identity.json')):
        identity = read_json(path)
        scopes.append(dict(path=str(path.parent.parent), identity=identity))
    return dict(runs=runs, scopes=scopes)


def checkpoint_snapshot(project, checkpoint, revision):
    if checkpoint and Path(checkpoint).is_dir():
        return Path(checkpoint).resolve()
    if not checkpoint:
        return None
    path = project / 'cache/huggingface/hub' / ('models--' + checkpoint.replace('/', '--')) / 'snapshots'
    if revision and (path / revision).is_dir():
        return path / revision
    choices = list(path.glob('*/config.json'))
    return choices[0].parent if len(choices) == 1 else None


def resolve_config(raw):
    cfg = copy.deepcopy(raw)
    if 'SAE_ACTIVATION_TOPK' in cfg:
        raise InputError('SAE_ACTIVATION_TOPK is invalid for the verified ReLU-L1 SAE')
    project = Path(cfg.get('PROJECT') or ROOT).resolve()
    cfg['PROJECT'] = str(project)
    cfg.setdefault('DATASET', 'imdb')
    if cfg['DATASET'] not in ('sst2', 'imdb', 'yelp'):
        raise InputError('DATASET must be sst2, imdb or yelp')
    cfg.setdefault('MODEL_NAME', 'bert_' + cfg['DATASET'])
    cfg.setdefault('SAE_MODE', 'both')
    if cfg['SAE_MODE'] not in ('original', 'mixed', 'both'):
        raise InputError('SAE_MODE must be original/mixed/both')
    modes = ['original', 'mixed'] if cfg['SAE_MODE'] == 'both' else [cfg['SAE_MODE']]
    cfg['MODES'] = modes
    cfg.setdefault('SAE_ARCHITECTURE', 'relu_l1')
    if cfg['SAE_ARCHITECTURE'] != 'relu_l1':
        raise InputError('This deployment loads the verified ReLU-L1 architecture only')
    cfg.setdefault('SAE_LAYERS', list(range(12)))
    cfg.setdefault('SAE_HOOK_POSITION', 'attention.output.LayerNorm')
    cfg.setdefault('TEST_SIZE', 1000)
    cfg.setdefault('CALIBRATION_SIZE', 300 if cfg['DATASET'] == 'imdb' else None)
    cfg.setdefault('RUN_STAGE', 'inspect')
    if cfg['RUN_STAGE'] not in STAGES:
        raise InputError('Unknown RUN_STAGE: ' + str(cfg['RUN_STAGE']))
    cfg.setdefault('RESUME', True)
    cfg.setdefault('DEVICE', 'cuda')
    cfg.setdefault('BATCH_SIZE', None)
    cfg.setdefault('SAVE_CONCEPT_MATRICES', True)
    cfg.setdefault('SMOKE_SAMPLES', 2)
    cfg.setdefault('OUTPUT_ROOT', str(project / 'results/configured_comp_suff'))
    if not cfg['SAE_LAYERS'] or len(set(cfg['SAE_LAYERS'])) != len(cfg['SAE_LAYERS']):
        raise InputError('SAE_LAYERS must contain unique layer indices')
    if cfg['TEST_SIZE'] < 1 or cfg['SMOKE_SAMPLES'] < 1:
        raise InputError('Sample counts must be positive')
    catalog = find_catalog(project)
    targets = [r for r in catalog['runs'] if r['manifest']['config'].get('dataset') == cfg['DATASET']]
    fingerprints = {r['manifest']['model']['model_fingerprint'] for r in targets}
    if len(fingerprints) > 1 and not cfg.get('MODEL_MANIFEST'):
        raise InputError('Multiple classifier identities found; set MODEL_MANIFEST explicitly')
    manifest_path = cfg.get('MODEL_MANIFEST') or (str(Path(targets[0]['path']) / 'manifest.json') if targets else None)
    manifest = read_json(manifest_path, {})
    cfg['MODEL_MANIFEST'] = manifest_path
    cfg['MODEL_CHECKPOINT'] = cfg.get('MODEL_CHECKPOINT') or manifest.get('config', {}).get('checkpoint')
    cfg['MODEL_REVISION'] = cfg.get('MODEL_REVISION') or manifest.get('config', {}).get('revision')
    cfg['TOKENIZER_PATH'] = cfg.get('TOKENIZER_PATH') or cfg['MODEL_CHECKPOINT']
    cfg['MODEL_FINGERPRINT'] = manifest.get('model', {}).get('model_fingerprint')
    cfg['MODEL_SNAPSHOT'] = str(checkpoint_snapshot(project, cfg['MODEL_CHECKPOINT'], cfg['MODEL_REVISION']) or '')
    cfg['DATA_PATH'] = cfg.get('DATA_PATH') or (str(Path(manifest_path).parent / 'data_partitions.json') if manifest_path else None)
    if not raw.get('DATA_PATH'):
        candidates = {}
        for run in catalog['runs']:
            path = Path(run['path']) / 'data_partitions.json'
            data = read_json(path, {})
            group = data.get(cfg['DATASET'], data)
            if isinstance(group, dict) and len(group.get('test', [])) == cfg['TEST_SIZE']:
                candidates.setdefault(digest(group), str(path))
        if len(candidates) == 1:
            cfg['DATA_PATH'] = next(iter(candidates.values()))

    profiles = []
    for scope in catalog['scopes']:
        path = Path(scope['path']) / 'analysis/method_frozen.json'
        frozen = read_json(path)
        if frozen and frozen.get('config', {}).get('model') == 'bert_sst2':
            profiles.append((path, frozen))
    source_profile = cfg.get('FORMAL_PROFILE_PATH') or (str(profiles[-1][0]) if profiles else None)
    profile_document = read_json(source_profile, {})
    profile = profile_document.get('config', {})
    cfg['FORMAL_PROFILE_PATH'] = source_profile
    cfg['NUMERICS'] = copy.deepcopy(profile.get('numerics', {}))
    for field, default in [('SEED', profile.get('seed')), ('IG_STEPS', cfg['NUMERICS'].get('steps')),
            ('IG_BASELINE', profile.get('baseline')),
            ('BOOTSTRAP_SAMPLES', profile.get('bootstrap_repetitions')),
            ('CAUSAL_WEIGHTING_MODE', profile_document.get('weights', {}).get('estimator'))]:
        cfg[field] = cfg.get(field) if cfg.get(field) is not None else default
    if cfg['IG_STEPS'] is not None:
        cfg['NUMERICS']['steps'] = cfg['IG_STEPS']
    if cfg.get('IG_MAX_STEPS') is not None:
        cfg['NUMERICS']['max_steps'] = cfg['IG_MAX_STEPS']
    if cfg['BATCH_SIZE'] is None:
        cfg['BATCH_SIZE'] = cfg['NUMERICS'].get('internal_batch_size')
    if cfg['BATCH_SIZE'] is not None:
        cfg['NUMERICS']['internal_batch_size'] = cfg['BATCH_SIZE']
    cfg['COMP_SUFF_BUDGETS'] = cfg.get('COMP_SUFF_BUDGETS') or manifest.get('config', {}).get('ratios') or RATIOS
    cfg['PERTURBATION_MODE'] = cfg.get('PERTURBATION_MODE') or 'official_delete'
    cfg['METHODS'] = cfg.get('METHODS') or ['original_alti'] + [NAMES[m] for m in modes]
    if cfg['METHODS'] != ['original_alti'] + [NAMES[m] for m in modes]:
        raise InputError('METHODS must match SAE_MODE and include Original ALTI first')
    cfg['ALTI_ROOT'] = cfg.get('ALTI_ROOT') or manifest.get('config', {}).get('alti_root')
    if not cfg['ALTI_ROOT']:
        choices = [p for p in (Path('/root/transformer-contributions'), project.parent / 'transformer-contributions') if (p / 'aupc.py').is_file()]
        cfg['ALTI_ROOT'] = str(choices[0]) if len(choices) == 1 else None

    bundles = {}
    for mode in modes:
        directory = cfg.get(mode.upper() + '_SAE_DIR')
        if not directory:
            candidates = []
            for run in catalog['runs']:
                candidate = Path(run['path']) / 'checkpoints'
                if not list(candidate.glob('layer_*/complete.json')):
                    continue
                mixed = bool(run['manifest']['config'].get('mixed_data_protocol_sha256'))
                same = run['manifest']['model']['model_fingerprint'] == cfg['MODEL_FINGERPRINT']
                if (mode == 'mixed' and mixed) or (mode == 'original' and not mixed and same):
                    candidates.append(candidate)
            directory = str(candidates[0]) if len(candidates) == 1 else None
        cfg[mode.upper() + '_SAE_DIR'] = directory
        first = next(iter(sorted(Path(directory).glob('layer_*/complete.json'))), None) if directory else None
        completion = read_json(first, {})
        eligible = [s for s in catalog['scopes'] if cfg['MODEL_FINGERPRINT'] and
            s['identity'].get('model') == cfg['MODEL_FINGERPRINT'] and completion and
            s['identity'].get('sae_hashes', {}).get(str(completion.get('layer'))) == completion.get('checkpoint_sha256')]
        complete = [s for s in eligible if (Path(s['path']) / 'analysis/method_frozen.json').is_file()]
        if len(complete) == 1:
            eligible = complete
        custom = mode_value(cfg.get('CONCEPT_SELECTION_CONFIG'), mode, modes) or {}
        if isinstance(custom, str):
            custom = read_json(custom)
            if not custom:
                raise InputError('Missing CONCEPT_SELECTION_CONFIG file')
        scope = custom.get('scope') or (eligible[-1]['path'] if len(eligible) == 1 else None)
        # Several compatible scopes require an explicit choice; no silent best-K selection.
        bundle = dict(custom, scope=scope, sae_dir=directory)
        if 'selection_decision_path' not in bundle and directory:
            decisions = []
            for run in targets:
                workflow = read_json(Path(run['path']) / 'workflow_config.json', {})
                decision = Path(run['path']) / 'search/selection_decision.json'
                if workflow.get('source') and (Path(workflow['source']) / 'checkpoints').resolve() == Path(directory).resolve() and decision.is_file():
                    decisions.append(str(decision))
            if len(decisions) == 1:
                bundle['selection_decision_path'] = decisions[0]
        for key, field, filename in [('candidate_pool_path', 'CANDIDATE_POOL_PATH', 'candidate_discovery.json'),
                ('causal_effect_path', 'CAUSAL_EFFECT_PATH', 'causal_selection.json')]:
            explicit = mode_value(cfg.get(field), mode, modes)
            bundle[key] = explicit or custom.get(key) or (str(Path(scope) / filename) if scope else None)
        if scope:
            for key, name in [('identity_path', 'identity.json'), ('weights_path', 'frozen_causal_weights.json'),
                    ('profile_path', 'method_frozen.json'), ('fixed_samples_path', 'fixed_samples.json')]:
                bundle.setdefault(key, str(Path(scope) / 'analysis' / name))
            bundle.setdefault('gate_paths', [str(Path(scope) / 'analysis' / n) for n in
                ('stage_a_gate.json', 'stage_b_gate.json', 'preflight_gate.json')])
        k = mode_value(cfg.get('CONCEPT_TOPK'), mode, modes)
        frozen = read_json(bundle.get('profile_path'), {}).get('config', {})
        identity_cfg = read_json(bundle.get('identity_path'), {}).get('config', {})
        bundle['concept_layer'] = custom.get('concept_layer', frozen.get('layer', identity_cfg.get('layer')))
        if k is None:
            decision = read_json(bundle.get('selection_decision_path'))
            if decision is not None:
                k = decision.get('selected_k')
            elif frozen:
                k = len(frozen.get('selected', [])) or None
        bundle['concept_topk'] = k
        bundles[mode] = bundle
    cfg['BUNDLES'] = bundles
    return cfg


def partitions(cfg):
    path = cfg.get('DATA_PATH')
    if not path or not Path(path).exists():
        raise InputError('DATA_PATH missing: supply saved rows/partitions, never resample')
    if Path(path).suffix == '.parquet':
        import pandas as pd
        data = pd.read_parquet(path).to_dict('records')
        data = [dict(row, original_index=i, sample_id=f"{cfg['DATASET']}:official_test:{i}") for i, row in enumerate(data)]
    else:
        data = read_json(path)
    if isinstance(data, dict) and cfg['DATASET'] in data:
        data = data[cfg['DATASET']]
    if isinstance(data, list):
        pool, groups = data, {}
    else:
        groups = data
        pool = [r for value in data.values() if isinstance(value, list) for r in value if isinstance(r, dict) and 'text' in r]

    def select(field, role, fallback):
        selector = cfg.get(field)
        if not selector:
            if role in groups:
                return copy.deepcopy(groups[role])
            for name in fallback:
                if name in groups:
                    return copy.deepcopy(groups[name])
            raise InputError(field + ' required: no matching saved partition')
        ids = read_json(selector)
        if isinstance(ids, dict):
            ids = ids.get('sample_ids', ids.get('ids', ids.get(role)))
        if not isinstance(ids, list) or not ids:
            raise InputError(field + ' must contain a nonempty ordered JSON list')
        # Full saved rows preserve split/source identities when there are several pools.
        if isinstance(ids[0], dict):
            return copy.deepcopy(ids)
        lookup = {}
        for row in pool:
            for key in (row.get('sample_id'), row.get('original_index')):
                if key is not None:
                    lookup.setdefault(key, []).append(row)
        rows = []
        for identifier in ids:
            matches = {digest(r): r for r in lookup.get(identifier, [])}
            if len(matches) != 1:
                raise InputError(f'{field}: missing/ambiguous ID {identifier!r}; use source-qualified IDs')
            rows.append(copy.deepcopy(next(iter(matches.values()))))
        return rows

    test = select('TEST_IDS_PATH', 'test', ())
    causal = select('CALIBRATION_IDS_PATH', 'calibration', ('causal_validation',))
    def clean(rows, role):
        for row in rows:
            if 'text' not in row or 'sample_id' not in row or 'label' not in row:
                raise InputError('Every saved row needs text, sample_id and label')
            row['content_sha256'] = hashlib.sha256(' '.join(row['text'].split()).encode()).hexdigest()
            row.setdefault('text_hash', row['content_sha256'])
            row['role'] = role
        if len({r['sample_id'] for r in rows}) != len(rows):
            raise InputError('Duplicate saved ' + role + ' sample ID')
        if len({r['content_sha256'] for r in rows}) != len(rows):
            raise InputError('Duplicate text in ' + role + ' partition')
        return rows
    test, causal = clean(test, 'test'), clean(causal, 'causal_validation')
    for field in ('sample_id', 'content_sha256'):
        if {r[field] for r in test} & {r[field] for r in causal}:
            raise InputError('Calibration/test overlap: ' + field)
    return test, causal


def sae_metadata(cfg, directory, layer):
    if not directory:
        raise InputError('SAE checkpoint directory not found')
    paths = list(Path(directory).glob(f'layer_{layer:02d}*/complete.json'))
    if not paths and (Path(directory) / 'complete.json').is_file():
        paths = [Path(directory) / 'complete.json']
    if len(paths) != 1:
        raise InputError(f'Expected one saved completion for layer {layer}, got {len(paths)}')
    completion = read_json(paths[0])
    train = completion.get('trainer_config', {})
    if completion.get('layer') != layer or completion.get('hook') != cfg['SAE_HOOK_POSITION']:
        raise InputError('SAE layer/hook mismatch: ' + str(paths[0]))
    if train.get('dict_class') != 'AutoEncoder' or 'StandardTrainer' not in completion.get('trainer', ''):
        raise InputError('Checkpoint is not the recorded ReLU-L1 AutoEncoder/StandardTrainer')
    for key in ('activation_dim', 'dict_size', 'l1_penalty'):
        if key not in train:
            raise InputError('Missing actual training hyperparameter ' + key)
    if not completion.get('activation_scaling') or not completion.get('loss_normalization'):
        raise InputError('Missing recorded SAE normalization/loss definition')
    checkpoint = _bert_paths().result_path(Path(cfg['PROJECT']) / completion['best_checkpoint'])
    if not checkpoint.is_file():
        raise InputError('Missing saved SAE checkpoint: ' + str(checkpoint))
    return dict(metadata_path=str(paths[0]), checkpoint_path=str(checkpoint.resolve()),
        completion=completion, layer=layer, activation_dim=train['activation_dim'], dict_size=train['dict_size'],
        expansion_factor=train['dict_size'] / train['activation_dim'], l1_penalty=train['l1_penalty'],
        activation='ReLU', activation_scaling=completion['activation_scaling'],
        loss_normalization=completion['loss_normalization'])


def inspect(cfg):
    errors, warnings, assets, data_info = [], [], {}, {}
    for name in ('MODEL_CHECKPOINT', 'TOKENIZER_PATH', 'FORMAL_PROFILE_PATH', 'ALTI_ROOT'):
        if not cfg.get(name):
            errors.append(name + ' unresolved; provide a verified path/config')
    if not cfg.get('MODEL_SNAPSHOT'):
        errors.append('Classifier checkpoint is not present in the discovered local cache')
    model_config = read_json(Path(cfg['MODEL_SNAPSHOT']) / 'config.json', {}) if cfg.get('MODEL_SNAPSHOT') else {}
    if model_config and (model_config.get('model_type') != 'bert' or model_config.get('architectures') != ['BertForSequenceClassification']):
        errors.append('Unsupported model architecture; the formal reference is a binary BERT classifier')
    if cfg['COMP_SUFF_BUDGETS'] != RATIOS or cfg['PERTURBATION_MODE'] != 'official_delete':
        errors.append('Formal Comp/Suff requires the unchanged SST2 budgets and upstream delete/retain evaluator')
    reference = read_json(cfg.get('FORMAL_PROFILE_PATH'), {})
    formal = reference.get('config', {})
    for key, field in [('baseline', 'IG_BASELINE'), ('seed', 'SEED')]:
        if cfg.get(field) != formal.get(key) or cfg.get(field) is None:
            errors.append(field + ' must preserve the verified SST2 formal definition')
    if cfg.get('CAUSAL_WEIGHTING_MODE') != reference.get('weights', {}).get('estimator') or not cfg.get('CAUSAL_WEIGHTING_MODE'):
        errors.append('Causal weighting must preserve the signed secant fit and per-class L1 normalization')
    if not cfg.get('BOOTSTRAP_SAMPLES') or cfg['BOOTSTRAP_SAMPLES'] < 1:
        errors.append('BOOTSTRAP_SAMPLES must come from the formal profile or an explicit positive value')
    if not cfg['NUMERICS']:
        errors.append('Missing verified Concept IG numerical settings')
    try:
        test, causal = partitions(cfg)
        data_info = dict(test_count=len(test), calibration_count=len(causal),
            test_label_counts={str(label): sum(r['label'] == label for r in test) for label in sorted({r['label'] for r in test})},
            test_ids_sha256=digest([r['sample_id'] for r in test]),
            calibration_ids_sha256=digest([r['sample_id'] for r in causal]), disjoint=True)
        if len(test) != cfg['TEST_SIZE']:
            errors.append(f"Saved test IDs contain {len(test)} rows; requested {cfg['TEST_SIZE']}. No refill/resampling performed")
        if cfg.get('CALIBRATION_SIZE') is not None and len(causal) != cfg['CALIBRATION_SIZE']:
            errors.append(f"Saved calibration contains {len(causal)} rows; requested {cfg['CALIBRATION_SIZE']}. Supply validated records or explicitly use the verified historical count")
        known_labels = {r['label'] for r in test} - {-1, None}
        if not known_labels:
            warnings.append('Official test labels are unavailable; evaluation uses the frozen original prediction class')
        elif len(known_labels) < 2:
            warnings.append('Existing test partition contains only one label; its coverage is restricted to that class')
        if cfg['DATASET'] == 'imdb':
            data_info['requested_candidate_ranges'] = {'calibration': [20000, 25000], 'test': [0, 20000]}
            for role, rows, low, high in [('calibration', causal, 20000, 25000), ('test', test, 0, 20000)]:
                outside = [r['sample_id'] for r in rows if 'original_index' in r and not low <= r['original_index'] < high]
                if outside:
                    warnings.append(f'{role}: {len(outside)} recorded indices differ from the task candidate range; saved records preserved')
    except (InputError, TypeError, KeyError) as error:
        errors.append(str(error))
    for mode, bundle in cfg['BUNDLES'].items():
        assets[mode] = []
        for layer in cfg['SAE_LAYERS']:
            try:
                item = sae_metadata(cfg, bundle['sae_dir'], layer)
                if model_config and item['activation_dim'] != model_config.get('hidden_size'):
                    raise InputError('SAE/BERT hidden width mismatch')
                if model_config and not 0 <= layer < model_config.get('num_hidden_layers', 0):
                    raise InputError('SAE layer outside BERT structure')
                assets[mode].append(item)
            except (InputError, KeyError) as error:
                message = mode + ': ' + str(error)
                if message not in errors:
                    errors.append(message)
        identity = read_json(bundle.get('identity_path'), {})
        if not identity:
            errors.append(mode + ': missing target-classifier/SAE-specific selection identity')
        elif identity.get('model') != cfg['MODEL_FINGERPRINT']:
            errors.append(mode + ': causal features belong to a different target classifier')
        for item in assets[mode]:
            recorded = identity.get('sae_hashes', {}).get(str(item['layer']))
            if recorded != item['completion']['checkpoint_sha256']:
                errors.append(f"{mode}: layer {item['layer']} selection identity/SAE hash mismatch")
        if bundle.get('concept_layer') not in cfg['SAE_LAYERS']:
            errors.append(mode + ': Concept layer is missing or absent from SAE_LAYERS')
        k = bundle.get('concept_topk')
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            errors.append(mode + ': no validated Concept Top-K; failed scan is not an optimal configuration')
        decision = read_json(bundle.get('selection_decision_path'))
        if decision is not None:
            if decision.get('selected_k') is None:
                errors.append(mode + ': saved K search selected_k=null; original scientific gates failed')
            elif k != decision['selected_k']:
                errors.append(mode + ': Concept Top-K differs from the frozen calibration selection')
            if decision.get('formal_test_used_for_selection') is not False:
                errors.append(mode + ': K selection must explicitly exclude final-test outcomes')
        for key in ('candidate_pool_path', 'causal_effect_path'):
            if not bundle.get(key) or not Path(bundle[key]).is_file():
                errors.append(mode + ': missing ' + key)
        gate_paths = bundle.get('gate_paths', [])
        if not gate_paths:
            errors.append(mode + ': missing original validation gates')
        # Stage B / IG preflight may be computed later; the node gate must already pass.
        if gate_paths:
            node_gate = read_json(gate_paths[0])
            if not node_gate or not node_gate.get('passed'):
                errors.append(mode + ': saved node validation gate missing/failed; no automatic relaxation')
            for path in gate_paths[1:]:
                gate = read_json(path)
                if gate is not None and not gate.get('passed'):
                    errors.append(mode + ': existing numerical/architecture gate failed: ' + str(path))
    return dict(ready=not errors, errors=list(dict.fromkeys(errors)), warnings=warnings,
        dataset=cfg['DATASET'], data=data_info, sae_assets=assets,
        methods=cfg['METHODS'], gpu_work_executed=False, configuration=cfg)


def finite(value):
    if isinstance(value, dict):
        return all(finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite(v) for v in value)
    return not isinstance(value, float) or math.isfinite(value)


def cache(path, identity, compute, resume=True):
    saved = read_json(path)
    if saved is not None:
        if not resume:
            raise InputError('RESUME=False requires a fresh RUN_ID/output directory')
        if saved.get('identity') != identity or saved.get('checksum') != digest(saved.get('result')):
            raise InputError('Cache identity/content changed: ' + str(path))
        if not finite(saved['result']):
            raise InputError('Nonfinite saved cache: ' + str(path))
        return saved['result']
    result = compute()
    if not finite(result):
        raise FloatingPointError('NaN/Inf in ' + str(path))
    write_json(path, dict(identity=identity, result=result, checksum=digest(result)))
    return result


def load_source(project):
    sys.path[:0] = [str(project), str(project / 'scripts')]
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.update(HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', HF_HUB_DISABLE_XET='1')
    from sfc_alti.config import setup_environment
    setup_environment()


def prepare_run(cfg, inventory):
    test, causal = partitions(cfg)
    inputs = set()
    for key in ('MODEL_MANIFEST', 'FORMAL_PROFILE_PATH', 'DATA_PATH', 'TEST_IDS_PATH', 'CALIBRATION_IDS_PATH', 'SST2_REFERENCE_PATH'):
        if cfg.get(key) and Path(cfg[key]).is_file():
            inputs.add(cfg[key])
    for bundle in cfg['BUNDLES'].values():
        for key in ('candidate_pool_path', 'causal_effect_path', 'identity_path', 'profile_path',
                    'weights_path', 'selection_decision_path', 'fixed_samples_path'):
            if bundle.get(key) and Path(bundle[key]).is_file():
                inputs.add(bundle[key])
        inputs.update(p for p in bundle.get('gate_paths', []) if Path(p).is_file())
    for assets in inventory['sae_assets'].values():
        for item in assets:
            inputs.add(item['metadata_path'])
            if file_hash(item['checkpoint_path']) != item['completion']['checkpoint_sha256']:
                raise InputError('SAE content hash differs from saved completion')
    project = Path(cfg['PROJECT'])
    code = [Path(__file__), project / 'scripts/official_comp_suff.py', project / 'scripts/sfc_concept_ig_workflow.py']
    code += list((project / 'sfc_alti').glob('*.py'))
    code += [Path(cfg['ALTI_ROOT']) / name for name in
             ('aupc.py', 'attributions.py', 'evaluation.ipynb', 'src/contributions.py', 'src/utils_contributions.py')]
    files = {str(p): file_hash(p) for p in sorted({Path(p) for p in inputs} | set(code))}
    snapshot = Path(cfg['MODEL_SNAPSHOT'])
    files.update({str(p): file_hash(p) for p in sorted(snapshot.iterdir()) if p.is_file() and
        (p.name.endswith(('.json', '.txt', '.bin', '.safetensors')) and p.name != 'training_args.bin')})
    tokenizer_path = Path(cfg['TOKENIZER_PATH'])
    if tokenizer_path.is_dir():
        files.update({str(p): file_hash(p) for p in sorted(tokenizer_path.iterdir()) if p.is_file() and p.suffix in ('.json', '.txt')})
    scientific = {k: v for k, v in cfg.items() if k not in ('RUN_STAGE', 'RESUME', 'RUN_ID', 'OUTPUT_ROOT', 'SMOKE_SAMPLES')}
    identity = dict(schema=1, config=scientific, files=files,
        sample_signature=[(r['sample_id'], r['content_sha256'], r['label']) for r in test],
        calibration_signature=[(r['sample_id'], r['content_sha256'], r['label']) for r in causal])
    key = digest(identity)
    run_id = cfg.get('RUN_ID') or key[:16]
    if Path(run_id).name != run_id or run_id in ('.', '..'):
        raise InputError('RUN_ID must be one simple path component')
    output = Path(cfg['OUTPUT_ROOT']).resolve() / cfg['DATASET'] / cfg['SAE_MODE'] / run_id
    for run in find_catalog(project)['runs']:
        protected = Path(run['path']).resolve()
        if output == protected or output.is_relative_to(protected):
            raise InputError('Output must be separate from every existing upstream experiment')
    prior = read_json(output / 'identity.json')
    if output.exists() and prior is None and any(output.iterdir()):
        raise InputError('Unrecognized nonempty output directory; choose a fresh RUN_ID')
    if prior is not None and prior != identity:
        raise InputError('Run input/code identity changed; use a fresh RUN_ID')
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'identity.json', identity)
    write_json(output / 'resolved_config.json', cfg)
    write_json(output / 'test_sample_ids.json', [r['sample_id'] for r in test])
    write_json(output / 'calibration_sample_ids.json', [r['sample_id'] for r in causal])
    write_json(output / 'fixed_samples.json', dict(test=test, calibration=causal))
    write_json(output / 'input_inventory.json', inventory)
    return output, key, test, causal


def selected_features(cfg, bundle):
    identity = read_json(bundle['identity_path'])
    layer = bundle['concept_layer']
    profile = read_json(bundle.get('profile_path'), {}).get('config', {})
    features = profile.get('selected') or identity.get('config', {}).get('selected')
    selection = read_json(bundle['causal_effect_path'])
    actual = selection['feature_sets']['selected'][str(layer)]
    if features is None:
        features = actual
    if features != actual:
        raise InputError('Frozen Concept IDs/order differ from the saved causal feature selection')
    discovery = read_json(bundle['candidate_pool_path'])
    if any(feature not in discovery['layers'][str(layer)]['universe'] for feature in features):
        raise InputError('Selected Concept IDs are outside this SAE candidate universe')
    if len(features) != bundle['concept_topk'] or len(set(features)) != len(features):
        raise InputError('Concept Top-K differs from the saved feature set; never truncate/reselect on test')
    return features


def causal_stage(cfg, output, run_key, test, calibration):
    load_source(Path(cfg['PROJECT']))
    from sfc_alti.concept_integrated_gradients import fit_frozen_weights
    from sfc_alti.io_utils import bootstrap_ci
    test_ids = {r['sample_id'] for r in test}
    test_hashes = {r['text_hash'] for r in test}
    for mode, bundle in cfg['BUNDLES'].items():
        features = selected_features(cfg, bundle)
        identity = read_json(bundle['identity_path'])
        if file_hash(bundle['causal_effect_path']) != identity.get('selection_sha256'):
            raise InputError(mode + ': causal-effect file differs from the frozen selection identity')
        fixed = read_json(bundle.get('fixed_samples_path'), {})
        if {r['text_hash'] for r in fixed.get('development', [])} & test_hashes:
            raise InputError(mode + ': final test overlaps saved development/selection data')
        def fit():
            saved = read_json(bundle.get('weights_path'))
            if saved is not None:
                weights = saved
            else:
                if bundle['concept_layer'] != 11:
                    raise InputError('The saved fitter is Layer11-specific; supply verified frozen weights for a different Concept layer')
                if file_hash(bundle['causal_effect_path']) != identity.get('selection_sha256'):
                    raise InputError('Causal-effect file does not match the selection identity')
                weights = fit_frozen_weights(Path(bundle['causal_effect_path']), features, calibration,
                    bootstrap_ci, cfg['SEED'], cfg['BOOTSTRAP_SAMPLES'])
                weights['selection_sha256'] = identity['selection_sha256']
            if weights['feature_ids'] != features or weights.get('layer') != bundle['concept_layer'] or weights.get('position') != 0:
                raise InputError('Wrong feature IDs/layer/position in frozen causal weights')
            if set(weights.get('source_samples', [])) != {r['sample_id'] for r in calibration}:
                raise InputError('Frozen weights were not fit on exactly the specified calibration IDs')
            if test_ids & set(weights.get('source_samples', [])) or not weights.get('not_from_final_test'):
                raise InputError('Causal weights overlap final test or lack no-test provenance')
            if weights.get('selection_sha256') != identity.get('selection_sha256'):
                raise InputError('Frozen weights and causal feature selection differ')
            if weights.get('estimator') != cfg['CAUSAL_WEIGHTING_MODE']:
                raise InputError('Signed causal weighting definition differs from SST2')
            for values in weights['coefficients'].values():
                if len(values) != len(features) or abs(sum(abs(v) for v in values) - 1) > 1e-6:
                    raise InputError('Causal coefficients must retain signed per-class L1 normalization')
            return weights
        weights = cache(output / 'causal' / mode / 'weights.json',
            dict(run_key=run_key, mode=mode, features=features), fit, cfg['RESUME'])
        write_csv(output / 'causal' / mode / 'concept_effects_and_weights.csv', [dict(mode=mode,
            layer=bundle['concept_layer'], **row) for row in weights['feature_effects']])
        print('CAUSAL', mode, 'reused/fitted', len(features), 'independent Concepts', flush=True)


class Runtime:
    def __init__(self, cfg, output, inventory):
        load_source(Path(cfg['PROJECT']))
        import torch
        from sfc_alti.model_loader import load_model
        self.torch = torch
        if not cfg['DEVICE'].startswith('cuda') or not torch.cuda.is_available():
            raise InputError('GPU stages require visible CUDA; no background wait or automatic CPU experiment')
        torch.set_num_threads(2)
        manifest = read_json(cfg['MODEL_MANIFEST'])
        model_cfg = copy.deepcopy(manifest['config']) if manifest else {}
        model_cfg.update(checkpoint=cfg['MODEL_CHECKPOINT'], revision=cfg['MODEL_REVISION'], device=cfg['DEVICE'],
            seed=cfg['SEED'], backend='hf', sae_layers=cfg['SAE_LAYERS'], max_length=200, length_policy='skip',
            alti_root=cfg['ALTI_ROOT'], dataset=cfg['DATASET'])
        model_cfg.setdefault('class_to_dataset_label', cfg.get('CLASS_TO_DATASET_LABEL'))
        self.model, self.tokenizer, self.metadata = load_model(model_cfg)
        if cfg['TOKENIZER_PATH'] != cfg['MODEL_CHECKPOINT']:
            from transformers import AutoTokenizer
            other = AutoTokenizer.from_pretrained(cfg['TOKENIZER_PATH'], local_files_only=True)
            if other.get_vocab() != self.tokenizer.get_vocab() or other.special_tokens_map != self.tokenizer.special_tokens_map:
                raise InputError('Tokenizer override differs from the classifier vocabulary/special token definitions')
            fixed = read_json(output / 'fixed_samples.json')
            if any(other.encode(row['text']) != self.tokenizer.encode(row['text'])
                   for rows in fixed.values() for row in rows):
                raise InputError('Tokenizer override changes fixed sample tokenization')
            self.tokenizer = other
        if cfg['MODEL_FINGERPRINT'] and self.metadata['model_fingerprint'] != cfg['MODEL_FINGERPRINT']:
            expected = manifest.get('model', {})
            if any(self.metadata[k] != expected.get(k) for k in
                   ('weights_sha256', 'vocabulary_sha256', 'layers', 'hidden_size', 'num_attention_heads')):
                raise InputError('Runtime model/tokenizer identity differs from saved classifier')
            self.metadata['equivalent_recorded_model_fingerprint'] = cfg['MODEL_FINGERPRINT']
        self.cfg, self.output, self.model_cfg, self.inventory = cfg, output, model_cfg, inventory
        self.engines = {}
        write_json(output / 'runtime_model.json', self.metadata)

    def encode(self, row):
        from sfc_alti.model_loader import encode
        result = encode(self.tokenizer, row['text'], self.model_cfg, self.cfg['DEVICE'])
        ids = result['input_ids'][0].tolist()
        if len(ids) < 3 or len(ids) > 200 or ids[0] != self.tokenizer.cls_token_id or ids[-1] != self.tokenizer.sep_token_id:
            raise InputError('Saved sample violates the unchanged CLS/content/SEP length<=200 protocol')
        return result, ids

    def engine(self, mode):
        if mode in self.engines:
            return self.engines[mode]
        from sfc_alti.train_sae import load_sae
        from sfc_alti.concept_integrated_gradients import ConceptIG
        bundle = self.cfg['BUNDLES'][mode]
        info = next(x for x in self.inventory['sae_assets'][mode] if x['layer'] == bundle['concept_layer'])
        # Preserve the SAE's real training-classifier identity during cross-checkpoint reuse.
        sae = load_sae(info['completion'], {'model_fingerprint': info['completion']['model_fingerprint']}, self.cfg['DEVICE'])
        if sae.activation_dim != self.model.config.hidden_size or sae.dict_size != info['dict_size']:
            raise InputError('Loaded SAE encoder/decoder dimensions differ from BERT/training metadata')
        weights = read_json(self.output / 'causal' / mode / 'weights.json')['result']
        if any(not 0 <= f < sae.dict_size for f in weights['feature_ids']):
            raise InputError('Selected Feature ID exceeds this SAE dictionary')
        engine = ConceptIG(self.model, self.tokenizer, sae, weights['feature_ids'], [], weights, self.cfg['NUMERICS'])
        # The frozen equations/CLS objective are unchanged; only the configured module varies.
        engine.module = self.model.bert.encoder.layer[bundle['concept_layer']].attention.output.LayerNorm
        self.engines[mode] = engine
        return engine

    def attribute(self, method, row, original):
        if method == 'original_alti':
            from official_comp_suff import official_scores
            batch, _ = self.encode(row)
            values, logits = official_scores(self.model, batch, self.cfg['ALTI_ROOT'])
            if int(logits.argmax(-1)) != original['target_class']:
                raise InputError('Original ALTI target prediction differs')
            return dict(scores=values.tolist())
        mode = next(k for k, value in NAMES.items() if value == method)
        engine = self.engine(mode)
        result = engine.attribute(original['input_ids'], original['target_class'], 'sfc_concept_ig')
        result.update(mode=mode, layer=self.cfg['BUNDLES'][mode]['concept_layer'])
        if self.cfg['SAVE_CONCEPT_MATRICES']:
            import numpy as np
            matrix, checks = engine.feature_matrix(original['input_ids'], original['target_class'], self.cfg['NUMERICS']['max_steps'])
            if not np.isfinite(matrix).all():
                raise FloatingPointError('Nonfinite per-Concept IG matrix')
            location = self.output / 'concept_ig' / mode / (digest(row['sample_id'])[:24] + '.npz')
            location.parent.mkdir(parents=True, exist_ok=True)
            temp = location.with_name(location.name + '.tmp')
            with temp.open('wb') as stream:
                np.savez_compressed(stream, token_concept_ig=matrix, feature_ids=result['feature_ids'],
                    input_ids=original['input_ids'], coefficients=result['coefficients'])
            temp.replace(location)
            result.update(concept_matrix_path=str(location), concept_matrix_sha256=file_hash(location), matrix_checks=checks)
        return result

    def evaluate(self, row, values, directory):
        # Reuse the successful SST2 function directly; it invokes actual upstream aupc.py.
        from sfc_concept_ig_workflow import official_evaluate
        ctx = SimpleNamespace(model=self.model, tokenizer=self.tokenizer, cfg=self.model_cfg,
                              evaluation_dataset=self.cfg['DATASET'])
        return official_evaluate(ctx, row, values, directory)


def verify_sae_weights(cfg, inventory):
    """Metadata-only Torch loading on CPU/meta: never allocate CUDA or train."""
    load_source(Path(cfg['PROJECT']))
    import torch
    from dictionary_learning.dictionary import AutoEncoder
    import inspect as python_inspect
    encode_source = python_inspect.getsource(AutoEncoder.encode)
    if 'relu' not in encode_source.lower():
        raise InputError('Installed AutoEncoder.encode is not the verified ReLU implementation')
    checks = []
    for mode, items in inventory['sae_assets'].items():
        for item in items:
            payload = torch.load(item['checkpoint_path'], map_location='meta', weights_only=True)
            state = payload['state_dict']
            dim, width = item['activation_dim'], item['dict_size']
            expected = {'bias': (dim,), 'encoder.weight': (width, dim), 'encoder.bias': (width,), 'decoder.weight': (dim, width)}
            if payload['activation_dim'] != dim or payload['dict_size'] != width or set(state) != set(expected):
                raise InputError('ReLU-L1 checkpoint payload/state keys differ from saved AutoEncoder structure')
            if any(tuple(state[key].shape) != shape for key, shape in expected.items()):
                raise InputError('ReLU-L1 encoder/decoder/input/output shape mismatch')
            checks.append(dict(mode=mode, layer=item['layer'], state_shapes={k: list(v.shape) for k, v in state.items()},
                activation='ReLU', metadata_matches=True, dtype=str(state['encoder.weight'].dtype)))
    return checks


def original_prediction(runtime, row):
    batch, ids = runtime.encode(row)
    with runtime.torch.no_grad():
        logits = runtime.model(**batch).logits
        target = int(logits.argmax(-1))
        probability = float(logits.softmax(-1)[0, target])
    return dict(input_ids=ids, target_class=target, original_probability=probability,
                label=row['label'], sample_id=row['sample_id'])


def case_paths(output, row):
    return output / 'samples' / digest(row['sample_id'])[:24]


def smoke_stage(cfg, output, run_key, runtime, test, calibration):
    path = output / 'smoke' / 'gate.json'
    def compute():
        checks = verify_sae_weights(cfg, runtime.inventory)
        # Calibration probes precede final-test attribution. No K/weight selection here.
        rows = calibration[:cfg['SMOKE_SAMPLES']]
        records = []
        for row in rows:
            original = original_prediction(runtime, row)
            values = {}
            for method in cfg['METHODS']:
                result = runtime.attribute(method, row, original)
                if len(result['scores']) != len(original['input_ids']) or not finite(result):
                    raise InputError('Smoke attribution shape/finite check failed')
                if method != 'original_alti':
                    engine = runtime.engine(next(k for k, v in NAMES.items() if v == method))
                    _, word, _ = engine.inputs(original['input_ids'])
                    embedding = word.detach().requires_grad_(True)
                    with runtime.torch.enable_grad():
                        target = engine.target(embedding, result['feature_ids'], result['coefficients']).sum()
                        gradient = runtime.torch.autograd.grad(target, embedding)[0]
                    if not runtime.torch.isfinite(gradient).all() or gradient.shape != embedding.shape:
                        raise InputError('Smoke Token-to-Concept IG gradient is invalid')
                    if bool((engine.sae.encode(runtime.torch.zeros(1, engine.sae.activation_dim, device=engine.device)) < 0).any()):
                        raise InputError('ReLU SAE produced negative feature activations')
                values[method] = result
            evaluated = runtime.evaluate(row, values, output / 'smoke' / digest(row['sample_id'])[:24])
            validate_evaluation(cfg, evaluated, original)
            records.append(dict(sample_id=row['sample_id'], target_class=original['target_class'],
                input_ids=original['input_ids'], metrics=evaluated['metrics']))
        return dict(passed=True, samples=len(rows), records=records, sae_structure_checks=checks,
                    source='fixed calibration only; no test tuning', methods=cfg['METHODS'])
    return cache(path, dict(run_key=run_key, smoke_samples=cfg['SMOKE_SAMPLES']), compute, cfg['RESUME'])


def validate_evaluation(cfg, result, original):
    if set(result['metrics']) != set(cfg['METHODS']) or set(result['curves']) != set(cfg['METHODS']):
        raise InputError('Missing method or misaligned methods in official evaluation')
    for name in cfg['METHODS']:
        curves = result['curves'][name]
        for metric in ('comp', 'suff'):
            values = curves[metric]
            # The upstream Suff zero-budget point is the empty-content input.
            # Both scores use the ORIGINAL probability from the Comp curve.
            if len(values) != 6 or (metric == 'comp' and abs(values[0] - original['original_probability']) > 1e-5):
                raise InputError('Probability curve length/original predicted class mismatch')
            if not finite(values) or any(v < -1e-7 or v > 1 + 1e-7 for v in values):
                raise InputError('Invalid original-class probability curve')
            expected = sum(curves['comp'][0] - v for v in values[1:]) / 6
            if abs(expected - result['metrics'][name][metric]) > 1e-12:
                raise InputError('Saved Comp/Suff cannot be reconstructed from the official curves')


def attribution_stage(cfg, output, run_key, runtime, rows):
    for i, row in enumerate(rows, 1):
        folder = case_paths(output, row)
        identity = dict(run_key=run_key, sample_id=row['sample_id'], content=row['content_sha256'], label=row['label'])
        original = cache(folder / 'original.json', identity, lambda: original_prediction(runtime, row), cfg['RESUME'])
        for method in cfg['METHODS']:
            result = cache(folder / (method + '.json'), dict(identity, method=method),
                lambda m=method: runtime.attribute(m, row, original), cfg['RESUME'])
            if len(result['scores']) != len(original['input_ids']):
                raise InputError('Token attribution shape differs from the fixed tokenization')
            if result.get('concept_matrix_path') and file_hash(result['concept_matrix_path']) != result['concept_matrix_sha256']:
                raise InputError('Intermediate Concept IG cache changed')
        write_json(output / 'progress.json', dict(stage='attribution', completed=i, expected=len(rows)))
        if i == 1 or i % 10 == 0:
            print('ATTRIBUTION', i, '/', len(rows), flush=True)


def evaluation_stage(cfg, output, run_key, runtime, rows):
    for i, row in enumerate(rows, 1):
        folder = case_paths(output, row)
        identity = dict(run_key=run_key, sample_id=row['sample_id'], content=row['content_sha256'], label=row['label'])
        original = cache(folder / 'original.json', identity,
            lambda: (_ for _ in ()).throw(InputError('Run attribution stage before evaluation')), True)
        values = {}
        hashes = {}
        for method in cfg['METHODS']:
            path = folder / (method + '.json')
            values[method] = cache(path, dict(identity, method=method),
                lambda: (_ for _ in ()).throw(InputError('Missing attribution: run attribution stage')), True)
            hashes[method] = digest(values[method])
        result = cache(folder / 'metrics.json', dict(identity, attribution_hashes=hashes),
            lambda: runtime.evaluate(row, values, folder / 'official'), cfg['RESUME'])
        validate_evaluation(cfg, result, original)
        write_json(output / 'progress.json', dict(stage='evaluation', completed=i, expected=len(rows)))
        if i == 1 or i % 10 == 0:
            print('EVALUATION', i, '/', len(rows), flush=True)


def report_stage(cfg, output, run_key, rows):
    import numpy as np
    per_sample, budgets, curves = [], [], {m: {'comp': [], 'suff': []} for m in cfg['METHODS']}
    for row in rows:
        folder = case_paths(output, row)
        identity = dict(run_key=run_key, sample_id=row['sample_id'], content=row['content_sha256'], label=row['label'])
        def missing():
            raise InputError('Incomplete per-sample results; report will not summarize a subset')
        base = cache(folder / 'original.json', identity, missing)
        hashes = {}
        for method in cfg['METHODS']:
            value = cache(folder / (method + '.json'), dict(identity, method=method), missing)
            hashes[method] = digest(value)
            if value.get('concept_matrix_path') and file_hash(value['concept_matrix_path']) != value['concept_matrix_sha256']:
                raise InputError('Corrupt intermediate Concept IG matrix')
        result = cache(folder / 'metrics.json', dict(identity, attribution_hashes=hashes), missing)
        validate_evaluation(cfg, result, base)
        for method in cfg['METHODS']:
            per_sample.append(dict(sample_id=row['sample_id'], label=row['label'], method=method,
                target_class=base['target_class'], original_probability=base['original_probability'], **result['metrics'][method]))
            for kind in ('comp', 'suff'):
                values = result['curves'][method][kind]
                curves[method][kind].append(values)
                for ratio, probability in zip([0] + cfg['COMP_SUFF_BUDGETS'], values):
                    budgets.append(dict(sample_id=row['sample_id'], method=method, metric=kind,
                        budget=ratio, original_probability=base['original_probability'],
                        content_tokens=len(base['input_ids']) - 2,
                        perturbed_content_tokens=math.ceil((len(base['input_ids']) - 2) * ratio),
                        envelope_probability=probability, probability_drop=base['original_probability'] - probability))
    summary, contrasts = summarize_metrics(cfg, per_sample)
    write_csv(output / 'per_sample_comp_suff.csv', per_sample)
    write_csv(output / 'per_budget_comp_suff.csv', budgets)
    write_csv(output / 'comp_suff_summary.csv', summary)
    write_csv(output / 'paired_differences_95ci.csv', contrasts)
    result = dict(complete=True, dataset=cfg['DATASET'], n=len(rows), methods=summary, paired_differences=contrasts,
        output=str(output),
        definition='actual upstream aupc, stable dense signed ranking, ceil budgets, Comp running min/Suff running max, five drops /6',
        mean_curves={m: {k: np.mean(v, axis=0).tolist() for k, v in metrics.items()} for m, metrics in curves.items()},
        bootstrap=dict(paired=True, seed=cfg['SEED'], repetitions=cfg['BOOTSTRAP_SAMPLES'], confidence=.95))
    write_json(output / 'summary.json', result)
    make_figures(cfg, output, result)
    lines = ['# ' + cfg['MODEL_NAME'] + ' Comp/Suff', '',
        f"Completed {len(rows)} fixed samples; model `{cfg['MODEL_CHECKPOINT']}`.", '',
        result['definition'], '', '| Method | Comp higher | Suff lower |', '|---|---:|---:|']
    lines += [f"| {r['method']} | {r['comp']:.9f} | {r['suff']:.9f} |" for r in summary]
    lines += ['', 'Paired differences are left minus right. Positive Comp / negative Suff favors left.',
        'A 95% CI containing zero does not establish a significant difference.',
        'Across datasets compare improvement relative to each dataset\'s own ALTI baseline; absolute scores alone do not rank datasets.',
        '', 'Full inputs, code/checkpoint hashes, ordered sample IDs, per-Concept IG and individual curves accompany this report.']
    (output / 'experiment_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(result['methods'], ensure_ascii=False, indent=2), flush=True)
    return result


def source_bootstrap(project):
    """Load the authoritative function without importing Torch in CPU reports."""
    import numpy as np
    path = Path(project) / 'sfc_alti/io_utils.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'bootstrap_ci')
    scope = {'np': np}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), scope)
    return scope['bootstrap_ci']


def summarize_metrics(cfg, per_sample):
    """Strictly align sample IDs, then use the existing SST2 bootstrap function."""
    import numpy as np
    bootstrap_ci = source_bootstrap(cfg['PROJECT'])
    sequences = {m: [r for r in per_sample if r['method'] == m] for m in cfg['METHODS']}
    baseline = sequences['original_alti']
    if not baseline or len(baseline) != len({r['sample_id'] for r in baseline}):
        raise InputError('Empty/duplicate Original ALTI sample IDs')
    order = [r['sample_id'] for r in baseline]
    for method, values in sequences.items():
        if [r['sample_id'] for r in values] != order:
            raise InputError('Methods do not use exactly the same ordered sample IDs: ' + method)
        if not finite(values):
            raise InputError('Nonfinite per-sample Comp/Suff')
        for left, right in zip(values, baseline):
            for field in ('label', 'target_class'):
                if field in left and field in right and left[field] != right[field]:
                    raise InputError('Methods use different labels/target classes')
    arrays = {m: {k: np.asarray([float(r[k]) for r in values]) for k in ('comp', 'suff')} for m, values in sequences.items()}
    if any(not np.isfinite(values).all() for metrics in arrays.values() for values in metrics.values()):
        raise InputError('NaN/Inf in numeric per-sample metrics')
    summary, contrasts = [], []
    for method in cfg['METHODS']:
        item = dict(dataset=cfg['DATASET'], method=method, n=len(order))
        for metric in ('comp', 'suff'):
            ci = bootstrap_ci(arrays[method][metric], cfg['SEED'], cfg['BOOTSTRAP_SAMPLES'])
            item.update({metric: ci['mean'], metric + '_ci_low': ci['ci_low'], metric + '_ci_high': ci['ci_high']})
            item['delta_' + metric + '_vs_alti'] = float((arrays[method][metric] - arrays['original_alti'][metric]).mean())
        summary.append(item)
    pairs = [(NAMES['mixed'], NAMES['original']), (NAMES['mixed'], 'original_alti'), (NAMES['original'], 'original_alti')]
    for left, right in pairs:
        if left not in arrays or right not in arrays:
            continue
        for metric in ('comp', 'suff'):
            ci = bootstrap_ci(arrays[left][metric] - arrays[right][metric], cfg['SEED'], cfg['BOOTSTRAP_SAMPLES'])
            contrasts.append(dict(dataset=cfg['DATASET'], comparison=left + ' minus ' + right, metric=metric,
                **ci, ci_contains_zero=bool(ci['ci_low'] <= 0 <= ci['ci_high']),
                better_direction='positive' if metric == 'comp' else 'negative',
                significant_improvement=bool(ci['ci_low'] > 0 if metric == 'comp' else ci['ci_high'] < 0)))
    return summary, contrasts


def make_figures(cfg, output, result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    colors = ['#536b7a', '#d28038', '#317d68']
    labels = ['ALTI' if m == 'original_alti' else ('Original SAE + Concept IG' if m.startswith('original_') else 'Mixed SAE + Concept IG') for m in cfg['METHODS']]
    folder = output / 'figures'
    folder.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    for ax, metric in zip(axes, ('comp', 'suff')):
        for i, method in enumerate(cfg['METHODS']):
            curve = result['mean_curves'][method][metric]
            original_probability = result['mean_curves'][method]['comp'][0]
            drop = [original_probability - p for p in curve]
            ax.plot([0] + cfg['COMP_SUFF_BUDGETS'], drop, marker='os^'[i], label=labels[i], color=colors[i])
        ax.set(xlabel='Fraction of content WordPieces', ylabel='Original-class probability drop',
               title=metric.upper() + (' (higher better)' if metric == 'comp' else ' (lower better)'))
        ax.grid(alpha=.2)
        ax.legend(fontsize=9)
    fig.suptitle(f"{cfg['DATASET'].upper()} | fixed n={result['n']}")
    fig.savefig(folder / 'comp_suff_curves.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    labels = ['ALTI' if m == 'original_alti' else ('Original SAE' if m.startswith('original_') else 'Mixed SAE') for m in cfg['METHODS']]
    for ax, metric in zip(axes, ('comp', 'suff')):
        values = [r[metric] for r in result['methods']]
        errors = [[v - r[metric + '_ci_low'] for r, v in zip(result['methods'], values)],
                  [r[metric + '_ci_high'] - v for r, v in zip(result['methods'], values)]]
        ax.bar(labels, values, yerr=errors, capsize=4, color=colors[:len(labels)])
        ax.set(ylabel=metric.upper(), title=metric.upper() + (' higher better' if metric == 'comp' else ' lower better'))
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Sample bootstrap 95% CI | ' + cfg['DATASET'].upper())
    fig.savefig(folder / 'three_method_comparison.png', dpi=180)
    plt.close(fig)
    reference = read_json(cfg.get('SST2_REFERENCE_PATH'))
    if reference and cfg['DATASET'] != 'sst2':
        cross = [dict(row, dataset='sst2') for row in reference['methods']] + result['methods']
        write_csv(output / 'cross_dataset_comparison.csv', cross)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
        for ax, metric in zip(axes, ('comp', 'suff')):
            for j, dataset in enumerate(('sst2', cfg['DATASET'])):
                records = [r for r in cross if r['dataset'] == dataset]
                baseline = next(r[metric] for r in records if r['method'] == 'original_alti')
                vals = [next(r[metric] for r in records if r['method'] == m) - baseline for m in cfg['METHODS'][1:]]
                ax.bar(np.arange(len(vals)) + (j - .5) * .35, vals, width=.35, label=dataset.upper(),
                       color=['#536b7a', '#bf7332'][j], hatch='' if j == 0 else '//')
            ax.axhline(0, color='#444444', lw=1)
            ax.set(xticks=np.arange(len(labels) - 1), xticklabels=labels[1:], ylabel='Delta ' + metric + ' vs own ALTI')
            ax.legend()
        fig.suptitle('Within-dataset changes relative to each dataset\'s ALTI')
        fig.savefig(folder / 'cross_dataset_relative_to_alti.png', dpi=180)
        plt.close(fig)


@contextmanager
def run_lock(output):
    import fcntl
    with (output / 'run.lock').open('a+') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise InputError('This run already has an active worker') from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


class Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, value):
        for stream in self.streams:
            stream.write(value)
            stream.flush()
        return len(value)
    def flush(self):
        for stream in self.streams:
            stream.flush()


def execute(raw, inspection_output=None, verify_weights=False):
    cfg = resolve_config(raw)
    inventory = inspect(cfg)
    if verify_weights:
        inventory['sae_weight_structure_checks'] = verify_sae_weights(cfg, inventory)
    if inspection_output:
        write_json(inspection_output, inventory)
    if cfg['RUN_STAGE'] == 'inspect':
        print(json.dumps({k: v for k, v in inventory.items() if k not in ('configuration', 'sae_assets')}, ensure_ascii=False, indent=2))
        return inventory
    if not inventory['ready']:
        raise InputError('Required inputs are unresolved:\n- ' + '\n- '.join(inventory['errors']))
    output, key, test, calibration = prepare_run(cfg, inventory)
    with run_lock(output), (output / 'run.log').open('a', encoding='utf-8') as logfile, redirect_stdout(Tee(sys.stdout, logfile)):
        print('RUN', output, 'STAGE', cfg['RUN_STAGE'], time.strftime('%Y-%m-%d %H:%M:%S'), flush=True)
        try:
            if cfg['RUN_STAGE'] == 'report':
                return report_stage(cfg, output, key, test)
            if cfg['RUN_STAGE'] == 'all' and (output / 'summary.json').is_file():
                return report_stage(cfg, output, key, test)
            causal_stage(cfg, output, key, test, calibration)
            if cfg['RUN_STAGE'] == 'causal':
                return dict(output=str(output), stage='causal', complete=True)
            runtime = Runtime(cfg, output, inventory)
            smoke_stage(cfg, output, key, runtime, test, calibration)
            if cfg['RUN_STAGE'] == 'smoke':
                return dict(output=str(output), stage='smoke', complete=True)
            if cfg['RUN_STAGE'] in ('attribution', 'all'):
                attribution_stage(cfg, output, key, runtime, test)
            if cfg['RUN_STAGE'] in ('evaluation', 'all'):
                evaluation_stage(cfg, output, key, runtime, test)
            if cfg['RUN_STAGE'] == 'all':
                return report_stage(cfg, output, key, test)
            return dict(output=str(output), stage=cfg['RUN_STAGE'], complete=True)
        except Exception as error:
            write_json(output / 'failure.json', dict(type=type(error).__name__, error=str(error), traceback=traceback.format_exc()))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--stage', choices=STAGES)
    parser.add_argument('--inspection-output', type=Path)
    parser.add_argument('--receipt-output', type=Path)
    parser.add_argument('--verify-sae-weights', action='store_true', help='CPU/meta-only state-structure check; no model loading')
    args = parser.parse_args()
    raw = read_json(args.config)
    if raw is None:
        parser.error('Missing config file')
    if args.stage:
        raw['RUN_STAGE'] = args.stage
    try:
        result = execute(raw, args.inspection_output, args.verify_sae_weights)
        if args.receipt_output:
            write_json(args.receipt_output, dict(config_sha256=digest(raw), result=result))
    except (InputError, FileNotFoundError) as error:
        print('INPUTS NOT READY: ' + str(error), file=sys.stderr)
        raise SystemExit(2)


if __name__ == '__main__':
    main()
