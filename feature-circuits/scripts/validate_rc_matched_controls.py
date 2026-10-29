"""Activation-matched controls only; reuse historical candidate interventions.

Controls are drawn uniformly without replacement from a calibration-only
caliper pool. No test effect or SFC score is used to rank/select controls.
All intervals condition on this fixed control draw and resample paired examples.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Reuse the exact model, SAE, calibration and example-loading implementation.
from validate_rc_features import (
    PROJECT, LanguageModel, calibration_stats, load_examples,
    load_saes_and_submodules, sha256,
)

TARGETS = [('resid_4', 1, 8913), ('attn_5', 5, 25516), ('attn_4', 5, 3982)]
IDENTITY = ['clean_prefix', 'patch_prefix', 'clean_answer', 'patch_answer']
EPS = 1e-6


def select_matches(stats, norms, fid, excluded, rng, maximum=5):
    """Fixed calipers; never fill shortages with out-of-caliper features."""
    delta, frequency = stats[1], stats[2]
    if delta[fid] <= EPS or frequency[fid] <= 0 or norms[fid] <= EPS:
        return np.array([], dtype=int), np.array([], dtype=int)
    ratio = delta / delta[fid]
    norm_ratio = norms / norms[fid]
    eligible = ((delta > EPS) & (frequency > 0)
                & (abs(frequency - frequency[fid]) <= 0.2)
                & (ratio >= 0.5) & (ratio <= 2.0)
                & (norm_ratio >= 0.8) & (norm_ratio <= 1.25))
    eligible[list(excluded)] = False
    pool = np.flatnonzero(eligible)
    selected = rng.choice(pool, size=min(maximum, len(pool)), replace=False)
    return np.sort(selected), pool


def interval(values, draws):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite bootstrap input')
    lo, hi = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
    return dict(mean_effect=float(values.mean()), ci95_low=float(lo), ci95_high=float(hi))


def identity(examples):
    return [tuple(e[k] for k in IDENTITY) for e in examples]


def pair_keys(examples):
    # Treat reversed clean/corrupted pairs as the same input pair.
    return {tuple(sorted((e['clean_prefix'], e['patch_prefix']))) for e in examples}


def matching_diagnostics(arrays, excluded, prefix):
    """Describe shortages from cached calibration; never select new controls."""
    near, counts = [], []
    for name, pos, fid in TARGETS:
        s = arrays[f'{name}_p{pos}_stats']
        norm = arrays[f'{name}_decoder_norms']
        banned = set(excluded.loc[excluded.module == name, 'feature_id'].astype(int))
        active = (s[1] > EPS) & (s[2] > 0) & (norm > EPS)
        noncandidate = np.ones(len(norm), dtype=bool)
        noncandidate[list(banned)] = False
        delta_ratio = s[1] / s[1, fid]
        norm_ratio = norm / norm[fid]
        gap = s[2] - s[2, fid]
        freq_ok = abs(gap) <= .2
        delta_ok = (delta_ratio >= .5) & (delta_ratio <= 2)
        norm_ok = (norm_ratio >= .8) & (norm_ratio <= 1.25)
        pool = active & noncandidate
        counts.append(dict(module=name, position=pos, candidate_feature_id=fid,
            active_noncandidates=int(pool.sum()), frequency_pass=int((pool & freq_ok).sum()),
            magnitude_pass=int((pool & delta_ok).sum()), norm_pass=int((pool & norm_ok).sum()),
            joint_pass=int((pool & freq_ok & delta_ok & norm_ok).sum()),
            candidate_ids_excluded=len(banned)))
        ids = np.flatnonzero(pool)
        # Diagnostic nearest neighbors only; never tested or substituted.
        distance = ((gap[ids] / .2)**2 + (np.log(delta_ratio[ids])/np.log(2))**2
                    + (np.log(norm_ratio[ids])/np.log(1.25))**2)
        for ix in np.argsort(distance, kind='stable')[:5]:
            control = int(ids[ix])
            failed = [key for key, ok in [('frequency', freq_ok), ('magnitude', delta_ok), ('norm', norm_ok)] if not ok[control]]
            near.append(dict(module=name, position=pos, candidate_feature_id=fid,
                diagnostic_feature_id=control, candidate_changed_fraction=s[2, fid],
                control_changed_fraction=s[2, control], changed_fraction_gap=gap[control],
                candidate_mean_abs_delta=s[1, fid], control_mean_abs_delta=s[1, control],
                delta_ratio=delta_ratio[control], candidate_decoder_norm=float(norm[fid]),
                control_decoder_norm=float(norm[control]), norm_ratio=float(norm_ratio[control]),
                failed_calipers=','.join(failed), diagnostic_only=True))
    for suffix, rows in [('_near_misses.csv', near), ('_pool_diagnostics.csv', counts)]:
        path = Path(prefix+suffix)
        if path.exists():
            raise FileExistsError(f'Refusing to overwrite diagnostics: {path}')
        pd.DataFrame(rows).to_csv(path, index=False)
    print('Calibration pool diagnostics:\n'+pd.DataFrame(counts).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-prefix', type=Path, default=PROJECT / 'circuits/figures/rc_feature_patching_layers2_5')
    parser.add_argument('--excluded-candidates', type=Path, default=PROJECT / 'circuits/figures/rc_sfc_candidates.csv')
    parser.add_argument('--calibration-data', type=Path, default=PROJECT / 'data/rc_train.json')
    parser.add_argument('--calibration-examples', type=int, default=100)
    parser.add_argument('--seed', type=int, default=12)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output-prefix', type=Path, default=PROJECT / 'circuits/figures/rc_activation_matched_top3')
    parser.add_argument('--diagnostics-only', action='store_true', help='Read saved calibration arrays; no model inference or new selection')
    args = parser.parse_args()
    if args.seed != 12 or args.calibration_examples < 1:
        parser.error('This preregistered pilot uses seed=12 and positive calibration size')
    prefix = str(args.output_prefix)
    if args.diagnostics_only:
        meta = json.loads(Path(prefix+'_metadata.json').read_text())
        if sha256(args.excluded_candidates) != meta['candidate_exclusion_sha256']:
            raise ValueError('Candidate exclusion list changed')
        with np.load(prefix+'_calibration.npz') as arrays:
            matching_diagnostics(arrays, pd.read_csv(args.excluded_candidates), prefix)
        Path(prefix+'_diagnostics_metadata.json').write_text(json.dumps(dict(
            script_sha256=sha256(__file__), calibration_sha256=sha256(prefix+'_calibration.npz'),
            parent_metadata_sha256=sha256(prefix+'_metadata.json'),
            note='Post-run calibration-only diagnostics; no control reselection or inference'), indent=2))
        return
    suffixes = ['_matches.csv', '_quality.csv', '_calibration.npz', '_per_example.csv',
                '_summary.csv', '_comparison.csv', '_metadata.json', '_report.md',
                '_near_misses.csv', '_pool_diagnostics.csv']
    for suffix in suffixes:
        if Path(prefix + suffix).exists():
            raise FileExistsError(f'Refusing to overwrite existing output: {prefix + suffix}')
    paths = {k: Path(str(args.source_prefix) + '_' + k + ext)
             for k, ext in [('summary', '.csv'), ('per_example', '.csv'), ('metadata', '.json')]}
    old_hashes = {str(p): sha256(p) for p in paths.values()}
    old = json.loads(paths['metadata'].read_text())
    previous = pd.read_csv(paths['per_example'])
    old_summary = pd.read_csv(paths['summary'])
    versions = {k: importlib.metadata.version(k) for k in old['versions']}
    if versions != old['versions'] or old['seed'] != args.seed or old['n_examples'] != 40:
        raise ValueError('Historical environment/seed/sample size mismatch')
    if old['noop_max_error'] > 1e-4:
        raise ValueError('Historical no-op check failed')
    data = Path(old['dataset'])
    if sha256(data) != old['dataset_sha256']:
        raise ValueError('Evaluation dataset changed since original experiment')
    historical = {}
    for name, pos, fid in TARGETS:
        rows = previous[(previous.kind == 'candidate') & (previous.module == name)
                        & (previous.position == pos) & (previous.feature_id == fid)].sort_values('example_index')
        if not np.array_equal(rows.example_index, np.arange(40)):
            raise ValueError(f'Missing/duplicate candidate rows: {name}/{fid}')
        if not np.allclose(rows.effect, rows.clean_margin - rows.patched_margin, atol=1e-9, rtol=0):
            raise ValueError('Historical effect definition mismatch')
        summary = old_summary[(old_summary.kind == 'candidate') & (old_summary.module == name)
                              & (old_summary.position == pos) & (old_summary.feature_id == fid)]
        if len(summary) != 1 or not np.isclose(summary.iloc[0].mean_effect, rows.effect.mean(), atol=1e-9):
            raise ValueError('Historical summary and details disagree')
        historical[name, pos, fid] = rows
    reference = historical[TARGETS[0]]
    examples_saved = reference[IDENTITY].to_dict('records')
    for rows in historical.values():
        if identity(rows.to_dict('records')) != identity(examples_saved):
            raise ValueError('Historical candidate example identities differ')
        if not np.allclose(rows.clean_margin, reference.clean_margin, atol=1e-9, rtol=0):
            raise ValueError('Historical candidate baselines differ')

    torch.manual_seed(args.seed)
    model = LanguageModel(old['model'], device_map=args.device, dispatch=True,
                          torch_dtype=torch.float32, attn_implementation='eager')
    model.eval()
    submodules, dictionaries = load_saes_and_submodules(
        model, include_embed=True, dtype=torch.float32, device=args.device)
    by_name = {s.name: s for s in submodules}
    examples = load_examples(str(data), 40, model, use_min_length_only=True, seed=old['seed'])
    if not examples or identity(examples) != identity(examples_saved):
        raise ValueError('Reloaded evaluation rows differ from historical rows')
    if len(set(identity(examples))) != 40:
        raise ValueError('Evaluation examples are not unique')
    calibration = load_examples(str(args.calibration_data), args.calibration_examples, model,
                                use_min_length_only=True, seed=args.seed)
    if not calibration or len(calibration) != args.calibration_examples:
        raise ValueError('Insufficient calibration examples')
    if pair_keys(calibration) & pair_keys(examples):
        raise ValueError('Calibration and test pairs overlap (including reversed pairs)')
    if len(set(identity(calibration))) != len(calibration):
        raise ValueError('Duplicate calibration examples')
    for e in examples + calibration:
        if any(len(model.tokenizer(e[k]).input_ids) != old['token_length'] for k in IDENTITY[:2]):
            raise ValueError('Unexpected token length')
    excluded = pd.read_csv(args.excluded_candidates)
    # The fixed, previously discovered candidate list defines membership only.
    # Never consult its SFC scores to select or rank controls.
    known = set(zip(excluded.module, excluded.position, excluded.feature_id))
    old_nodes = previous[previous.kind == 'candidate']
    if not set(zip(old_nodes.module, old_nodes.position, old_nodes.feature_id)).issubset(known):
        raise ValueError('Exclusion list is missing historical candidates')
    groups = sorted({(name, pos) for name, pos, _ in TARGETS})
    batch_size = old['batch_size']
    stats = calibration_stats(model, by_name, dictionaries, groups, calibration, batch_size)
    norms = {name: dictionaries[by_name[name]].decoder.weight.detach().norm(dim=0).cpu().numpy()
             for name, _ in groups}
    rng = np.random.default_rng(args.seed)
    matches, quality = [], []
    arrays = {}
    for name, pos, fid in TARGETS:
        s, norm = stats[name, pos], norms[name]
        if not np.isfinite(s).all() or not np.isfinite(norm).all():
            raise ValueError('Nonfinite calibration statistics')
        # Conservative: exclude known candidate IDs throughout this module.
        banned = set(excluded.loc[excluded.module == name, 'feature_id'].astype(int))
        chosen, pool = select_matches(s, norm, fid, banned, rng)
        arrays[f'{name}_p{pos}_stats'] = s
        arrays[f'{name}_decoder_norms'] = norm
        arrays[f'{name}_p{pos}_eligible_ids'] = pool
        quality.append(dict(module=name, position=pos, candidate_feature_id=fid,
            eligible_pool_size=len(pool), selected_count=len(chosen), requested_count=5,
            shortage=5-len(chosen), candidate_changed_fraction=s[2, fid],
            candidate_mean_abs_delta=s[1, fid], candidate_decoder_norm=float(norm[fid])))
        for control in chosen:
            matches.append(dict(module=name, position=pos, candidate_feature_id=fid, control_feature_id=int(control),
                candidate_changed_fraction=s[2, fid], control_changed_fraction=s[2, control],
                changed_fraction_gap=s[2, control]-s[2, fid],
                candidate_mean_abs_delta=s[1, fid], control_mean_abs_delta=s[1, control],
                delta_ratio=s[1, control]/s[1, fid], candidate_decoder_norm=float(norm[fid]),
                control_decoder_norm=float(norm[control]), norm_ratio=float(norm[control]/norm[fid]),
                candidate_mean_abs_activation=s[0, fid], control_mean_abs_activation=s[0, control],
                eligible_pool_size=len(pool)))
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    match_columns = ['module', 'position', 'candidate_feature_id', 'control_feature_id',
        'candidate_changed_fraction', 'control_changed_fraction', 'changed_fraction_gap',
        'candidate_mean_abs_delta', 'control_mean_abs_delta', 'delta_ratio',
        'candidate_decoder_norm', 'control_decoder_norm', 'norm_ratio',
        'candidate_mean_abs_activation', 'control_mean_abs_activation', 'eligible_pool_size']
    pd.DataFrame(matches, columns=match_columns).to_csv(prefix + '_matches.csv', index=False)
    pd.DataFrame(quality).to_csv(prefix + '_quality.csv', index=False)
    np.savez_compressed(prefix + '_calibration.npz', **arrays)
    matching_diagnostics(arrays, excluded, prefix)
    print('Frozen calibration-only matching:\n' + pd.DataFrame(quality).to_string(index=False), flush=True)

    details = []
    for (name, pos, fid), rows in historical.items():
        for row in rows.to_dict('records'):
            details.append(dict(row, candidate_feature_id=fid, origin='reused_historical_candidate'))
    noop_max = baseline_max = feature_max = 0.0
    noop_checks = []
    for begin in range(0, 40, batch_size):
        batch = examples[begin:begin+batch_size]
        clean_text, patch_text = ([e[k] for e in batch] for k in IDENTITY[:2])
        good = torch.tensor([model.tokenizer(e['clean_answer']).input_ids[-1] for e in batch], device=args.device)
        bad = torch.tensor([model.tokenizer(e['patch_answer']).input_ids[-1] for e in batch], device=args.device)

        def margin():
            logits = model.output.logits[:, -1, :]
            return logits.gather(-1, good[:, None]).squeeze(-1) - logits.gather(-1, bad[:, None]).squeeze(-1)

        captures = []
        for texts in (clean_text, patch_text):
            features = {}
            with torch.no_grad(), model.trace(texts):
                for name, pos in groups:
                    submodule = by_name[name]
                    features[name, pos] = dictionaries[submodule].encode(submodule.get_activation()[:, pos, :]).save()
                metric = margin().save()
            captures.append(({k: v.value.detach() for k, v in features.items()}, metric.value.detach()))
        clean_features, clean_margin = captures[0]
        patch_features, _ = captures[1]
        baseline_error = np.max(abs(clean_margin.cpu().numpy() - reference.clean_margin.iloc[begin:begin+len(batch)].to_numpy()))
        baseline_max = max(baseline_max, float(baseline_error))
        for name, pos, fid in TARGETS:
            rows = historical[name, pos, fid].iloc[begin:begin+len(batch)]
            for actual, column in [(clean_features, 'clean_feature'), (patch_features, 'patch_feature')]:
                error = np.max(abs(actual[name, pos][:, fid].cpu().numpy() - rows[column].to_numpy()))
                feature_max = max(feature_max, float(error))
        if baseline_max > 1e-4 or feature_max > 1e-4:
            raise ValueError(f'Historical baseline/feature mismatch: {baseline_max}, {feature_max}')
        for match in matches:
            name, pos, fid = match['module'], match['position'], match['control_feature_id']
            submodule = by_name[name]
            clean_f, patch_f = clean_features[name, pos][:, fid], patch_features[name, pos][:, fid]
            direction = dictionaries[submodule].decoder.weight[:, fid].detach()
            delta_x = (patch_f - clean_f)[:, None] * direction[None, :]
            # Identical to validate_rc_features.py: add one decoder direction
            # to the original activation, retaining the original SAE residual.
            with torch.no_grad(), model.trace(clean_text):
                activation = submodule.get_activation().clone()
                activation[:, pos, :] = activation[:, pos, :] + delta_x
                submodule.set_activation(activation)
                patched_metric = margin().save()
            patched_margin = patched_metric.value.detach()
            effect = clean_margin - patched_margin
            if not torch.isfinite(effect).all():
                raise ValueError('Nonfinite control effect')
            for j, e in enumerate(batch):
                details.append(dict(module=name, position=pos, feature_id=fid,
                    candidate_feature_id=match['candidate_feature_id'], kind='matched_control',
                    origin='new_control_intervention', example_index=begin+j,
                    **{k: e[k] for k in IDENTITY}, clean_margin=float(clean_margin[j]),
                    patched_margin=float(patched_margin[j]), effect=float(effect[j]),
                    clean_feature=float(clean_f[j]), patch_feature=float(patch_f[j])))
        # Check each target hook on every evaluation batch, without candidate patching.
        for name, pos in groups:
            submodule = by_name[name]
            width = dictionaries[submodule].decoder.weight.shape[0]
            with torch.no_grad(), model.trace(clean_text):
                activation = submodule.get_activation().clone()
                activation[:, pos, :] = activation[:, pos, :] + torch.zeros(len(batch), width, device=args.device)
                submodule.set_activation(activation)
                check = margin().save()
            difference = float((check.value - clean_margin).abs().max())
            noop_checks.append(dict(module=name, position=pos, batch_start=begin, max_error=difference))
            noop_max = max(noop_max, difference)
            if not np.isfinite(difference) or difference > 1e-4:
                raise ValueError('No-op check failed')
        print(f'Controls completed {begin+len(batch)}/40; candidate interventions reused', flush=True)

    detail = pd.DataFrame(details)
    draws = np.random.default_rng(args.seed).integers(0, 40, size=(10000, 40))
    summaries, comparisons, warnings = [], [], []
    for name, pos, fid in TARGETS:
        subset = detail[(detail.module == name) & (detail.position == pos) & (detail.candidate_feature_id == fid)]
        cand = subset[subset.kind == 'candidate'].sort_values('example_index')
        control_values = []
        for (kind, feature_id), rows in subset.groupby(['kind', 'feature_id']):
            rows = rows.sort_values('example_index')
            if not np.array_equal(rows.example_index, np.arange(40)):
                raise ValueError('Bootstrap pairing failed')
            change = abs(rows.patch_feature.to_numpy() - rows.clean_feature.to_numpy())
            summary = dict(module=name, position=pos, candidate_feature_id=fid, kind=kind,
                feature_id=int(feature_id), n=40, **interval(rows.effect.to_numpy(), draws),
                test_changed_fraction=float((change > EPS).mean()), test_mean_abs_delta=float(change.mean()))
            if kind == 'matched_control':
                control_values.append(rows.effect.to_numpy())
                advantage = interval(cand.effect.to_numpy() - rows.effect.to_numpy(), draws)
                summary.update({f'candidate_minus_control_{k}': v for k, v in advantage.items()})
                if summary['test_changed_fraction'] == 0:
                    warnings.append(f'{name} p{pos} control {feature_id}: inactive on test; retained, no reselection')
            summaries.append(summary)
        result = dict(module=name, position=pos, feature_id=fid, n=40, n_controls=len(control_values),
            **{f'candidate_{k}': v for k, v in interval(cand.effect.to_numpy(), draws).items()})
        if control_values:
            # Average controls WITHIN each example, then bootstrap examples.
            # Do not treat 40 x K interventions as independent observations.
            averaged = np.stack(control_values).mean(axis=0)
            result.update({f'control_average_{k}': v for k, v in interval(averaged, draws).items()})
            result.update({f'advantage_{k}': v for k, v in interval(cand.effect.to_numpy()-averaged, draws).items()})
        else:
            warnings.append(f'{name} p{pos} candidate {fid}: no eligible controls; comparison unavailable')
        if len(control_values) < 5:
            warnings.append(f'{name} p{pos} candidate {fid}: matched {len(control_values)}/5; no caliper relaxation')
        comparisons.append(result)
    detail.to_csv(prefix + '_per_example.csv', index=False)
    pd.DataFrame(summaries).to_csv(prefix + '_summary.csv', index=False)
    pd.DataFrame(comparisons).to_csv(prefix + '_comparison.csv', index=False)
    for path, digest in old_hashes.items():
        if sha256(path) != digest:
            raise RuntimeError('An original result file changed during the run')
    metadata = dict(model=old['model'], seed=args.seed, versions=versions,
        source_hashes=old_hashes, original_results_unchanged=True,
        script_sha256=sha256(__file__), reused_script_sha256=sha256(PROJECT/'scripts/validate_rc_features.py'),
        data_loader_sha256=sha256(PROJECT/'data_loading_utils.py'),
        dictionary_loader_sha256=sha256(PROJECT/'dictionary_loading_utils.py'),
        historical_metadata=old, evaluation_dataset=str(data), evaluation_sha256=sha256(data),
        evaluation_examples=[{k: e[k] for k in IDENTITY} for e in examples],
        calibration_dataset=str(args.calibration_data), calibration_sha256=sha256(args.calibration_data),
        calibration_examples=[{k: e[k] for k in IDENTITY} for e in calibration],
        calibration_test_overlap=0, candidate_exclusion_sha256=sha256(args.excluded_candidates),
        candidate_exclusion='All previously discovered candidate feature IDs within the same module, across positions',
        calibration_array_rows=['mean_abs_activation', 'mean_abs_delta', 'changed_fraction'],
        match_rule=dict(changed_fraction_max_gap=0.2, mean_abs_delta_ratio=[0.5, 2.0],
                        decoder_norm_ratio=[0.8, 1.25], nonzero_delta_epsilon=EPS, max_controls=5),
        selection='uniform without replacement within fixed calibration calipers; numpy default_rng(12); target order fixed',
        frozen_matches_sha256=sha256(prefix+'_matches.csv'),
        matching_used_test_effects=False, matching_used_sfc_scores=False,
        candidate_interventions_recomputed=0, candidate_rows_reused=120,
        control_interventions=len(matches)*40, batch_size=batch_size,
        noop_max_error=noop_max, noop_checks=noop_checks,
        historical_baseline_max_error=baseline_max, historical_feature_max_error=feature_max,
        ci='10000 percentile bootstrap draws of the 40 paired examples; same draws for all nodes; controls averaged within example; fixed control draw; unadjusted exploratory CIs',
        warnings=warnings,
        sae_hashes={name: sha256(PROJECT / ('dictionaries/pythia-70m-deduped/' + name.replace('_', '_out_layer') + '/10_32768/ae.pt')) for name, _ in groups})
    Path(prefix+'_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    report = ('# Activation-matched controls: exploratory pilot\n\n'
        'Candidate interventions reused: 120 rows, zero reruns. Original results hash-verified unchanged.\n\n'
        'Matching: same module and token position; changed-fraction gap <= 0.2, absolute delta ratio 0.5-2, '
        'decoder norm ratio 0.8-1.25. Uniform random draw of at most 5 eligible noncandidate features, seed 12. '
        'No fallback to inactive or out-of-caliper features. No test-driven reselection.\n\n'
        'Intervals resample 40 paired examples, conditional on the selected control set; not multiplicity-adjusted. '
        'They do not quantify uncertainty across alternative random control sets.\n\n'
        '## Anomalies\n\n' + ('\n'.join('- '+w for w in warnings) or 'None.') + '\n\n'
        '## Independent confirmation plan\n\n'
        'Freeze candidates, matched control IDs, calipers, effect sign, endpoint and analysis before collecting confirmation data. '
        'Choose an independent RC split excluding all discovery, calibration and exploratory inputs (including reversed pairs). '
        'Prefer disjoint subject/distractor lexicons or templates; group variants of the same base sentence. '
        'Plan sample size from a prespecified minimally relevant candidate-minus-control effect and pilot variance, '
        'with power at least 80% and familywise alpha 0.05 across three candidates. '
        'Use group-level sampling/bootstrap when sentence variants are clustered. '
        'Evaluate fixed controls without replacing inactive ones; report that outcome. '
        'Use simultaneous intervals or Holm-adjusted paired tests for the three primary comparisons. '
        'Features without adequate calibration matches require a new, training-only matching design frozen before confirmation. '
        'CaFE/IG visualization can proceed as exploration; a semantic or final causal explanation additionally needs '
        'independent intervention replication, feature interpretation and token perturbation tests.\n')
    Path(prefix+'_report.md').write_text(report, encoding='utf-8')
    print('\nMATCHES\n' + pd.DataFrame(matches, columns=match_columns).to_string(index=False))
    print('\nEFFECT COMPARISON\n' + pd.DataFrame(comparisons).to_string(index=False))
    print(f'No-op max error: {noop_max}; historical baseline max error: {baseline_max}; feature max error: {feature_max}')
    print('\n'.join(warnings) or 'No anomalies')
    print(f'Saved {prefix}_*.csv, metadata.json, calibration.npz, report.md')


if __name__ == '__main__':
    main()
