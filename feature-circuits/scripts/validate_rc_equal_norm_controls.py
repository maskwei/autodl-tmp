"""Compare historical candidate interventions to equal-L2 random SAE directions.

This is a new, exploratory direction-specificity experiment, not natural
clean/corrupted feature resampling. The primary outcome uses absolute margin
changes; both signs of each random direction are kept together throughout.
Candidate interventions are reused, never recomputed.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from validate_rc_features import PROJECT, LanguageModel, load_examples, load_saes_and_submodules, sha256
from validate_rc_matched_controls import TARGETS, IDENTITY, EPS, identity, pair_keys


def choose_directions(stats, norms, candidate, excluded, count, rng):
    """Calibration-only uniform draw; no score or evaluation-output arguments."""
    eligible = ((stats[1] > EPS) & (stats[2] > 0)
                & (abs(stats[2] - stats[2, candidate]) <= .2)
                & (norms / norms[candidate] >= .8) & (norms / norms[candidate] <= 1.25))
    eligible[list(excluded)] = False
    pool = np.flatnonzero(eligible)
    if len(pool) < count:
        raise ValueError(f'Only {len(pool)} eligible directions; need {count}; no inactive fallback')
    return np.sort(rng.choice(pool, count, replace=False)), pool


def equal_norm_delta(candidate_delta, candidate_direction, control_direction, sign):
    radius = candidate_delta.abs() * candidate_direction.norm()
    return sign * radius[:, None] * (control_direction / control_direction.norm())[None, :]


def bootstrap_comparison(candidate, control, seed=12, draws=10000):
    """control is [example, direction], already averaged over +/- magnitudes.

    Keep paired examples and +/- signs together. Two-way intervals also
    resample direction IDs as clusters, rather than treating 400/1200 patches
    as independent observations. With five directions these remain approximate.
    """
    candidate, control = np.asarray(candidate), np.asarray(control)
    if control.ndim != 2 or len(candidate) != len(control) or control.shape[1] < 1:
        raise ValueError('Invalid paired comparison shape')
    if not np.isfinite(candidate).all() or not np.isfinite(control).all():
        raise ValueError('Nonfinite comparison')
    rng = np.random.default_rng(seed)
    n, k = control.shape
    sample_ids = rng.integers(0, n, (draws, n))
    direction_ids = rng.integers(0, k, (draws, k))
    diff = candidate - control.mean(axis=1)
    conditional = diff[sample_ids].mean(axis=1)
    joint = np.empty(draws)
    for start in range(0, draws, 500):
        ex = sample_ids[start:start+500]
        direction = direction_ids[start:start+500]
        joint[start:start+500] = (candidate[ex].mean(axis=1)
            - control[ex[:, :, None], direction[:, None, :]].mean(axis=(1, 2)))
    result = dict(candidate_mean_abs_effect=float(candidate.mean()),
        control_mean_abs_effect=float(control.mean()), abs_effect_advantage=float(diff.mean()),
        positive_advantage_fraction=float((diff > EPS).mean()))
    for label, values in [('paired', conditional), ('two_way', joint)]:
        lo, hi = np.quantile(values, [.025, .975])
        result.update({f'{label}_ci95_low': float(lo), f'{label}_ci95_high': float(hi)})
    # Bonferroni percentile intervals for the three prespecified targets.
    lo, hi = np.quantile(joint, [.025 / len(TARGETS), 1 - .025 / len(TARGETS)])
    result.update(two_way_bonferroni_low=float(lo), two_way_bonferroni_high=float(hi))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-prefix', type=Path, default=PROJECT/'circuits/figures/rc_feature_patching_layers2_5')
    parser.add_argument('--calibration-prefix', type=Path, default=PROJECT/'circuits/figures/rc_activation_matched_top3')
    parser.add_argument('--excluded-candidates', type=Path, default=PROJECT/'circuits/figures/rc_sfc_candidates.csv')
    parser.add_argument('--controls', type=int, default=5)
    parser.add_argument('--seed', type=int, default=12)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output-prefix', type=Path, default=PROJECT/'circuits/figures/rc_equal_norm_top3')
    args = parser.parse_args()
    if args.seed != 12 or not 1 <= args.controls <= 5:
        parser.error('This pilot uses seed=12 and 1-5 controls per candidate')
    prefix = str(args.output_prefix)
    for suffix in ['_design.json', '_controls.csv', '_per_example.csv', '_summary.csv',
                   '_paired_per_example.csv', '_comparison.csv', '_metadata.json', '_report.md']:
        if Path(prefix+suffix).exists():
            raise FileExistsError(f'Refusing to overwrite {prefix+suffix}')
    source_paths = {label: Path(str(args.source_prefix)+'_'+label+extension)
        for label, extension in [('metadata', '.json'), ('per_example', '.csv'), ('summary', '.csv')]}
    hashes = {str(path): sha256(path) for path in source_paths.values()}
    old = json.loads(source_paths['metadata'].read_text())
    previous = pd.read_csv(source_paths['per_example'])
    old_summary = pd.read_csv(source_paths['summary'])
    calibration_meta_path = Path(str(args.calibration_prefix)+'_metadata.json')
    calibration = json.loads(calibration_meta_path.read_text())
    cache_path = Path(str(args.calibration_prefix)+'_calibration.npz')
    cached = dict(np.load(cache_path))
    excluded = pd.read_csv(args.excluded_candidates)
    versions = {key: importlib.metadata.version(key) for key in old['versions']}
    if versions != old['versions'] or old['seed'] != args.seed or old['n_examples'] != 40:
        raise ValueError('Historical environment, seed or sample count mismatch')
    if old['noop_max_error'] > 1e-4:
        raise ValueError('Historical no-op check failed')
    for path, expected in calibration['source_hashes'].items():
        if sha256(path) != expected:
            raise ValueError('Calibration run refers to different original results')
    if sha256(args.excluded_candidates) != calibration['candidate_exclusion_sha256']:
        raise ValueError('Candidate exclusion list changed')
    if sha256(calibration['calibration_dataset']) != calibration['calibration_sha256']:
        raise ValueError('Calibration source changed')
    data = Path(old['dataset'])
    if sha256(data) != old['dataset_sha256']:
        raise ValueError('Evaluation source changed')
    historical = {}
    for name, pos, fid in TARGETS:
        rows = previous[(previous.kind == 'candidate') & (previous.module == name)
            & (previous.position == pos) & (previous.feature_id == fid)].sort_values('example_index')
        if not np.array_equal(rows.example_index, np.arange(40)):
            raise ValueError('Incomplete historical candidate rows')
        if not np.allclose(rows.clean_margin-rows.patched_margin, rows.effect, atol=1e-9, rtol=0):
            raise ValueError('Historical effect mismatch')
        summary = old_summary[(old_summary.kind == 'candidate') & (old_summary.module == name)
            & (old_summary.position == pos) & (old_summary.feature_id == fid)]
        if len(summary) != 1 or not np.isclose(rows.effect.mean(), summary.iloc[0].mean_effect, atol=1e-9):
            raise ValueError('Historical summary mismatch')
        historical[name, pos, fid] = rows
    reference = historical[TARGETS[0]]
    examples = reference[IDENTITY].to_dict('records')
    for rows in historical.values():
        if identity(rows.to_dict('records')) != identity(examples):
            raise ValueError('Historical example identities differ')
        if not np.allclose(rows.clean_margin, reference.clean_margin, atol=1e-9, rtol=0):
            raise ValueError('Historical baseline disagreement')
    if pair_keys(calibration['calibration_examples']) & pair_keys(examples):
        raise ValueError('Calibration/evaluation overlap, including reversed pairs')
    if len(set(identity(examples))) != 40:
        raise ValueError('Duplicate evaluation examples')
    known = set(zip(excluded.module, excluded.position, excluded.feature_id))
    candidates = previous[previous.kind == 'candidate']
    if not set(zip(candidates.module, candidates.position, candidates.feature_id)).issubset(known):
        raise ValueError('Incomplete candidate exclusion set')

    # Freeze the random control IDs before loading the model or obtaining any
    # control output effects. Cache contains training activation statistics only.
    rng = np.random.default_rng(args.seed)
    controls = []
    for name, pos, fid in TARGETS:
        stats, norms = cached[f'{name}_p{pos}_stats'], cached[f'{name}_decoder_norms']
        if not np.isfinite(stats).all() or not np.isfinite(norms).all():
            raise ValueError('Nonfinite calibration cache')
        banned = set(excluded.loc[excluded.module == name, 'feature_id'].astype(int))
        chosen, pool = choose_directions(stats, norms, fid, banned, args.controls, rng)
        for control in chosen:
            controls.append(dict(module=name, position=pos, candidate_feature_id=fid,
                control_feature_id=int(control), eligible_pool_size=len(pool),
                candidate_changed_fraction=float(stats[2, fid]), control_changed_fraction=float(stats[2, control]),
                candidate_mean_abs_delta=float(stats[1, fid]), control_mean_abs_delta=float(stats[1, control]),
                candidate_decoder_norm=float(norms[fid]), control_decoder_norm=float(norms[control])))
    design = dict(experiment='equal-L2 random SAE direction controls', exploratory=True,
        seed=args.seed, targets=TARGETS, directions_per_candidate=args.controls,
        signs=[-1, 1], evaluation_examples=examples,
        control_selection='Uniform from active noncandidate directions at same module/position with calibration change-frequency gap <=0.2 and decoder norm ratio 0.8-1.25; no SFC-score or test-output ranking',
        intervention='delta_h_control = +/- abs(z_patch_candidate-z_clean_candidate) * norm(d_candidate) * d_control/norm(d_control)',
        primary='mean_example(abs(candidate_effect) - mean_direction((abs(control_plus_effect)+abs(control_minus_effect))/2))',
        secondary='signed clean-minus-intervened margin; descriptive only',
        bootstrap='10000 paired-example draws; separate two-way bootstrap also resamples the five direction IDs while preserving sign pairs; Bonferroni intervals across three targets',
        source_hashes=hashes, calibration_cache_sha256=sha256(cache_path),
        calibration_metadata_sha256=sha256(calibration_meta_path), excluded_candidates_sha256=sha256(args.excluded_candidates),
        script_sha256=sha256(__file__))
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(controls).to_csv(prefix+'_controls.csv', index=False)
    Path(prefix+'_design.json').write_text(json.dumps(design, indent=2), encoding='utf-8')
    print('Frozen controls:\n'+pd.DataFrame(controls).to_string(index=False), flush=True)

    torch.manual_seed(args.seed)
    model = LanguageModel(old['model'], device_map=args.device, dispatch=True,
        torch_dtype=torch.float32, attn_implementation='eager')
    model.eval()
    submodules, dictionaries = load_saes_and_submodules(model, include_embed=True,
        dtype=torch.float32, device=args.device)
    by_name = {module.name: module for module in submodules}
    reloaded = load_examples(str(data), 40, model, use_min_length_only=True, seed=args.seed)
    if not reloaded or identity(reloaded) != identity(examples):
        raise ValueError('Reloaded examples differ from historical rows')
    for e in examples:
        if any(len(model.tokenizer(e[key]).input_ids) != old['token_length'] for key in IDENTITY[:2]):
            raise ValueError('Token length mismatch')
    for name, pos, fid in TARGETS:
        dictionary = dictionaries[by_name[name]]
        current_norms = dictionary.decoder.weight.detach().norm(dim=0).cpu().numpy()
        if not np.allclose(current_norms, cached[f'{name}_decoder_norms'], atol=1e-6):
            raise ValueError('Decoder norms differ from calibration cache')
        checkpoint = PROJECT/('dictionaries/pythia-70m-deduped/'+name.replace('_', '_out_layer')+'/10_32768/ae.pt')
        if sha256(checkpoint) != calibration['sae_hashes'][name]:
            raise ValueError('SAE changed since calibration')
    directions = {(row['module'], row['control_feature_id']):
        dictionaries[by_name[row['module']]].decoder.weight[:, row['control_feature_id']].detach()
        for row in controls}
    groups = sorted({(name, pos) for name, pos, _ in TARGETS})
    details, noop_checks = [], []
    errors = dict(noop_max_error=0.0, historical_baseline_max_error=0.0,
        historical_feature_max_error=0.0, perturbation_norm_max_abs_error=0.0,
        perturbation_norm_max_relative_error=0.0)
    batch_size = old['batch_size']
    for begin in range(0, 40, batch_size):
        batch = examples[begin:begin+batch_size]
        clean_text = [e['clean_prefix'] for e in batch]
        good = torch.tensor([model.tokenizer(e['clean_answer']).input_ids[-1] for e in batch], device=args.device)
        bad = torch.tensor([model.tokenizer(e['patch_answer']).input_ids[-1] for e in batch], device=args.device)

        def margin():
            logits = model.output.logits[:, -1, :]
            return logits.gather(-1, good[:, None]).squeeze(-1)-logits.gather(-1, bad[:, None]).squeeze(-1)

        captures = []
        for key in IDENTITY[:2]:
            features, hidden_norms = {}, {}
            with torch.no_grad(), model.trace([e[key] for e in batch]):
                for name, pos in groups:
                    submodule = by_name[name]
                    activation = submodule.get_activation()[:, pos, :]
                    features[name, pos] = dictionaries[submodule].encode(activation).save()
                    hidden_norms[name, pos] = activation.norm(dim=-1).save()
                metric = margin().save()
            captures.append(({k: v.value.detach() for k, v in features.items()}, metric.value.detach(),
                             {k: v.value.detach() for k, v in hidden_norms.items()}))
        clean_features, clean_margin, clean_norms = captures[0]
        patch_features, _, _ = captures[1]
        error = np.max(abs(clean_margin.cpu().numpy()-reference.clean_margin.iloc[begin:begin+len(batch)].to_numpy()))
        errors['historical_baseline_max_error'] = max(errors['historical_baseline_max_error'], float(error))
        for name, pos, fid in TARGETS:
            old_rows = historical[name, pos, fid].iloc[begin:begin+len(batch)]
            for actual, key in [(clean_features, 'clean_feature'), (patch_features, 'patch_feature')]:
                error = np.max(abs(actual[name, pos][:, fid].cpu().numpy()-old_rows[key].to_numpy()))
                errors['historical_feature_max_error'] = max(errors['historical_feature_max_error'], float(error))
        if max(errors['historical_baseline_max_error'], errors['historical_feature_max_error']) > 1e-4:
            raise ValueError('Historical baseline or candidate feature mismatch')

        for name, pos, fid in TARGETS:
            old_rows = historical[name, pos, fid].iloc[begin:begin+len(batch)]
            candidate_direction = dictionaries[by_name[name]].decoder.weight[:, fid].detach()
            # Use fresh feature deltas after checking them against historical values.
            candidate_delta = patch_features[name, pos][:, fid]-clean_features[name, pos][:, fid]
            radius = candidate_delta.abs()*candidate_direction.norm()
            for j, row in enumerate(old_rows.to_dict('records')):
                details.append(dict(row, candidate_feature_id=fid, sign=0,
                    origin='reused_historical_candidate', perturbation_norm=float(radius[j]),
                    budget_norm=float(radius[j]), relative_perturbation_norm=float(radius[j]/clean_norms[name,pos][j])))
        for row in controls:
            name, pos, fid = row['module'], row['position'], row['candidate_feature_id']
            control_id = row['control_feature_id']
            submodule, dictionary = by_name[name], dictionaries[by_name[name]]
            candidate_direction = dictionary.decoder.weight[:, fid].detach()
            candidate_delta = patch_features[name,pos][:,fid]-clean_features[name,pos][:,fid]
            radius = candidate_delta.abs()*candidate_direction.norm()
            control_direction = directions[name,control_id]
            for sign in (-1, 1):
                delta_x = equal_norm_delta(candidate_delta, candidate_direction, control_direction, sign)
                measured = delta_x.norm(dim=-1)
                error = (measured-radius).abs()
                rel_error = error/radius.clamp_min(EPS)
                errors['perturbation_norm_max_abs_error'] = max(errors['perturbation_norm_max_abs_error'], float(error.max()))
                errors['perturbation_norm_max_relative_error'] = max(errors['perturbation_norm_max_relative_error'], float(rel_error.max()))
                if not torch.isfinite(delta_x).all() or float(rel_error.max()) > 1e-5:
                    raise ValueError('Equal-norm perturbation check failed')
                with torch.no_grad(), model.trace(clean_text):
                    activation = submodule.get_activation().clone()
                    activation[:,pos,:] = activation[:,pos,:]+delta_x
                    submodule.set_activation(activation)
                    patched_metric = margin().save()
                patched_margin = patched_metric.value.detach()
                effect = clean_margin-patched_margin
                if not torch.isfinite(effect).all():
                    raise ValueError('Nonfinite effect')
                for j,e in enumerate(batch):
                    details.append(dict(module=name, position=pos, candidate_feature_id=fid,
                        feature_id=control_id, kind='equal_norm_control', sign=sign,
                        origin='new_equal_norm_direction_intervention', example_index=begin+j,
                        **{key:e[key] for key in IDENTITY}, clean_margin=float(clean_margin[j]),
                        patched_margin=float(patched_margin[j]), effect=float(effect[j]),
                        clean_feature=float(clean_features[name,pos][j,control_id]),
                        patch_feature=float(patch_features[name,pos][j,control_id]),
                        applied_feature_delta=float(sign*radius[j]/control_direction.norm()),
                        perturbation_norm=float(measured[j]), budget_norm=float(radius[j]),
                        relative_perturbation_norm=float(measured[j]/clean_norms[name,pos][j])))
        for name,pos in groups:
            submodule = by_name[name]
            width = dictionaries[submodule].decoder.weight.shape[0]
            with torch.no_grad(), model.trace(clean_text):
                activation = submodule.get_activation().clone()
                activation[:,pos,:] = activation[:,pos,:]+torch.zeros(len(batch),width,device=args.device)
                submodule.set_activation(activation)
                check = margin().save()
            error = float((check.value-clean_margin).abs().max())
            noop_checks.append(dict(module=name,position=pos,batch_start=begin,max_error=error))
            errors['noop_max_error'] = max(errors['noop_max_error'],error)
            if not np.isfinite(error) or error > 1e-4:
                raise ValueError('No-op failed')
        print(f'Completed {begin+len(batch)}/40; no candidate interventions rerun',flush=True)

    detail = pd.DataFrame(details)
    summaries = []
    for (name,pos,candidate,kind,fid,sign), rows in detail.groupby(
            ['module','position','candidate_feature_id','kind','feature_id','sign'],sort=False):
        if not np.array_equal(rows.sort_values('example_index').example_index,np.arange(40)):
            raise ValueError('Missing/duplicate effect rows')
        summaries.append(dict(module=name,position=pos,candidate_feature_id=candidate,kind=kind,
            feature_id=fid,sign=sign,n=40,mean_effect=float(rows.effect.mean()),
            mean_abs_effect=float(rows.effect.abs().mean()), positive_fraction=float((rows.effect>EPS).mean()),
            nonzero_perturbation_fraction=float((rows.perturbation_norm>EPS).mean()),
            natural_feature_changed_fraction=float((abs(rows.patch_feature-rows.clean_feature)>EPS).mean()),
            mean_perturbation_norm=float(rows.perturbation_norm.mean())))
    comparisons, paired_details = [], []
    for name,pos,fid in TARGETS:
        subset = detail[(detail.module==name)&(detail.position==pos)&(detail.candidate_feature_id==fid)]
        cand = subset[subset.kind=='candidate'].sort_values('example_index')
        control = subset[subset.kind=='equal_norm_control']
        per_direction = control.assign(abs_effect=control.effect.abs()).groupby(
            ['example_index','feature_id']).agg(abs_effect=('abs_effect','mean'),signed_effect=('effect','mean'),n=('sign','size'))
        if not (per_direction.n==2).all():
            raise ValueError('Missing +/- sign pair')
        matrix = per_direction.abs_effect.unstack('feature_id').sort_index().to_numpy()
        signed_control = per_direction.signed_effect.unstack('feature_id').sort_index().mean(axis=1).to_numpy()
        if matrix.shape!=(40,args.controls) or not np.isfinite(matrix).all():
            raise ValueError('Control matrix not aligned')
        stats = bootstrap_comparison(cand.effect.abs().to_numpy(),matrix,args.seed)
        comparisons.append(dict(module=name,position=pos,feature_id=fid,n_examples=40,
            n_directions=args.controls,signs_per_direction=2,**stats,
            candidate_mean_signed_effect=float(cand.effect.mean()),
            control_mean_signed_effect=float(signed_control.mean())))
        for j in range(40):
            paired_details.append(dict(module=name,position=pos,feature_id=fid,example_index=j,
                candidate_abs_effect=float(abs(cand.iloc[j].effect)),control_average_abs_effect=float(matrix[j].mean()),
                abs_effect_advantage=float(abs(cand.iloc[j].effect)-matrix[j].mean()),
                candidate_signed_effect=float(cand.iloc[j].effect),control_average_signed_effect=float(signed_control[j])))
    detail.to_csv(prefix+'_per_example.csv',index=False)
    pd.DataFrame(summaries).to_csv(prefix+'_summary.csv',index=False)
    pd.DataFrame(paired_details).to_csv(prefix+'_paired_per_example.csv',index=False)
    pd.DataFrame(comparisons).to_csv(prefix+'_comparison.csv',index=False)
    for path,digest in hashes.items():
        if sha256(path)!=digest:
            raise ValueError('Historical source changed during run')
    metadata = dict(design=design,**errors,noop_checks=noop_checks,versions=versions,
        candidate_interventions_recomputed=0,candidate_rows_reused=120,
        control_interventions=len(controls)*2*40,original_results_unchanged=True,
        calibration_examples=calibration['calibration_examples'],
        calibration_source_sha256=calibration['calibration_sha256'],evaluation_source_sha256=old['dataset_sha256'],
        historical_sfc_spearman=old['sfc_vs_patch_spearman'],
        reused_script_sha256=sha256(PROJECT/'scripts/validate_rc_features.py'),
        imported_helper_script_sha256=sha256(PROJECT/'scripts/validate_rc_matched_controls.py'),
        sae_hashes=calibration['sae_hashes'],
        caveats=['Equal hidden-state L2 norm controls direction and radius, not activation-manifold distance or semantic plausibility.',
            'Controls use forced signed coefficients; they are not natural corrupted-feature replacements and may move SAE coefficients outside their natural range.',
            'The same 40 evaluation examples have already been examined; all inference remains exploratory.',
            'Two-way bootstrap over five sampled directions is approximate; sign pairs are never resampled as independent directions.',
            'Decoder-direction edits need not change only one re-encoded SAE feature.'])
    Path(prefix+'_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    report = ('# Equal-norm SAE direction controls\n\n'
        'Primary endpoint: absolute candidate margin effect minus the average absolute control effect, '
        'averaged over both signs within each random direction and then over directions. '
        'Each control has the same hidden-state L2 perturbation budget as its candidate on that example. '
        'Control IDs and the primary endpoint were frozen in design.json before control inference.\n\n'
        'Original candidate interventions and calibration statistics were reused. No candidate interventions were rerun.\n\n'
        '## Comparison\n\n'+pd.DataFrame(comparisons).to_csv(index=False)+'\n'
        '## Limits\n\n'+'\n'.join('- '+s for s in metadata['caveats'])+'\n\n'
        '## Independent confirmation\n\n'
        'Freeze targets, control IDs, both signs, per-example radius rule and absolute-effect endpoint. '
        'Select new RC input pairs excluding discovery, calibration and all previously evaluated pairs, including reversals; '
        'prefer held-out subject/distractor lexicons or templates and group sentence variants. '
        'Predefine a practically meaningful advantage and plan sample size for 80% power with familywise alpha 0.05 across three targets. '
        'Use group bootstrap if related sentence variants are present, retain both signs as pairs and account for direction uncertainty. '
        'Do not replace controls based on confirmation outputs. This experiment tests direction specificity under a fixed perturbation budget, '
        'not semantic concept identity or superiority under natural feature resampling.\n')
    Path(prefix+'_report.md').write_text(report,encoding='utf-8')
    print('\nCOMPARISON\n'+pd.DataFrame(comparisons).to_string(index=False),flush=True)
    print('CHECKS '+json.dumps(errors),flush=True)
    print(f'Saved {prefix}_*; 120 historical candidate rows reused, 0 reruns',flush=True)


if __name__=='__main__':
    main()
