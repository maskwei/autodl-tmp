"""Paired single-SAE-feature interventions for Pythia-70M RC candidates.

The intervention is x' = x + (f_patch - f_clean) * decoder[:, feature].
Only one token position is edited; the original reconstruction residual stays
intact. Effects are clean logit margin minus intervened logit margin.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from data_loading_utils import load_examples
from dictionary_loading_utils import load_saes_and_submodules
from nnsight import LanguageModel


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_candidates(path, top_k, min_layer=None, max_layer=None):
    # Restrict the original Top-K; do not fill excluded slots with lower ranks.
    candidates = pd.read_csv(path).head(top_k).copy()
    required = ['module', 'position', 'feature_id', 'sfc_effect']
    if candidates.empty or not set(required).issubset(candidates):
        raise ValueError(f'Candidates must contain nonempty columns {required}')
    layers = candidates['module'].str.extract(r'^(?:attn|mlp|resid)_(\d+)$', expand=False)
    invalid = layers.isna() & candidates['module'].ne('embed')
    if invalid.any():
        raise ValueError(f'Unknown modules: {candidates.loc[invalid, "module"].tolist()}')
    candidates['layer'] = layers.fillna(-1).astype(int)
    candidates['candidate_rank'] = candidates.index + 1
    if min_layer is not None:
        candidates = candidates[candidates.layer >= min_layer]
    if max_layer is not None:
        candidates = candidates[candidates.layer <= max_layer]
    if candidates.empty:
        raise ValueError('No candidates within the requested layer range')
    if candidates.duplicated(['module', 'position', 'feature_id']).any():
        raise ValueError('Duplicate candidate nodes')
    return candidates


def calibration_stats(model, by_name, dictionaries, groups, examples, batch_size):
    """Match controls using feature activity, never evaluation output effects."""
    totals = {}
    for begin in range(0, len(examples), batch_size):
        batch = examples[begin:begin + batch_size]
        captured = []
        for key in ('clean_prefix', 'patch_prefix'):
            features = {}
            with torch.no_grad(), model.trace([e[key] for e in batch]):
                for name, pos in groups:
                    submodule = by_name[name]
                    features[name, pos] = dictionaries[submodule].encode(submodule.get_activation()[:, pos, :]).save()
            captured.append({k: v.value.detach().double().cpu() for k, v in features.items()})
        for group in groups:
            clean, patch = captured[0][group], captured[1][group]
            delta = (patch - clean).abs()
            if not torch.isfinite(clean).all() or not torch.isfinite(patch).all():
                raise ValueError(f'Nonfinite calibration activations at {group}')
            values = torch.stack(((clean.abs() + patch.abs()).sum(0) / 2,
                                  delta.sum(0), (delta > 1e-6).double().sum(0)))
            totals[group] = totals.get(group, torch.zeros_like(values)) + values
        print(f'Calibration {min(begin + batch_size, len(examples))}/{len(examples)}', flush=True)
    return {k: (v / len(examples)).numpy() for k, v in totals.items()}


def choose_active_control(stats, target, available):
    """Nearest active noncandidate; explicitly flag poor matches."""
    eligible = np.array([k for k in available if stats[1, k] > 1e-6 and stats[2, k] > 0], dtype=int)
    if not len(eligible):
        raise ValueError('No active control with changing feature values on calibration data')
    ref = stats[:, target]
    if ref[1] <= 1e-6:
        raise ValueError('Candidate has no feature change on calibration data; increase calibration examples')
    distances = (np.log((stats[0, eligible] + 1e-6) / (ref[0] + 1e-6)) ** 2
                 + np.log((stats[1, eligible] + 1e-6) / (ref[1] + 1e-6)) ** 2
                 + ((stats[2, eligible] - ref[2]) / 0.2) ** 2)
    ratios = (stats[:2, eligible] + 1e-6) / (ref[:2, None] + 1e-6)
    acceptable = (((ratios >= 0.5) & (ratios <= 2)).all(axis=0)
                  & (abs(stats[2, eligible] - ref[2]) <= 0.2))
    choices = np.flatnonzero(acceptable) if acceptable.any() else np.arange(len(eligible))
    best = int(choices[np.argmin(distances[choices])])
    control = int(eligible[best])
    ratios = (stats[:2, control] + 1e-6) / (ref[:2] + 1e-6)
    matched = bool(((ratios >= 0.5) & (ratios <= 2)).all() and abs(stats[2, control] - ref[2]) <= 0.2)
    return control, float(distances[best]), matched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=Path, default=PROJECT / 'circuits/figures/rc_top20_candidates.csv')
    parser.add_argument('--circuit', type=Path, default=PROJECT / 'circuits/figures/pythia-70m-deduped_rc_train_n100_aggnone_node0.1.pt')
    parser.add_argument('--data', type=Path, default=PROJECT / 'data/rc_test.json')
    parser.add_argument('--examples', type=int, default=40)
    parser.add_argument('--batch-size', type=int, default=10)
    parser.add_argument('--top-k', type=int, default=20)
    parser.add_argument('--min-layer', type=int, help='Keep original Top-K candidates at or above this layer; embed is -1')
    parser.add_argument('--max-layer', type=int, help='Keep original Top-K candidates at or below this layer')
    parser.add_argument('--control-mode', choices=['random', 'active-matched'], default='random')
    parser.add_argument('--calibration-data', type=Path, default=PROJECT / 'data/rc_train.json')
    parser.add_argument('--calibration-examples', type=int, default=100)
    parser.add_argument('--seed', type=int, default=12)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output-prefix', type=Path, default=PROJECT / 'circuits/figures/rc_feature_patching')
    args = parser.parse_args()
    if min(args.examples, args.batch_size, args.top_k, args.calibration_examples) < 1:
        parser.error('examples, batch-size, top-k and calibration-examples must be positive')
    if args.min_layer is not None and args.max_layer is not None and args.min_layer > args.max_layer:
        parser.error('min-layer must not exceed max-layer')
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    candidates = select_candidates(args.candidates, args.top_k, args.min_layer, args.max_layer)
    circuit = torch.load(args.circuit, map_location='cpu', weights_only=False)
    for row in candidates.itertuples():
        values = circuit['nodes'][row.module].act
        if not (0 <= row.position < values.shape[0] and 0 <= row.feature_id < values.shape[1]):
            raise ValueError(f'Candidate outside circuit dimensions: {row}')
        if not np.isclose(float(values[row.position, row.feature_id]), row.sfc_effect, atol=1e-6):
            raise ValueError('Candidate scores do not match this circuit')
    lengths = {v.act.shape[0] for v in circuit['nodes'].values() if hasattr(v, 'act')}
    if len(lengths) != 1:
        raise ValueError('Expected aggregation=none with a common token length')
    expected_length = lengths.pop()

    model = LanguageModel('EleutherAI/pythia-70m-deduped', device_map=args.device,
                          dispatch=True, torch_dtype=torch.float32, attn_implementation='eager')
    model.eval()
    submodules, dictionaries = load_saes_and_submodules(
        model, include_embed=True, dtype=torch.float32, device=args.device)
    by_name = {s.name: s for s in submodules}
    examples = load_examples(str(args.data), args.examples, model,
                             use_min_length_only=True, seed=args.seed)
    if not examples:
        raise ValueError('No compatible evaluation examples')
    for example in examples:
        for key in ('clean_prefix', 'patch_prefix'):
            if len(model.tokenizer(example[key]).input_ids) != expected_length:
                raise ValueError('Evaluation token lengths differ from circuit positions')
    discovery_pairs = {(x['clean_prefix'], x['patch_prefix']) for x in circuit['examples']}
    overlap = sum((x['clean_prefix'], x['patch_prefix']) in discovery_pairs for x in examples)
    if overlap:
        raise ValueError(f'{overlap} evaluation pairs overlap circuit discovery data')

    calibration = []
    stats = {}
    if args.control_mode == 'active-matched':
        calibration = load_examples(str(args.calibration_data), args.calibration_examples, model,
                                    use_min_length_only=True, seed=args.seed)
        if not calibration:
            raise ValueError('No calibration examples')
        for e in calibration:
            if any(len(model.tokenizer(e[k]).input_ids) != expected_length for k in ('clean_prefix', 'patch_prefix')):
                raise ValueError('Calibration token positions differ from circuit positions')
        test_pairs = {(e['clean_prefix'], e['patch_prefix']) for e in examples}
        if any((e['clean_prefix'], e['patch_prefix']) in test_pairs for e in calibration):
            raise ValueError('Control calibration pairs overlap evaluation pairs')
        groups = sorted(set(zip(candidates.module, candidates.position)))
        stats = calibration_stats(model, by_name, dictionaries, groups, calibration, args.batch_size)

    targets = []
    used = set()
    for row in candidates.itertuples():
        rank = int(row.candidate_rank)
        submodule = by_name[row.module]
        width = dictionaries[submodule].dict_size
        base = dict(candidate_rank=rank, module=row.module, layer=int(row.layer), position=int(row.position))
        scores = circuit['nodes'][row.module].act[row.position]
        # In matched mode do not preselect controls by their estimated output
        # effect: even another high-SFC feature is eligible if not a target.
        excluded = set() if args.control_mode == 'active-matched' else set((scores.abs() > 0.1).nonzero().flatten().tolist())
        excluded.update(int(r.feature_id) for r in candidates.itertuples()
                        if r.module == row.module and r.position == row.position)
        available = [k for k in range(width) if k not in excluded and (row.module, row.position, k) not in used]
        match_info = {}
        if args.control_mode == 'active-matched':
            group_stats = stats[row.module, row.position]
            control, distance, matched = choose_active_control(group_stats, int(row.feature_id), available)
            match_info = dict(match_distance=distance, match_within_tolerance=matched)
            candidate_stats = dict(calibration_mean_abs_activation=float(group_stats[0, row.feature_id]),
                calibration_mean_abs_feature_delta=float(group_stats[1, row.feature_id]),
                calibration_changed_fraction=float(group_stats[2, row.feature_id]))
            control_stats = dict(calibration_mean_abs_activation=float(group_stats[0, control]),
                calibration_mean_abs_feature_delta=float(group_stats[1, control]),
                calibration_changed_fraction=float(group_stats[2, control]))
        else:
            control = int(rng.choice(available))
            candidate_stats, control_stats = {}, {}
        used.add((row.module, row.position, control))
        targets.append(dict(base, kind='candidate', feature_id=int(row.feature_id),
                            sfc_effect=float(row.sfc_effect), **match_info, **candidate_stats))
        targets.append(dict(base, kind='matched_control' if args.control_mode == 'active-matched' else 'random_control',
                            feature_id=control, sfc_effect=float(scores[control]), **match_info, **control_stats))

    if args.control_mode == 'active-matched':
        matched_count = sum(t['match_within_tolerance'] for t in targets if t['kind'] == 'candidate')
        print(f'Matching quality: {matched_count}/{len(candidates)} within 0.5-2x activity/delta and 0.2 change-frequency gap; other pairs flagged', flush=True)

    details = []
    noop_max = 0.0
    baseline_margins = []
    groups = sorted({(r['module'], r['position']) for r in targets})
    print(f'Evaluating {len(candidates)} candidates + {len(candidates)} {args.control_mode} controls on {len(examples)} paired examples', flush=True)
    for begin in range(0, len(examples), args.batch_size):
        batch = examples[begin:begin + args.batch_size]
        clean_text = [e['clean_prefix'] for e in batch]
        patch_text = [e['patch_prefix'] for e in batch]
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
        baseline_margins.extend(clean_margin.cpu().tolist())

        for target in targets:
            name, pos, fid = target['module'], target['position'], target['feature_id']
            submodule = by_name[name]
            dictionary = dictionaries[submodule]
            clean_f = clean_features[name, pos][:, fid]
            patch_f = patch_features[name, pos][:, fid]
            direction = dictionary.decoder.weight[:, fid].detach()
            delta_x = (patch_f - clean_f)[:, None] * direction[None, :]
            with torch.no_grad(), model.trace(clean_text):
                activation = submodule.get_activation().clone()
                activation[:, pos, :] = activation[:, pos, :] + delta_x
                submodule.set_activation(activation)
                patched_metric = margin().save()
            patched_margin = patched_metric.value.detach()
            effect = clean_margin - patched_margin
            if not torch.isfinite(effect).all():
                raise ValueError(f'Nonfinite intervention effect: {target}')
            for j, example in enumerate(batch):
                details.append(dict(target, example_index=begin+j,
                    clean_prefix=example['clean_prefix'], patch_prefix=example['patch_prefix'],
                    clean_answer=example['clean_answer'], patch_answer=example['patch_answer'],
                    clean_token=model.tokenizer.decode([model.tokenizer(example['clean_prefix']).input_ids[pos]]),
                    patch_token=model.tokenizer.decode([model.tokenizer(example['patch_prefix']).input_ids[pos]]),
                    clean_margin=float(clean_margin[j]), patched_margin=float(patched_margin[j]),
                    effect=float(effect[j]), clean_feature=float(clean_f[j]), patch_feature=float(patch_f[j])))

        # Clean-to-clean interventions must reproduce the original margin.
        if begin == 0:
            for name, pos in groups:
                submodule = by_name[name]
                with torch.no_grad(), model.trace(clean_text):
                    activation = submodule.get_activation().clone()
                    activation[:, pos, :] = activation[:, pos, :] + torch.zeros(len(batch), 512, device=args.device)
                    submodule.set_activation(activation)
                    check = margin().save()
                difference = (check.value - clean_margin).abs().max().item()
                noop_max = max(noop_max, difference)
                if difference > 1e-4:
                    raise RuntimeError(f'No-op check failed for {name}: {difference}')
        print(f'Completed {min(begin + args.batch_size, len(examples))}/{len(examples)} examples', flush=True)

    detail = pd.DataFrame(details)
    summaries = []
    for target in targets:
        rows = detail[(detail.kind == target['kind']) & (detail.candidate_rank == target['candidate_rank'])]
        values = rows.effect.to_numpy()
        boot = values[rng.integers(0, len(values), size=(2000, len(values)))].mean(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        summaries.append(dict(target, n=len(values), mean_effect=float(values.mean()),
            ci95_low=float(lo), ci95_high=float(hi), positive_fraction=float((values > 1e-6).mean()),
            clean_margin_mean=float(rows.clean_margin.mean()), patched_margin_mean=float(rows.patched_margin.mean()),
            changed_feature_fraction=float((abs(rows.patch_feature - rows.clean_feature) > 1e-6).mean()),
            mean_abs_feature_delta=float(abs(rows.patch_feature - rows.clean_feature).mean())))
    summary = pd.DataFrame(summaries)
    candidate_results = summary[summary.kind == 'candidate'].sort_values('mean_effect', ascending=False)
    comparisons = []
    for row in candidates.itertuples():
        cand = detail[(detail.kind == 'candidate') & (detail.candidate_rank == row.candidate_rank)].sort_values('example_index')
        ctrl = detail[(detail.kind != 'candidate') & (detail.candidate_rank == row.candidate_rank)].sort_values('example_index')
        if not np.array_equal(cand.example_index, ctrl.example_index):
            raise ValueError('Candidate/control evaluation pairs do not align')
        advantage = cand.effect.to_numpy() - ctrl.effect.to_numpy()
        boot = advantage[rng.integers(0, len(advantage), size=(2000, len(advantage)))].mean(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        comparisons.append(dict(candidate_rank=int(row.candidate_rank), module=row.module,
            position=int(row.position), feature_id=int(row.feature_id), control_feature_id=int(ctrl.iloc[0].feature_id),
            candidate_mean_effect=float(cand.effect.mean()), control_mean_effect=float(ctrl.effect.mean()),
            paired_mean_advantage=float(advantage.mean()), advantage_ci95_low=float(lo), advantage_ci95_high=float(hi),
            control_changed_fraction=float((abs(ctrl.patch_feature - ctrl.clean_feature) > 1e-6).mean()),
            match_within_tolerance=bool(cand.iloc[0].match_within_tolerance) if args.control_mode == 'active-matched' else None))
    comparison = pd.DataFrame(comparisons)
    correlation = candidate_results.sfc_effect.rank().corr(candidate_results.mean_effect.rank()) if len(candidates) > 1 else float('nan')
    prefix = args.output_prefix
    prefix.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(str(prefix) + '_summary.csv', index=False)
    detail.to_csv(str(prefix) + '_per_example.csv', index=False)
    candidates.to_csv(str(prefix) + '_candidates.csv', index=False)
    comparison.to_csv(str(prefix) + '_comparison.csv', index=False)
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=PROJECT, text=True).strip()
    except subprocess.CalledProcessError:
        commit = None
    metadata = dict(model='EleutherAI/pythia-70m-deduped', dataset=str(args.data.resolve()),
        candidates_sha256=sha256(args.candidates), circuit_sha256=sha256(args.circuit),
        dataset_sha256=sha256(args.data), script_sha256=sha256(__file__), git_commit=commit,
        seed=args.seed, n_examples=len(examples), n_candidates=len(candidates), batch_size=args.batch_size,
        source_top_k=args.top_k, min_layer=args.min_layer, max_layer=args.max_layer,
        selected_candidate_ranks=candidates.candidate_rank.tolist(),
        token_length=expected_length, discovery_overlap_pairs=overlap, noop_max_error=noop_max,
        baseline_margin_mean=float(np.mean(baseline_margins)),
        sfc_vs_patch_spearman=None if pd.isna(correlation) else float(correlation),
        intervention='one feature, one position; clean activation plus paired feature delta times decoder direction; original SAE residual preserved',
        effect='clean margin minus patched margin; margin = clean-answer logit minus patch-answer logit',
        control_mode=args.control_mode,
        controls='one noncandidate feature at the same module/position; active-matched mode minimizes log activity ratio squared + log delta ratio squared + (change-frequency gap/0.2)^2 on calibration data only; uniqueness enforced within module/position',
        control_pool=('excludes selected candidate nodes only; other SFC scores are not used for active-matched control selection'
                      if args.control_mode == 'active-matched' else 'excludes selected candidates and all circuit feature nodes with abs SFC score > 0.1 at the same module/position'),
        calibration_dataset=str(args.calibration_data.resolve()) if calibration else None,
        calibration_dataset_sha256=sha256(args.calibration_data) if calibration else None,
        calibration_n=len(calibration),
        ci='2000 paired-example bootstrap means; exploratory, not multiple-testing adjusted',
        versions={k: importlib.metadata.version(k) for k in ['torch', 'nnsight', 'transformers', 'dictionary_learning']})
    Path(str(prefix) + '_metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    print(candidate_results[['module', 'position', 'feature_id', 'sfc_effect', 'mean_effect', 'ci95_low', 'ci95_high', 'positive_fraction']].to_string(index=False))
    print('Candidate vs control (paired effects):')
    print(comparison.to_string(index=False))
    print(f'Baseline mean margin: {np.mean(baseline_margins):.6f}; no-op max error: {noop_max:.2g}; Spearman: {correlation:.4f}')
    print(f'Saved {prefix}_summary.csv, {prefix}_per_example.csv, {prefix}_metadata.json')


if __name__ == '__main__':
    main()
