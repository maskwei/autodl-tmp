"""Freeze and evaluate a family-disjoint confirmation of equal-L2 SAE directions.

Phase 1 (--plan-only) uses text identities, tokenization and pilot variance only.
Phase 2 (--run) evaluates the frozen examples and the unchanged 15 directions.
The primary sampling unit is a subject/distractor lexical family. All four
clean subject/distractor number conditions receive equal weight within family.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from validate_rc_features import PROJECT, LanguageModel, load_saes_and_submodules, sha256
from validate_rc_matched_controls import TARGETS, IDENTITY, EPS
from validate_rc_equal_norm_controls import equal_norm_delta

CASES = ['singular_singular', 'singular_plural', 'plural_singular', 'plural_plural']


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def family_maps(rows):
    subjects, singular_distractors = {}, set()
    for e in rows:
        a, b = e['clean_prefix'].split(), e['patch_prefix'].split()
        if len(a) != 6 or len(b) != 6 or e['case'] not in CASES:
            raise ValueError('Unexpected RC template or case label')
        if a[0] != 'The' or a[2:4] != ['that', 'the'] or a[:1]+a[2:] != b[:1]+b[2:]:
            raise ValueError('Expected only the main subject to change in each pair')
        singular = a[1] if e['case'].startswith('singular') else b[1]
        for word in (a[1], b[1]):
            if word in subjects and subjects[word] != singular:
                raise ValueError('Ambiguous subject-number alias')
            subjects[word] = singular
        if e['case'].endswith('singular'):
            singular_distractors.add(a[4])
    # All distractors in this version of the supplied RC data are regular plurals.
    # Validate the mapping rather than silently stemming arbitrary words.
    distractors = {word: word for word in singular_distractors}
    for e in rows:
        word = e['clean_prefix'].split()[4]
        if word not in distractors:
            if not word.endswith('s') or word[:-1] not in singular_distractors:
                raise ValueError(f'Unrecognized distractor plural {word}')
            distractors[word] = word[:-1]
    return subjects, distractors


def family_key(example, maps):
    words = example['clean_prefix'].split()
    return maps[0][words[1]]+'|'+maps[1][words[4]]


def valid_example(e, tokenizer, length):
    for prefix, answer in [('clean_prefix', 'clean_answer'), ('patch_prefix', 'patch_answer')]:
        ids = tokenizer(e[prefix]).input_ids
        ans = tokenizer(e[answer]).input_ids
        if ans and ans[0] == tokenizer.bos_token_id:
            ans = ans[1:]
        if len(ids) != length or len(ans) != 1 or ids+ans != tokenizer(e[prefix]+e[answer]).input_ids:
            return False
    return True


def family_intervals(values, seed=12, draws=40000):
    """Rows are independent lexical families; columns are three fixed targets."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3 or values.shape[0] < 2 or not np.isfinite(values).all():
        raise ValueError('Expected finite family x 3 primary differences')
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(values), (draws, len(values)))
    boot = np.empty((draws, 3))
    for begin in range(0, draws, 500):
        boot[begin:begin+500] = values[samples[begin:begin+500]].mean(axis=1)
    return np.quantile(boot, [.025, .975, .025/3, 1-.025/3], axis=0)


def freeze_plan(args):
    prefix = str(args.output_prefix)
    if any(Path(prefix+suffix).exists() for suffix in ['_design.json', '_examples.jsonl', '_controls.csv', '_metadata.json']):
        raise FileExistsError('Confirmation plan already exists; use --run to evaluate it')
    pilot_prefix = PROJECT/'circuits/figures/rc_equal_norm_top3'
    pilot_design_path = Path(str(pilot_prefix)+'_design.json')
    pilot_metadata_path = Path(str(pilot_prefix)+'_metadata.json')
    pilot_controls_path = Path(str(pilot_prefix)+'_controls.csv')
    pilot_paired_path = Path(str(pilot_prefix)+'_paired_per_example.csv')
    calibration_path = PROJECT/'circuits/figures/rc_activation_matched_top3_metadata.json'
    circuit_path = PROJECT/'circuits/figures/pythia-70m-deduped_rc_train_n100_aggnone_node0.1.pt'
    train_path, test_path = PROJECT/'data/rc_train.json', PROJECT/'data/rc_test.json'
    pilot_design = json.loads(pilot_design_path.read_text())
    pilot_meta = json.loads(pilot_metadata_path.read_text())
    calibration = json.loads(calibration_path.read_text())
    if pilot_design['targets'] != [list(t) for t in TARGETS] or pilot_design['signs'] != [-1, 1]:
        raise ValueError('Pilot targets or signs changed')
    if pilot_meta['evaluation_source_sha256'] != sha256(test_path):
        raise ValueError('Evaluation dataset changed')
    if calibration['calibration_sha256'] != sha256(train_path):
        raise ValueError('Calibration dataset changed')
    for path, digest in pilot_design['source_hashes'].items():
        if sha256(path) != digest:
            raise ValueError('Historical candidate result changed')
    controls = pd.read_csv(pilot_controls_path)
    if len(controls) != 15:
        raise ValueError('Expected exactly the previously selected 15 directions')
    for name, pos, fid in TARGETS:
        group = controls[(controls.module==name)&(controls.position==pos)&(controls.candidate_feature_id==fid)]
        if len(group) != 5 or group.control_feature_id.nunique() != 5:
            raise ValueError('Five unique fixed directions required per candidate')

    train, test = read_jsonl(train_path), read_jsonl(test_path)
    maps = family_maps(train+test)
    circuit = torch.load(circuit_path, map_location='cpu', weights_only=False)
    discovery = [{key:e[key] for key in IDENTITY} for e in circuit['examples']]
    del circuit
    if sha256(circuit_path) != calibration['historical_metadata']['circuit_sha256']:
        raise ValueError('Discovery circuit changed')
    used = discovery+calibration['calibration_examples']+pilot_design['evaluation_examples']
    blocked_families = {family_key(e,maps) for e in used}
    blocked_prefixes = {e[key] for e in used for key in IDENTITY[:2]}
    grouped = {}
    for index,e in enumerate(test):
        family = family_key(e,maps)
        if family not in blocked_families:
            grouped.setdefault(family,{case:[] for case in CASES})[e['case']].append(dict(e,source_row=index,family=family))

    # Size planning uses pilot family-level variance only, before new outputs.
    old_differences = pd.read_csv(pilot_paired_path)
    pilot_families = [family_key(e,maps) for e in pilot_design['evaluation_examples']]
    power_plan = []
    z_alpha = NormalDist().inv_cdf(1-.05/(2*3))
    z_power = NormalDist().inv_cdf(.8)
    for name,pos,fid in TARGETS:
        x = old_differences[(old_differences.module==name)&(old_differences.feature_id==fid)].copy()
        x['family'] = [pilot_families[int(index)] for index in x.example_index]
        grouped_pilot = x.groupby('family').abs_effect_advantage.mean()
        sd = float(grouped_pilot.std(ddof=1))
        required = int(np.ceil(((z_alpha+z_power)*sd/args.minimum_effect)**2))
        power_plan.append(dict(module=name,feature_id=fid,pilot_families=len(grouped_pilot),
            pilot_family_sd=sd,approx_required_families=required))
    desired = max(80,max(row['approx_required_families'] for row in power_plan))
    tokenizer = AutoTokenizer.from_pretrained('EleutherAI/pythia-70m-deduped',local_files_only=True)
    rng = np.random.default_rng(args.seed)
    selected_groups, incompatible = [], []
    for family in rng.permutation(sorted(grouped)):
        selected, seen_prefixes = [], set()
        for case in CASES:
            found = None
            options = grouped[family][case]
            for index in rng.permutation(len(options)):
                e = options[int(index)]
                prefixes = {e[key] for key in IDENTITY[:2]}
                if prefixes & (blocked_prefixes|seen_prefixes):
                    continue
                if valid_example(e,tokenizer,calibration['historical_metadata']['token_length']):
                    found = e
                    break
            if found is None:
                break
            selected.append(found)
            seen_prefixes.update(found[key] for key in IDENTITY[:2])
        if len(selected)==4:
            selected_groups.append(selected)
        else:
            incompatible.append(family)
    if not selected_groups:
        raise ValueError('No compatible family-disjoint confirmation data')
    n_families = min(desired,len(selected_groups))
    if n_families < max(row['approx_required_families'] for row in power_plan):
        raise ValueError('Insufficient families for the planned pilot-variance-based power; do not lower the effect threshold after seeing outputs')
    examples = [dict(e,example_index=i) for i,e in enumerate(e for group in selected_groups[:n_families] for e in group)]
    selected_families = {e['family'] for e in examples}
    selected_prefixes = {e[key] for e in examples for key in IDENTITY[:2]}
    if selected_families & blocked_families or selected_prefixes & blocked_prefixes:
        raise ValueError('Confirmation leakage')
    if len(selected_prefixes)!=2*len(examples):
        raise ValueError('Duplicate or reversed input-pair variants in confirmation data')
    for row in power_plan:
        row['approx_power_at_minimum_effect'] = NormalDist().cdf(args.minimum_effect*np.sqrt(n_families)/row['pilot_family_sd']-z_alpha)
    paths = [pilot_design_path,pilot_metadata_path,pilot_controls_path,pilot_paired_path,
        calibration_path,circuit_path,train_path,test_path,
        PROJECT/'scripts/validate_rc_features.py',PROJECT/'scripts/validate_rc_equal_norm_controls.py',
        PROJECT/'scripts/validate_rc_matched_controls.py',PROJECT/'data_loading_utils.py',PROJECT/'dictionary_loading_utils.py']
    source_hashes = {str(path):sha256(path) for path in paths}
    source_hashes.update(pilot_design['source_hashes'])
    args.output_prefix.parent.mkdir(parents=True,exist_ok=True)
    Path(prefix+'_controls.csv').write_bytes(pilot_controls_path.read_bytes())
    Path(prefix+'_examples.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in examples),encoding='utf-8')
    design = dict(experiment='family-disjoint confirmation of fixed equal-L2 SAE directions',
        seed=args.seed,targets=TARGETS,signs=[-1,1],n_directions_per_target=5,
        source_hashes=source_hashes,script_sha256=sha256(__file__),
        controls_sha256=sha256(prefix+'_controls.csv'),examples_sha256=sha256(prefix+'_examples.jsonl'),
        family_definition='singular main-subject noun + singular distractor noun; ignore all number, relative-verb and answer variants',
        excluded_families=sorted(blocked_families),source_candidate_families=len(grouped),
        compatible_families=len(selected_groups),incompatible_families=incompatible,
        selected_families=sorted(selected_families),n_families=n_families,n_examples=len(examples),
        cases=CASES,examples_per_family=4,family_overlap_with_prior=0,prefix_overlap_with_prior=0,
        unique_confirmation_prefixes=len(selected_prefixes),
        primary='family mean of abs(candidate_effect) minus mean over fixed directions of mean over +/- signs of abs(control_effect); all four number cases equally weighted',
        intervention='candidate uses natural paired feature delta; control uses +/- abs(candidate_delta)*norm(candidate_decoder)*unit(control_decoder)',
        bootstrap='40000 joint paired resamples of lexical families; fixed directions and sign pairs remain together; 95% descriptive and 98.333% Bonferroni intervals across three targets',
        confirmation_rule='For each target, Bonferroni lower bound > 0; report all three outcomes regardless of sign',
        minimum_effect_for_power=args.minimum_effect,power_target=.8,planned_minimum_families=80,power_plan=power_plan,
        power_caveat='Normal approximation from only 38 pilot families; confirmation uses four cases per family, unlike the pilot. This is an approximate size plan, not a guaranteed power bound.',
        model='EleutherAI/pythia-70m-deduped',device=args.device,batch_size=10,
        token_length=calibration['historical_metadata']['token_length'],versions=pilot_meta['versions'],
        sae_hashes=pilot_meta['sae_hashes'],
        limits=['New input families, not new vocabulary or a new RC template.',
            'Primary inference is conditional on the fixed 15 sampled directions and this vocabulary/template.',
            'Family bootstrap handles within-family variants; shared words across different families may still limit generalization.',
            'Equal-norm direction perturbations are not natural activation-matched resampling or evidence of concept semantics.'])
    Path(prefix+'_design.json').write_text(json.dumps(design,indent=2),encoding='utf-8')
    print(json.dumps({key:design[key] for key in ['source_candidate_families','compatible_families','n_families','n_examples','family_overlap_with_prior','prefix_overlap_with_prior','power_plan']},indent=2))
    print('Frozen plan; no confirmation model outputs have been evaluated.')


def run_confirmation(args):
    prefix = str(args.output_prefix)
    for suffix in ['_per_example.csv','_family_effects.csv','_comparison.csv','_metadata.json','_report.md']:
        if Path(prefix+suffix).exists():
            raise FileExistsError('Confirmation output already exists; no repeat evaluation or overwrite')
    plan_path = Path(prefix+'_design.json')
    plan = json.loads(plan_path.read_text())
    if sha256(__file__)!=plan['script_sha256']:
        raise ValueError('Script changed after the plan was frozen')
    for path,digest in plan['source_hashes'].items():
        if sha256(path)!=digest:
            raise ValueError(f'Frozen source changed: {path}')
    if sha256(prefix+'_controls.csv')!=plan['controls_sha256'] or sha256(prefix+'_examples.jsonl')!=plan['examples_sha256']:
        raise ValueError('Frozen controls or examples changed')
    versions = {key:importlib.metadata.version(key) for key in plan['versions']}
    if versions!=plan['versions']:
        raise ValueError('Environment changed')
    examples = read_jsonl(prefix+'_examples.jsonl')
    controls = pd.read_csv(prefix+'_controls.csv')
    torch.manual_seed(plan['seed'])
    model = LanguageModel(plan['model'],device_map=plan['device'],dispatch=True,
        torch_dtype=torch.float32,attn_implementation='eager')
    model.eval()
    submodules,dictionaries = load_saes_and_submodules(model,include_embed=True,
        dtype=torch.float32,device=plan['device'])
    by_name = {module.name:module for module in submodules}
    for name,pos,fid in TARGETS:
        checkpoint = PROJECT/('dictionaries/pythia-70m-deduped/'+name.replace('_','_out_layer')+'/10_32768/ae.pt')
        if sha256(checkpoint)!=plan['sae_hashes'][name]:
            raise ValueError('SAE checkpoint changed')
    if not all(valid_example(e,model.tokenizer,plan['token_length']) for e in examples):
        raise ValueError('Frozen tokenization no longer valid')
    groups = sorted({(name,pos) for name,pos,_ in TARGETS})
    details,noop_checks = [],[]
    errors = dict(noop_max_error=0.0,norm_max_absolute_error=0.0,norm_max_relative_error=0.0)
    for begin in range(0,len(examples),plan['batch_size']):
        batch = examples[begin:begin+plan['batch_size']]
        good = torch.tensor([model.tokenizer(e['clean_answer']).input_ids[-1] for e in batch],device=plan['device'])
        bad = torch.tensor([model.tokenizer(e['patch_answer']).input_ids[-1] for e in batch],device=plan['device'])
        clean_text = [e['clean_prefix'] for e in batch]

        def margin():
            logits = model.output.logits[:,-1,:]
            return logits.gather(-1,good[:,None]).squeeze(-1)-logits.gather(-1,bad[:,None]).squeeze(-1)

        captures = []
        for key in IDENTITY[:2]:
            features = {}
            with torch.no_grad(),model.trace([e[key] for e in batch]):
                for name,pos in groups:
                    submodule = by_name[name]
                    features[name,pos] = dictionaries[submodule].encode(submodule.get_activation()[:,pos,:]).save()
                metric = margin().save()
            captures.append(({key:value.value.detach() for key,value in features.items()},metric.value.detach()))
        clean_features,clean_margin = captures[0]
        patch_features,_ = captures[1]

        def intervene(name,pos,delta_x):
            submodule = by_name[name]
            with torch.no_grad(),model.trace(clean_text):
                activation = submodule.get_activation().clone()
                activation[:,pos,:] = activation[:,pos,:]+delta_x
                submodule.set_activation(activation)
                metric = margin().save()
            value = metric.value.detach()
            if not torch.isfinite(value).all():
                raise ValueError('Nonfinite intervention output')
            return value

        def record(name,pos,candidate,fid,kind,sign,delta_x,budget,patched):
            measured = delta_x.norm(dim=-1)
            absolute = (measured-budget).abs()
            relative = absolute/budget.clamp_min(EPS)
            errors['norm_max_absolute_error'] = max(errors['norm_max_absolute_error'],float(absolute.max()))
            errors['norm_max_relative_error'] = max(errors['norm_max_relative_error'],float(relative.max()))
            if not torch.isfinite(delta_x).all() or float(relative.max())>1e-5:
                raise ValueError('Equal-norm check failed')
            for j,e in enumerate(batch):
                details.append(dict(module=name,position=pos,candidate_feature_id=candidate,feature_id=fid,
                    kind=kind,sign=sign,example_index=e['example_index'],family=e['family'],case=e['case'],
                    **{key:e[key] for key in IDENTITY},clean_margin=float(clean_margin[j]),
                    patched_margin=float(patched[j]),effect=float(clean_margin[j]-patched[j]),
                    clean_feature=float(clean_features[name,pos][j,fid]),patch_feature=float(patch_features[name,pos][j,fid]),
                    perturbation_norm=float(measured[j]),budget_norm=float(budget[j])))

        for name,pos,fid in TARGETS:
            direction = dictionaries[by_name[name]].decoder.weight[:,fid].detach()
            delta = patch_features[name,pos][:,fid]-clean_features[name,pos][:,fid]
            budget = delta.abs()*direction.norm()
            candidate_delta_x = delta[:,None]*direction[None,:]
            record(name,pos,fid,fid,'candidate',0,candidate_delta_x,budget,intervene(name,pos,candidate_delta_x))
            group = controls[(controls.module==name)&(controls.position==pos)&(controls.candidate_feature_id==fid)]
            for control in group.control_feature_id.astype(int):
                control_direction = dictionaries[by_name[name]].decoder.weight[:,control].detach()
                for sign in [-1,1]:
                    delta_x = equal_norm_delta(delta,direction,control_direction,sign)
                    record(name,pos,fid,control,'equal_norm_control',sign,delta_x,budget,intervene(name,pos,delta_x))
        for name,pos in groups:
            width = dictionaries[by_name[name]].decoder.weight.shape[0]
            check = intervene(name,pos,torch.zeros(len(batch),width,device=plan['device']))
            error = float((check-clean_margin).abs().max())
            errors['noop_max_error'] = max(errors['noop_max_error'],error)
            noop_checks.append(dict(module=name,position=pos,batch_start=begin,max_error=error))
            if error>1e-4:
                raise ValueError('No-op failed')
        print(f'Confirmation {begin+len(batch)}/{len(examples)} examples',flush=True)
    detail = pd.DataFrame(details)
    paired = []
    for name,pos,fid in TARGETS:
        sub = detail[(detail.module==name)&(detail.candidate_feature_id==fid)]
        cand = sub[sub.kind=='candidate'].sort_values('example_index')
        ctrl = sub[sub.kind=='equal_norm_control'].copy()
        by_direction = ctrl.assign(abs_effect=ctrl.effect.abs()).groupby(['example_index','feature_id']).agg(
            abs_effect=('abs_effect','mean'),n=('sign','size'))
        if not (by_direction.n==2).all() or len(cand)!=len(examples):
            raise ValueError('Missing candidate or sign pair')
        per_example = by_direction.abs_effect.unstack('feature_id').sort_index()
        if per_example.shape!=(len(examples),5) or not np.isfinite(per_example.to_numpy()).all():
            raise ValueError('Control alignment failed')
        for index,row in enumerate(cand.itertuples()):
            paired.append(dict(module=name,position=pos,feature_id=fid,example_index=row.example_index,
                family=row.family,case=row.case,candidate_abs_effect=abs(row.effect),
                control_mean_abs_effect=float(per_example.iloc[index].mean()),
                abs_effect_advantage=float(abs(row.effect)-per_example.iloc[index].mean())))
    paired = pd.DataFrame(paired)
    family_effects = paired.groupby(['module','position','feature_id','family'],sort=False).agg(
        candidate_mean_abs_effect=('candidate_abs_effect','mean'),control_mean_abs_effect=('control_mean_abs_effect','mean'),
        abs_effect_advantage=('abs_effect_advantage','mean'),n=('example_index','size')).reset_index()
    if not (family_effects.n==4).all():
        raise ValueError('Family not balanced over four cases')
    families = plan['selected_families']
    columns = []
    for name,pos,fid in TARGETS:
        group = family_effects[(family_effects.module==name)&(family_effects.feature_id==fid)].set_index('family').loc[families]
        columns.append(group.abs_effect_advantage.to_numpy())
    bounds = family_intervals(np.stack(columns,axis=1),plan['seed'])
    comparison = []
    for index,(name,pos,fid) in enumerate(TARGETS):
        group = family_effects[(family_effects.module==name)&(family_effects.feature_id==fid)]
        comparison.append(dict(module=name,position=pos,feature_id=fid,n_families=len(group),n_examples=len(examples),
            candidate_mean_abs_effect=float(group.candidate_mean_abs_effect.mean()),
            control_mean_abs_effect=float(group.control_mean_abs_effect.mean()),
            abs_effect_advantage=float(group.abs_effect_advantage.mean()),
            family_ci95_low=float(bounds[0,index]),family_ci95_high=float(bounds[1,index]),
            bonferroni_low=float(bounds[2,index]),bonferroni_high=float(bounds[3,index]),
            confirmed_for_fixed_controls=bool(bounds[2,index]>0),
            estimate_exceeds_planned_minimum_effect=bool(group.abs_effect_advantage.mean()>=plan['minimum_effect_for_power'])))
    detail.to_csv(prefix+'_per_example.csv',index=False)
    paired.to_csv(prefix+'_paired_per_example.csv',index=False)
    family_effects.to_csv(prefix+'_family_effects.csv',index=False)
    pd.DataFrame(comparison).to_csv(prefix+'_comparison.csv',index=False)
    for path,digest in plan['source_hashes'].items():
        if sha256(path)!=digest:
            raise ValueError('Historical source changed during confirmation')
    metadata = dict(plan_sha256=sha256(plan_path),script_sha256=sha256(__file__),versions=versions,
        controls_sha256=sha256(prefix+'_controls.csv'),examples_sha256=sha256(prefix+'_examples.jsonl'),
        **errors,noop_checks=noop_checks,new_candidate_interventions=3*len(examples),
        new_control_interventions=30*len(examples),old_candidate_interventions_repeated=0,
        original_sources_unchanged=True,baseline_margin_mean=float(detail[detail.kind=='candidate'].clean_margin.mean()),
        comparison=comparison,limits=plan['limits'])
    Path(prefix+'_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    text = ('# Fixed-direction, family-disjoint confirmation\n\n'
        f"New families: {plan['n_families']}; new paired examples: {len(examples)}; prior-family and prefix overlaps: 0.\n\n"
        'The original 15 controls and both signs were fixed before new model outputs. Each control matches the candidate hidden-state L2 budget per example. '
        'The primary endpoint averages absolute-effect differences within each four-case family. '
        'Intervals resample whole families 40000 times and apply Bonferroni across the three fixed comparisons.\n\n'
        '## Results\n\n'+pd.DataFrame(comparison).to_csv(index=False)+'\n'
        '## Scope\n\n'+'\n'.join('- '+s for s in plan['limits'])+'\n\n'
        '## Size planning\n\n'+plan['power_caveat']+'\n'+json.dumps(plan['power_plan'],indent=2)+'\n')
    Path(prefix+'_report.md').write_text(text,encoding='utf-8')
    print('\nCONFIRMATION RESULTS\n'+pd.DataFrame(comparison).to_string(index=False),flush=True)
    print('CHECKS '+json.dumps(errors),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--plan-only',action='store_true')
    mode.add_argument('--run',action='store_true')
    parser.add_argument('--seed',type=int,default=12)
    parser.add_argument('--minimum-effect',type=float,default=.15)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--output-prefix',type=Path,default=PROJECT/'circuits/figures/rc_equal_norm_confirmation')
    args = parser.parse_args()
    if args.seed!=12 or args.minimum_effect<=0:
        parser.error('Use seed=12 and a positive planning effect')
    if args.plan_only:
        freeze_plan(args)
    else:
        run_confirmation(args)


if __name__=='__main__':
    main()
