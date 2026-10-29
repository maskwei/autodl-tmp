"""CPU-only audit and frozen protocol for all 17 equal-norm SAE targets.

This preparation never runs model forwards. Missing independent data is a
blocking condition, not permission to reuse the 240-sample confirmation set.
No new effect, confidence interval, p value or success count is manufactured.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
EPS = 1e-6
IDENTITY = ['clean_prefix','patch_prefix','clean_answer','patch_answer']


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def holm_adjust(p_values):
    p = np.asarray(p_values,dtype=float)
    if p.ndim!=1 or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError('Holm requires finite p values in [0,1]')
    order = np.argsort(p,kind='stable')
    adjusted = np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]).clip(0,1)
    answer = np.empty(len(p))
    answer[order] = adjusted
    return answer


def analyze_family_differences(values,seed=12,draws=40000):
    """Frozen analysis: whole-family paired bootstrap; one-sided t tests + Holm.

    Input is [family, 17 targets], after averaging four examples and keeping
    the 20 fixed direction IDs and +/- sign pairs together. Intervals are
    pointwise 95%; multiplicity decisions use Holm-adjusted p values.
    """
    values = np.asarray(values,dtype=float)
    if values.ndim!=2 or values.shape[1]!=17 or len(values)<2 or not np.isfinite(values).all():
        raise ValueError('Expected complete finite family x 17 data')
    means = values.mean(axis=0)
    sd = values.std(axis=0,ddof=1)
    raw_p = np.full(17,np.nan)
    regular = sd>1e-12
    statistic = np.full(17,np.nan)
    statistic[regular] = means[regular]/(sd[regular]/np.sqrt(len(values)))
    raw_p[regular] = stats.t.sf(statistic[regular],df=len(values)-1)
    # Never report spurious certainty for deterministic/degenerate positive data.
    raw_p[(~regular)&(means<=0)] = 1.0
    adjusted = holm_adjust(np.where(np.isnan(raw_p),1.0,raw_p))
    rng = np.random.default_rng(seed)
    boot = np.empty((draws,17))
    for begin in range(0,draws,250):
        count = min(250,draws-begin)
        ids = rng.integers(0,len(values),(count,len(values)))
        boot[begin:begin+count] = values[ids].mean(axis=1)
    bounds = np.quantile(boot,[.025,.975],axis=0)
    return dict(mean=means,ci95_low=bounds[0],ci95_high=bounds[1],p_raw=raw_p,p_holm=adjusted,
                success=(adjusted<.05)&(means>0)&np.isfinite(raw_p),family_sd=sd)


def template_family(prefix):
    words = prefix.split()
    if len(words)==6 and words[0]=='The' and words[2] in ('that','who','whom','which') and words[3]=='the':
        return 'across_rc_object_relative'
    # Related relative-pronoun surface substitutions share the same family.
    return 'unreviewed:'+str(len(words))+':'+' '.join(words[:1]+words[2:4])


def collect_history(figures,circuit_examples):
    examples = list(circuit_examples)
    source_paths, inventory = [],[]
    def walk(value):
        if isinstance(value,dict):
            if all(isinstance(value.get(k),str) for k in IDENTITY):
                examples.append({k:value[k] for k in IDENTITY})
            else:
                for entry in value.values():walk(entry)
        elif isinstance(value,list):
            for entry in value:walk(entry)
    for pattern in ['rc_*metadata.json','rc_*design.json','rc_*examples.jsonl']:
        for path in sorted(figures.glob(pattern)):
            source_paths.append(path)
            if path.suffix=='.jsonl':
                for line in path.read_text().splitlines():
                    if line.strip():walk(json.loads(line))
            else:
                walk(json.loads(path.read_text()))
            inventory.append(dict(file=path.name,kind='metadata_or_manifest'))
    for path in sorted(figures.glob('rc_*per_example.csv')):
        source_paths.append(path)
        frame = pd.read_csv(path,usecols=lambda name:name in IDENTITY)
        if set(IDENTITY).issubset(frame):
            records = frame[IDENTITY].drop_duplicates().to_dict('records')
            examples.extend(records)
            inventory.append(dict(file=path.name,kind='effect_records',distinct_identity_rows=len(records)))
        else:
            inventory.append(dict(file=path.name,kind='derived_table_without_text_identity'))
    for pattern in ['rc_*summary.csv','rc_*comparison.csv','rc_*controls.csv','rc_*candidates.csv']:
        source_paths.extend(sorted(figures.glob(pattern)))
    unique = {tuple(e[k] for k in IDENTITY):e for e in examples}
    return list(unique.values()),sorted(set(source_paths)),inventory


def audit_old_confirmation(figures):
    prefix = figures/'rc_equal_norm_confirmation'
    plan_path,meta_path = Path(str(prefix)+'_design.json'),Path(str(prefix)+'_metadata.json')
    plan,meta = json.loads(plan_path.read_text()),json.loads(meta_path.read_text())
    if sha256(plan_path)!=meta['plan_sha256'] or sha256(str(prefix)+'_examples.jsonl')!=meta['examples_sha256']:
        raise ValueError('Historical confirmation manifest changed')
    for path,digest in plan['source_hashes'].items():
        if sha256(path)!=digest:
            raise ValueError('Historical source SHA mismatch: '+path)
    raw = pd.read_csv(str(prefix)+'_per_example.csv')
    reported = pd.read_csv(str(prefix)+'_comparison.csv')
    original = figures/'rc_equal_norm_top3_controls.csv'
    if Path(str(prefix)+'_controls.csv').read_bytes()!=original.read_bytes():
        raise ValueError('Historical frozen controls differ from the pilot')
    if len(raw)!=7920 or not np.allclose(raw.effect,raw.clean_margin-raw.patched_margin,atol=1e-12,rtol=0):
        raise ValueError('Historical effect records are inconsistent')
    if not np.allclose(raw.perturbation_norm,raw.budget_norm,atol=3e-7,rtol=0):
        raise ValueError('Historical norm mismatch')
    values = []
    for target in plan['targets']:
        name,pos,fid = target
        rows = raw[(raw.module==name)&(raw.position==pos)&(raw.candidate_feature_id==fid)]
        cand = rows[rows.kind=='candidate'].sort_values('example_index')
        control = rows[rows.kind=='equal_norm_control']
        plus = control[control.sign==1].pivot(index='example_index',columns='feature_id',values='effect').sort_index()
        minus = control[control.sign==-1].pivot(index='example_index',columns='feature_id',values='effect').sort_index()
        if plus.shape!=minus.shape or plus.shape!=(240,5):
            raise ValueError('Historical +/- alignment mismatch')
        difference = abs(cand.effect.to_numpy())-(abs(plus.to_numpy())+abs(minus.to_numpy())).mean(axis=1)/2
        means = pd.DataFrame(dict(family=cand.family.to_numpy(),difference=difference)).groupby('family').difference.mean()
        vector = means.reindex(plan['selected_families']).to_numpy()
        row = reported[(reported.module==name)&(reported.feature_id==fid)].iloc[0]
        if not np.isclose(vector.mean(),row.abs_effect_advantage,atol=1e-12,rtol=0):
            raise ValueError('Historical confirmation mean mismatch')
        values.append(vector)
    matrix = np.stack(values,axis=1)
    rng = np.random.default_rng(12)
    ids = rng.integers(0,len(matrix),(40000,len(matrix)))
    boot = np.array([matrix[index].mean(axis=0) for index in ids])
    bounds = np.quantile(boot,[.025,.975,.025/3,1-.025/3],axis=0)
    for i,target in enumerate(plan['targets']):
        row = reported[(reported.module==target[0])&(reported.feature_id==target[2])].iloc[0]
        if not np.allclose(bounds[:,i],[row.family_ci95_low,row.family_ci95_high,row.bonferroni_low,row.bonferroni_high],atol=1e-12,rtol=0):
            raise ValueError('Historical confirmation CI mismatch')
    return dict(status='PASS',n_families=60,n_examples=240,n_effect_rows=7920,
        paired_means_and_40000_bootstrap_intervals_recomputed=True,
        signs_preserved=True,controls_byte_identical=True,noop_max_error=meta['noop_max_error'],
        scope='Fixed 15 directions and existing vocabulary/template; not template-held-out validation')


def prepare(args):
    out = args.output_dir
    if (out/'protocol.json').exists() or (out/'controls.csv').exists():
        raise FileExistsError('Frozen all17 preparation exists; use --show; do not overwrite it')
    # Lazy imports: no model loader or CUDA call is made in this preparation.
    import torch
    from dictionary_learning import AutoEncoder
    from transformers import AutoTokenizer
    from validate_rc_features import select_candidates
    from confirm_rc_equal_norm_controls import family_maps,family_key,valid_example,read_jsonl
    torch.set_num_threads(4)
    figures = PROJECT/'circuits/figures'
    candidate_path,excluded_path = figures/'rc_top20_candidates.csv',figures/'rc_sfc_candidates.csv'
    circuit_path = figures/'pythia-70m-deduped_rc_train_n100_aggnone_node0.1.pt'
    targets = select_candidates(candidate_path,20,2,5)
    excluded = pd.read_csv(excluded_path)
    if len(targets)!=17 or len(excluded)!=38:
        raise ValueError('Expected original 17 targets and 38 discovered feature nodes')
    old_metadata = json.loads((figures/'rc_feature_patching_layers2_5_metadata.json').read_text())
    if targets.candidate_rank.tolist()!=old_metadata['selected_candidate_ranks']:
        raise ValueError('Original ranks changed')
    if sha256(candidate_path)!=old_metadata['candidates_sha256']:
        raise ValueError('Original Top-20 changed')
    circuit = torch.load(circuit_path,map_location='cpu',weights_only=False)
    if sha256(circuit_path)!=old_metadata['circuit_sha256']:
        raise ValueError('Circuit SHA changed')
    for row in targets.itertuples():
        value = circuit['nodes'][row.module].act[row.position,row.feature_id]
        if not np.isclose(float(value),row.sfc_effect,atol=1e-6,rtol=0):
            raise ValueError('Target identity or SFC score mismatch')
    discovery = [{key:e[key] for key in IDENTITY} for e in circuit['examples']]
    del circuit
    print('Auditing historical 3-target confirmation...',flush=True)
    historical_audit = audit_old_confirmation(figures)
    history,history_paths,inventory = collect_history(figures,discovery)
    train_path,test_path = PROJECT/'data/rc_train.json',PROJECT/'data/rc_test.json'
    train,test = read_jsonl(train_path),read_jsonl(test_path)
    maps = family_maps(train+test)
    used_families = {family_key(e,maps) for e in history}
    used_prefixes = {e[key] for e in history for key in IDENTITY[:2]}
    used_pairs = {tuple(sorted((e['clean_prefix'],e['patch_prefix']))) for e in history}
    used_templates = {template_family(e['clean_prefix']) for e in history}
    tokenizer = AutoTokenizer.from_pretrained('EleutherAI/pythia-70m-deduped',local_files_only=True)
    length_cache = {}
    def length(text):
        if text not in length_cache:length_cache[text]=len(tokenizer(text).input_ids)
        return length_cache[text]
    family_records = {}
    reasons = {}
    new_valid_rows,new_template_rows = 0,0
    for e in test:
        family = family_key(e,maps)
        if family in used_families:continue
        record = family_records.setdefault(family,dict(family=family,source_rows=0,token_compatible_rows=0,
            fully_compatible_rows=0,compatible_cases=set(),length_pairs=set()))
        record['source_rows']+=1
        lengths = (length(e['clean_prefix']),length(e['patch_prefix']))
        record['length_pairs'].add(lengths)
        if lengths!=(6,6):
            label=f'prefix_lengths_{lengths[0]}_{lengths[1]}'
            reasons[label]=reasons.get(label,0)+1
            continue
        record['token_compatible_rows']+=1
        if not valid_example(e,tokenizer,6):
            reasons['answer_or_tokenization_mismatch']=reasons.get('answer_or_tokenization_mismatch',0)+1
            continue
        if {e[k] for k in IDENTITY[:2]}&used_prefixes or tuple(sorted((e['clean_prefix'],e['patch_prefix']))) in used_pairs:
            raise ValueError('Family-disjoint row has prior-text or reversed-pair overlap')
        record['fully_compatible_rows']+=1
        record['compatible_cases'].add(e['case'])
        new_valid_rows+=1
        if template_family(e['clean_prefix']) not in used_templates:new_template_rows+=1
    family_table = []
    for record in family_records.values():
        record['compatible_cases']=' | '.join(sorted(record['compatible_cases']))
        record['length_pairs']=' | '.join(f'{a}/{b}' for a,b in sorted(record['length_pairs']))
        family_table.append(record)
    valid_families = sum(record['fully_compatible_rows']>0 for record in family_table)
    all_families = {family_key(e,maps) for e in test}
    audit = dict(status='BLOCKED_DATA',total_source_families=len(all_families),
        used_family_count=len(used_families),remaining_family_count=len(family_records),
        remaining_raw_rows=sum(row['source_rows'] for row in family_table),
        compatible_new_rows=new_valid_rows,compatible_new_families=valid_families,
        template_disjoint_compatible_rows=new_template_rows,used_template_families=sorted(used_templates),
        source_template_families=sorted({template_family(e['clean_prefix']) for e in test}),
        rejection_counts=reasons,historical_distinct_identity_rows=len(history),
        blockers=['No remaining RC pair meets the original 6-token intervention layout.',
                  'The available RC source reuses the same structural template family as history; it cannot establish template-held-out confirmation.'],
        alternative_sources='simple/within_rc/nounpp are different tasks and position layouts; they were not silently substituted for RC confirmation')
    if new_valid_rows:
        raise RuntimeError('Availability changed: stop for a new data-freeze audit rather than silently execute a stale zero-data protocol')
    print('Data audit: '+json.dumps(audit),flush=True)

    # Draw only decoder IDs/norms on CPU; feature or output effects never enter selection.
    old_controls_path = figures/'rc_equal_norm_confirmation_controls.csv'
    previous = pd.read_csv(old_controls_path)
    rng = np.random.default_rng(args.seed)
    controls,sae_paths,used = [],{},{}
    for name in targets.module.drop_duplicates():
        checkpoint = PROJECT/('dictionaries/pythia-70m-deduped/'+name.replace('_','_out_layer')+'/10_32768/ae.pt')
        sae_paths[name]=checkpoint
        dictionary = AutoEncoder.from_pretrained(str(checkpoint),dtype=torch.float32,device='cpu')
        norms = dictionary.decoder.weight.detach().norm(dim=0).cpu().numpy()
        if not np.isfinite(norms).all():raise ValueError('Nonfinite decoder norms')
        banned = set(excluded.loc[excluded.module==name,'feature_id'].astype(int))
        for row in targets[targets.module==name].itertuples():
            group_key=(name,int(row.position))
            used.setdefault(group_key,set())
            fixed = previous[(previous.module==name)&(previous.position==row.position)&(previous.candidate_feature_id==row.feature_id)]
            fixed_ids = fixed.control_feature_id.astype(int).tolist()
            if len(fixed_ids) not in (0,5) or len(set(fixed_ids))!=len(fixed_ids):
                raise ValueError('Unexpected historical fixed control count')
            if set(fixed_ids)&banned or set(fixed_ids)&used[group_key]:
                raise ValueError('Historical control conflicts with exclusion/uniqueness')
            available = [i for i,norm in enumerate(norms) if norm>EPS and i not in banned
                         and i not in used[group_key] and i not in fixed_ids]
            sampled = sorted(rng.choice(available,20-len(fixed_ids),replace=False).tolist())
            for index,fid in enumerate(fixed_ids+sampled):
                controls.append(dict(candidate_rank=int(row.candidate_rank),module=name,layer=int(row.layer),
                    position=int(row.position),candidate_feature_id=int(row.feature_id),control_index=index,
                    control_feature_id=int(fid),decoder_norm=float(norms[fid]),
                    preserved_old_direction=bool(index<len(fixed_ids)),
                    selection='previous_calibration_conditioned_draw' if index<len(fixed_ids) else 'uniform_non_candidate_decoder_draw'))
            used[group_key].update(fixed_ids+sampled)
        del dictionary
    control_frame = pd.DataFrame(controls).sort_values(['candidate_rank','control_index'])
    if len(control_frame)!=340 or not control_frame.groupby('candidate_rank').size().eq(20).all():
        raise ValueError('Expected 17 x 20 directions')
    if int(control_frame.preserved_old_direction.sum())!=15:
        raise ValueError('Expected preservation of all original 15 directions')
    candidate_order = targets.candidate_rank.tolist()
    # Freeze actual algorithm order explicitly: module first-occurrence then original rank.
    source_paths = sorted(set(history_paths+[candidate_path,excluded_path,circuit_path,train_path,test_path,
        old_controls_path,PROJECT/'scripts/confirm_rc_equal_norm_controls.py',
        PROJECT/'scripts/validate_rc_features.py',PROJECT/'scripts/validate_rc_equal_norm_controls.py',
        PROJECT/'scripts/validate_rc_matched_controls.py',PROJECT/'data_loading_utils.py',
        PROJECT/'dictionary_loading_utils.py']+list(sae_paths.values())))
    source_hashes = {str(path):sha256(path) for path in source_paths}
    out.mkdir(parents=True,exist_ok=True)
    targets.to_csv(out/'targets.csv',index=False)
    excluded.to_csv(out/'excluded_38_candidates.csv',index=False)
    control_frame.to_csv(out/'controls.csv',index=False)
    pd.DataFrame(family_table).sort_values('family').to_csv(out/'remaining_family_audit.csv',index=False)
    (out/'historical_confirmation_audit.json').write_text(json.dumps(historical_audit,indent=2),encoding='utf-8')
    (out/'data_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    (out/'history_inventory.json').write_text(json.dumps(inventory,indent=2),encoding='utf-8')
    protocol = dict(status='BLOCKED_DATA',hypothesis='All 17 prespecified SFC directions exceed fixed random noncandidate SAE directions in mean absolute margin effect under equal hidden-state L2 budgets.',
        seed=args.seed,candidate_order=candidate_order,targets=targets.to_dict('records'),n_controls_per_target=20,signs=[-1,1],
        target_list_sha256=sha256(out/'targets.csv'),controls_sha256=sha256(out/'controls.csv'),
        excluded_candidates_sha256=sha256(out/'excluded_38_candidates.csv'),source_sha256=source_hashes,script_sha256=sha256(__file__),
        sample_manifest_frozen=False,execution_ready=False,
        data_rule='Exclude all historical input prefixes, reversed pairs, complete lexical families and related structural template families; require the original 6-token layout and four balanced number conditions per family.',
        requested_family_target=100,minimum_family_count=80,
        sample_size_caveat='Operational fixed family target, not a claim of 80% power for all 17 untested direction sets.',
        primary='family mean over four conditions of abs(candidate effect) minus average over 20 fixed directions of mean +/- absolute effects',
        signed_effect='clean margin minus intervened margin; margin = clean-answer logit minus patch-answer logit',
        candidate_intervention='h_prime = h + (z_patch - z_clean) * decoder_candidate',
        control_intervention='h_prime = h +/- abs(z_patch_candidate-z_clean_candidate) * norm(decoder_candidate) * unit(decoder_control)',
        hooks='Reuse confirm_rc_equal_norm_controls.py: same Submodule output, tuple handling, one token position, original residual preserved; no whole-module replacement.',
        forward_cache='Load model once; capture all target-group clean/patch feature vectors once per batch; reuse decoder directions and candidate deltas for all 40 signed control patches.',
        statistics=dict(unit='complete lexical family; four number conditions together',
            primary_test='one-sided paired family-level one-sample t test of mean difference > 0',
            p_value_correction='Holm across all 17 prespecified targets at familywise alpha 0.05',
            ci='40000 whole-family paired bootstrap draws; 95% pointwise intervals, not Holm-adjusted intervals',
            success='positive mean difference and finite Holm-adjusted p < 0.05; retain all targets',
            degenerate_variance='Nonpositive constant differences give p=1; positive zero-variance differences are undefined, enter Holm conservatively as 1 and are not declared successful',
            assumptions='Families are exchangeable/approximately independent conditional on fixed vocabulary/templates; within-family variants are never treated as independent observations',
            between_direction_variation='For each target report the 20 direction-level mean absolute effects, SD, median, IQR, min/max; do not replace unusually strong controls',
            direction_inference='Primary conclusions conditional on the fixed 20 IDs. For the first three targets, five IDs were selected by the old calibration rule and 15 are new uniform draws; no homogeneous random-direction-population claim.',
            secondary_sensitivity='Optional crossed family x direction resampling preserving sign pairs; explicitly secondary and not used to override the primary Holm decision'),
        required_reports=['signed candidate mean','absolute candidate mean','margin-decrease fraction','mean absolute control effect',
            'paired difference','95% family CI','raw and Holm p','success count among 17','between-direction variation',
            'No-op error','norm-matching error','all failed and inactive candidates retained'],
        planned_figure='All 17 in original candidate order: candidate vs control means, plus paired difference with family CI and Holm p labels; direction spread distinguished from CI.',
        model_smoke_test='Only after independent sample manifest passes audit; use designated historical/program-test inputs, not confirmation outputs to select data or directions.',
        no_new_gpu_forwards=True,no_new_effects_evaluated=True,
        known_limit='Only protocol parameters/directions are frozen. A complete executable confirmation protocol requires a new audited dataset manifest; do not claim the present blocked preparation is ready.')
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    result_status = targets[['candidate_rank','module','layer','position','feature_id']].copy()
    result_status['frozen_control_count']=20
    result_status['n_new_examples']=0
    result_status['status']='BLOCKED_NO_NEW_DATA'
    for field in ['candidate_mean_signed_effect','candidate_mean_abs_effect','candidate_decrease_fraction',
                  'control_mean_abs_effect','abs_effect_advantage','ci95_low','ci95_high','p_raw','p_holm',
                  'control_between_direction_sd','success']:
        result_status[field]=None
    result_status.to_csv(out/'all17_status.csv',index=False)
    summary = dict(status='BLOCKED_DATA',n_targets=17,n_frozen_directions=340,n_preserved_directions=15,
        tested_targets=0,success_count=None,new_model_forwards=0,new_interventions=0,
        noop_max_error=None,norm_max_absolute_error=None,norm_max_relative_error=None,
        new_confirmatory_effect_comparison_figure_created=False,original_sources_unchanged=True)
    (out/'run_status.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    create_audit_figure(audit,out)
    for path,digest in source_hashes.items():
        if sha256(path)!=digest:raise ValueError('Historical file changed during preparation: '+path)
    report = ('# All-17 equal-norm experiment: blocked before GPU execution\n\n'
        'The original 17 targets and ranks, 340 directions, signs, endpoint and statistical code are frozen. '
        'All 15 previously fixed direction IDs are retained. New random IDs were selected from decoder identity/norm information only; no output effects entered selection.\n\n'
        '## Data gate\n\n'+json.dumps(audit,indent=2)+'\n\n'
        '## Full target status\n\n'+result_status.to_csv(index=False)+'\n'
        'No new effects or p values exist. The success count is undefined, not zero failures. '
        'The requested candidate-versus-direction effect comparison plot cannot be produced without new data. '
        'data_availability.png is an audit plot, not an effect plot.\n\n'
        '## Frozen analysis\n\n'
        'Paired differences are averaged within complete four-condition families. '
        'Use family-level one-sided t tests, Holm adjustment across 17, and 40000 whole-family bootstrap draws for pointwise CIs. '
        'These tests assume approximately independent/exchangeable families conditional on the fixed task vocabulary and template selection. '
        'Primary inference conditions on fixed directions; direction-to-direction spread is a descriptive report, not an independent-sample count multiplier.\n\n'
        '## Required next input\n\n'
        'A genuinely new, provenance-recorded test dataset meeting text, reversed-pair, family, structural-template, position-layout and sample-size gates. '
        'Do not relabel old 240-sample data or substitute another task without changing and documenting the protocol. '
        'The data manifest is not frozen; GPU smoke/full execution remain disabled.\n')
    (out/'report.md').write_text(report,encoding='utf-8')
    manifest = {str(path.relative_to(out)):sha256(path) for path in out.iterdir()
                if path.is_file() and path.name not in ['sha256_manifest.json','prepare.log']}
    (out/'sha256_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Frozen 17 targets / 340 directions / 15 preserved historical directions.',flush=True)
    print('BLOCKED_DATA: 0 eligible independent RC pairs. GPU smoke/full execution skipped.',flush=True)
    print(result_status[['candidate_rank','module','position','feature_id','frozen_control_count','status']].to_string(index=False))


def create_audit_figure(audit,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.5))
    labels=['All source families','Previously used families','Remaining families','Eligible new families']
    values=[audit['total_source_families'],audit['used_family_count'],audit['remaining_family_count'],audit['compatible_new_families']]
    bars=ax.barh(labels,values,color=['#64748b','#94a3b8','#d97706','#0f766e'])
    ax.invert_yaxis()
    for bar,value in zip(bars,values):ax.text(value+3,bar.get_y()+bar.get_height()/2,str(value),va='center')
    ax.set_xlim(0,max(values)*1.15)
    ax.set_xlabel('Number of lexical families')
    ax.set_title('Independent-data audit: all-17 execution is blocked')
    for name in ['top','right']:ax.spines[name].set_visible(False)
    fig.text(.02,.02,'Eligibility requires 6-token clean/patch prefixes. No new output effects were evaluated.',fontsize=9)
    fig.tight_layout(rect=[0,.07,1,1])
    fig.savefig(out/'data_availability.png',dpi=180)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--show',action='store_true')
    parser.add_argument('--seed',type=int,default=12)
    parser.add_argument('--output-dir',type=Path,default=PROJECT/'results/rc_equal_norm_all17')
    args=parser.parse_args()
    if args.seed!=12 or args.prepare==args.show:parser.error('Use seed=12 and exactly one of --prepare or --show')
    if args.show:
        print((args.output_dir/'data_audit.json').read_text())
        print(pd.read_csv(args.output_dir/'all17_status.csv').to_string(index=False))
    else:
        prepare(args)


if __name__=='__main__':main()
