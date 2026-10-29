"""Describe RC feature semantics from existing records; no model inference.

Author annotations are hypotheses. This post-hoc analysis measures paired
subject-number sensitivity and direction of effects on the supplied answer
pairs. It does not establish full feature semantics or isolate distractor
effects: different examples may have different relative verbs and answers.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
EPS = 1e-6


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def orient_pair(case, clean_feature, patch_feature, effect):
    """Orient activations and margin changes by grammatical number, not clean/patch."""
    main, distractor = case.split('_')
    if main not in ('singular', 'plural') or distractor not in ('singular', 'plural'):
        raise ValueError(f'Unexpected grammatical case: {case}')
    clean_plural = main == 'plural'
    plural = clean_feature if clean_plural else patch_feature
    singular = patch_feature if clean_plural else clean_feature
    # effect = clean correct-answer margin - intervened correct-answer margin.
    # Convert to the intervention-induced change in plural-minus-singular margin.
    plural_margin_change = -effect if clean_plural else effect
    applied_delta = patch_feature-clean_feature
    alignment = np.sign(applied_delta)*plural_margin_change if abs(applied_delta)>EPS else 0.0
    return plural, singular, distractor, plural_margin_change, alignment


def summarize(group):
    difference = group.plural_minus_singular.to_numpy()
    changed = abs(group.applied_feature_delta.to_numpy())>EPS
    alignment = group.plural_margin_alignment.to_numpy()
    return dict(n_pairs=len(group), n_families=group.family.nunique(),
        mean_plural_activation=float(group.plural_activation.mean()),
        mean_singular_activation=float(group.singular_activation.mean()),
        mean_plural_minus_singular=float(difference.mean()),
        plural_preference_fraction=float((difference>EPS).mean()),
        singular_preference_fraction=float((difference< -EPS).mean()),
        tied_fraction=float((abs(difference)<=EPS).mean()),
        plural_active_fraction=float((group.plural_activation>EPS).mean()),
        singular_active_fraction=float((group.singular_activation>EPS).mean()),
        n_nonzero_feature_changes=int(changed.sum()),
        mean_plural_margin_alignment=float(alignment.mean()),
        positive_alignment_fraction_when_changed=float((alignment[changed]>EPS).mean()) if changed.any() else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-prefix', type=Path, default=PROJECT/'circuits/figures/rc_equal_norm_confirmation')
    parser.add_argument('--annotations', type=Path, default=PROJECT/'annotations/pythia-70m-deduped.jsonl')
    parser.add_argument('--output-prefix', type=Path, default=PROJECT/'circuits/figures/rc_feature_semantics')
    parser.add_argument('--top-contexts', type=int, default=10)
    parser.add_argument('--show', action='store_true', help='Read previously saved summaries only')
    args = parser.parse_args()
    prefix = str(args.output_prefix)
    if args.show:
        for suffix in ['_annotations.csv', '_summary.csv', '_by_distractor.csv']:
            print('\n'+suffix+'\n'+pd.read_csv(prefix+suffix).to_string(index=False))
        return
    if args.top_contexts<1:
        parser.error('--top-contexts must be positive')
    suffixes = ['_annotations.csv', '_paired_activations.csv', '_summary.csv',
                '_by_distractor.csv', '_by_answer.csv', '_top_contexts.csv', '_metadata.json']
    if any(Path(prefix+suffix).exists() for suffix in suffixes):
        raise FileExistsError('Semantic outputs already exist; use --show to inspect them')
    source_paths = [Path(str(args.source_prefix)+suffix) for suffix in
        ['_design.json', '_metadata.json', '_examples.jsonl', '_per_example.csv', '_comparison.csv']]
    source_paths.append(args.annotations)
    hashes = {str(path):sha256(path) for path in source_paths}
    plan = json.loads(source_paths[0].read_text())
    meta = json.loads(source_paths[1].read_text())
    if hashes[str(source_paths[0])]!=meta['plan_sha256'] or hashes[str(source_paths[2])]!=meta['examples_sha256']:
        raise ValueError('Source plan or example manifest changed')
    examples = {e['example_index']:e for e in
        [json.loads(line) for line in source_paths[2].read_text().splitlines() if line.strip()]}
    raw = pd.read_csv(source_paths[3])
    candidate = raw[raw.kind=='candidate'].copy()
    comparison = pd.read_csv(source_paths[4])
    official = [json.loads(line) for line in args.annotations.read_text(encoding='utf-8').splitlines() if line.strip()]
    annotations = []
    for name,pos,fid in plan['targets']:
        matched = [r for r in official if r.get('Name')==f'{name}/{fid}']
        descriptions = sorted({r.get('Annotation','') for r in matched if r.get('Annotation')})
        notes = sorted({r.get('Notes','') for r in matched if r.get('Notes')})
        annotations.append(dict(module=name,position=pos,feature_id=fid,
            author_annotation=' | '.join(descriptions) if descriptions else 'not available',
            author_notes=' | '.join(notes), annotation_found=bool(descriptions)))
        group = candidate[(candidate.module==name)&(candidate.position==pos)&(candidate.feature_id==fid)]
        if len(group)!=plan['n_examples'] or group.example_index.nunique()!=len(group):
            raise ValueError('Missing or duplicate candidate records')
        result = comparison[(comparison.module==name)&(comparison.position==pos)&(comparison.feature_id==fid)]
        if len(result)!=1 or not np.isclose(group.effect.abs().mean(),result.iloc[0].candidate_mean_abs_effect,atol=1e-12,rtol=0):
            raise ValueError('Candidate records do not match the confirmation summary')
    identities = ['clean_prefix','patch_prefix','clean_answer','patch_answer','family','case']
    paired, contexts = [], []
    for row in candidate.itertuples():
        e = examples[row.example_index]
        if any(getattr(row,key)!=e[key] for key in identities):
            raise ValueError('Candidate identity or grammatical label mismatch')
        if not np.isclose(row.effect,row.clean_margin-row.patched_margin,atol=1e-12,rtol=0):
            raise ValueError('Unexpected output effect definition')
        if not np.isfinite([row.clean_feature,row.patch_feature,row.effect]).all():
            raise ValueError('Nonfinite feature or effect')
        plural,singular,distractor,margin_change,alignment = orient_pair(
            e['case'],row.clean_feature,row.patch_feature,row.effect)
        clean_plural = e['case'].startswith('plural')
        plural_answer = e['clean_answer'] if clean_plural else e['patch_answer']
        singular_answer = e['patch_answer'] if clean_plural else e['clean_answer']
        base = dict(module=row.module,position=int(row.position),feature_id=int(row.feature_id),
                    example_index=int(row.example_index),family=e['family'])
        paired.append(dict(base,case=e['case'],distractor_number=distractor,
            clean_prefix=e['clean_prefix'],patch_prefix=e['patch_prefix'],
            plural_activation=float(plural),singular_activation=float(singular),
            plural_minus_singular=float(plural-singular),
            applied_feature_delta=float(row.patch_feature-row.clean_feature),
            plural_answer=plural_answer,singular_answer=singular_answer,
            answer_pair=f'{plural_answer.strip()} / {singular_answer.strip()}',
            candidate_effect=float(row.effect),plural_margin_change=float(margin_change),
            plural_margin_alignment=float(alignment)))
        for context_text,activation,number,side in [
            (e['clean_prefix'],row.clean_feature,'plural' if clean_plural else 'singular','clean'),
            (e['patch_prefix'],row.patch_feature,'singular' if clean_plural else 'plural','patch')]:
            contexts.append(dict(base,prefix=context_text,activation=float(activation),main_subject_number=number,
                distractor_number=distractor,side=side,word_at_position=context_text.split()[row.position]))
    paired = pd.DataFrame(paired)
    annotations = pd.DataFrame(annotations)
    summary = []
    for (name,pos,fid),group in paired.groupby(['module','position','feature_id'],sort=False):
        label = annotations[(annotations.module==name)&(annotations.feature_id==fid)].iloc[0]
        summary.append(dict(module=name,position=pos,feature_id=fid,
            author_annotation=label.author_annotation,**summarize(group)))
    stratified = {}
    for field,suffix in [('distractor_number','_by_distractor.csv'),('answer_pair','_by_answer.csv')]:
        rows = []
        for (name,pos,fid,value),group in paired.groupby(['module','position','feature_id',field],sort=False):
            rows.append(dict(module=name,position=pos,feature_id=fid,**{field:value},**summarize(group)))
        stratified[suffix] = pd.DataFrame(rows)
    top = (pd.DataFrame(contexts).sort_values('activation',ascending=False,kind='stable')
        .drop_duplicates(['module','position','feature_id','prefix'])
        .groupby(['module','position','feature_id'],sort=False).head(args.top_contexts))
    args.output_prefix.parent.mkdir(parents=True,exist_ok=True)
    annotations.to_csv(prefix+'_annotations.csv',index=False)
    paired.to_csv(prefix+'_paired_activations.csv',index=False)
    pd.DataFrame(summary).to_csv(prefix+'_summary.csv',index=False)
    top.to_csv(prefix+'_top_contexts.csv',index=False)
    for suffix,frame in stratified.items():
        frame.to_csv(prefix+suffix,index=False)
    for path,digest in hashes.items():
        if sha256(path)!=digest:
            raise ValueError('Source changed while reading')
    metadata = dict(script_sha256=sha256(__file__),source_hashes=hashes,
        analysis_status='post-hoc descriptive semantic inspection; not a new independent validation',
        model_inference_runs=0,interventions_recomputed=0,source_candidate_rows=len(candidate),
        n_families=plan['n_families'],n_pairs_per_feature=plan['n_examples'],epsilon=EPS,
        paired_difference='activation in plural-main-subject input minus activation in its singular counterpart; all other input words identical within pair',
        alignment='sign(applied feature delta) times the induced change in plural-answer minus singular-answer logit margin',
        limits=['Author annotations are external hypotheses, not labels established by this analysis.',
            'Activation preference on RC pairs is insufficient to establish complete feature semantics.',
            'Distractor strata are descriptive; relative verbs and answer choices vary across examples, so they do not isolate a causal distractor-number effect.',
            'Feature edits follow a decoder direction and need not leave all other re-encoded features unchanged.'])
    Path(prefix+'_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print('AUTHOR ANNOTATIONS\n'+annotations.to_string(index=False))
    print('\nPAIRED SUBJECT-NUMBER ACTIVATIONS\n'+pd.DataFrame(summary).to_string(index=False))
    print('\nSaved '+prefix+'_*; no new model inference or interventions')


if __name__=='__main__':
    main()
