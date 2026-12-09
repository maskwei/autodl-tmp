#!/usr/bin/env python3
"""Stratified estimate-vs-intervention agreement for a concept circuit run.

Reads <run>/interventions/s*.json only (no model). Strata: layer distance to the
L11 concept, |prediction| tertile, source/module type, path length, cross-position.
rho CI = sample-level (cluster) bootstrap; slope = least squares through origin
(actual ~ slope * predicted); relative error = median |pred-actual| / max(|actual|,1e-3).

Usage (from workspace root):
  python SFC-ALTI/scripts/analyze_intervention_strata.py SFC-ALTI/results/circuit/bert_sst2/concept_specific_circuit/concept_eval_v2/interventions
"""
import json,glob,re,random,sys
from scipy.stats import spearmanr
import numpy as np
D={f[-8:-5]:json.load(open(f)) for f in sorted(glob.glob(sys.argv[1]+'/s*.json'))}
def layer_of(nid):
    m=re.search(r'\|L(\d+)\.',nid);return int(m.group(1)) if m else None
rows={'upstream':[],'path':[],'branch':[],'edge':[]}
for s,d in D.items():
    for c,v in d.items():
        for r in v['upstream_features']['rows']:
            rows['upstream'].append(dict(s=s,dist=11-r['source_layer'],src=r['source_type'],p=r['predicted_concept_change'],a=r['concept_patch_minus_clean']))
        for r in v['paths']['rows']:
            rows['path'].append(dict(s=s,dist=11-layer_of(r['source_node_id']),len=r['path_length'],p=r['linear_concept_change'],a=r['concept_patch_minus_clean']))
        for r in v['module_branches']['rows']:
            rows['branch'].append(dict(s=s,dist=11-layer_of(r['node_id']),typ=r['node_type'],p=r['predicted_concept_change'],a=r['concept_patch_minus_clean']))
        for r in v['edges']['rows']:
            rows['edge'].append(dict(s=s,cross=r['cross_position'],typ=r['source_type'],p=r['predicted_concept_change'],a=r['concept_patch_minus_clean']))
def stats(R,B=1000):
    p=np.array([r['p'] for r in R]);a=np.array([r['a'] for r in R])
    def core(p,a):
        rho=spearmanr(p,a).correlation if len(p)>2 else np.nan
        nz=(np.abs(p)>1e-6)&(np.abs(a)>1e-6)
        sign=np.mean(np.sign(p[nz])==np.sign(a[nz])) if nz.any() else np.nan
        slope=(p@a)/(p@p) if (p@p)>0 else np.nan     # actual ≈ slope * predicted (through origin)
        rel=np.median(np.abs(p-a)/np.maximum(np.abs(a),1e-3))
        return rho,sign,slope,rel
    rho,sign,slope,rel=core(p,a)
    samples=sorted({r['s'] for r in R});idx={s:[i for i,r in enumerate(R) if r['s']==s] for s in samples}
    rng=random.Random(0);bs=[]
    for _ in range(B):
        ii=[i for s in (rng.choice(samples) for _ in samples) for i in idx[s]]
        bs.append(core(p[ii],a[ii])[0])
    lo,hi=np.nanpercentile(bs,[2.5,97.5])
    return f"n={len(R):5d} 样本={len(samples)} ρ={rho:.3f} [{lo:.3f},{hi:.3f}] 符号={sign:.3f} 斜率={slope:.2f} 相对误差中位={rel:.2f}"
def tert(R):
    q=np.quantile([abs(r['p']) for r in R],[1/3,2/3])
    return lambda r:'小' if abs(r['p'])<=q[0] else ('中' if abs(r['p'])<=q[1] else '大'),q
for name,keys in [('upstream',['dist','src']),('path',['dist','len_bin']),('branch',['dist','typ']),('edge',['cross'])]:
    R=rows[name]
    for r in R:
        if 'len' in r:r['len_bin']='≤8' if r['len']<=8 else ('9-14' if r['len']<=14 else '≥15')
    print(f'\n=== {name} 总体: {stats(R)}')
    for k in keys:
        for val in sorted({r[k] for r in R},key=str):
            print(f'  {k}={val}: {stats([r for r in R if r[k]==val])}')
    f,q=tert(R)
    for lab in ['小','中','大']:
        print(f'  幅度{lab}(|预测| 三分位 {q[0]:.3g}/{q[1]:.3g}): {stats([r for r in R if f(r)==lab])}')
    if 'dist' in keys:
        for dv in sorted({r['dist'] for r in R}):
            for lab in ['小','中','大']:
                sub=[r for r in R if r['dist']==dv and f(r)==lab]
                if len(sub)>10:print(f'  dist={dv}×幅度{lab}: {stats(sub,300)}')
