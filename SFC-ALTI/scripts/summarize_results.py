#!/usr/bin/env python3
import argparse
from pathlib import Path
import time
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sfc_alti.config import setup_environment
setup_environment()
from sfc_alti.io_utils import ROOT,read_json,write_json
from sfc_alti.plotting import export_summary

def main():
    parser=argparse.ArgumentParser(description='Export comparisons, SAE quality and ranking/timing tables without model inference')
    parser.add_argument('--run-dir',required=True,type=Path)
    parser.add_argument('--role',choices=['validation','test'],default='test')
    args=parser.parse_args()
    run=args.run_dir.resolve()
    if not run.is_relative_to(ROOT/'results'):raise ValueError('run-dir must lie under project results')
    out=run/'reports'/('report-'+str(time.time_ns()))
    summary=read_json(run/f'comp_suff_summary_{args.role}.json')
    table=export_summary(summary,out)
    import pandas as pd
    quality=run/'sae_quality.json'
    if quality.exists():pd.json_normalize(read_json(quality)).to_csv(out/'sae_quality.csv',index=False)
    records=[read_json(p) for p in (run/'attributions'/args.role).glob('*.json')]
    rows=[]
    for record in records:
        for method,result in record['methods'].items():
            rows.append({'sample_id':record['sample_id'],'method':method,
                **{k:result.get(k) for k in ['runtime_seconds','ranking_changed','spearman_vs_original',
                   'top_k_jaccard_vs_original','positive_proportional_scaling_only','fallback']}})
    pd.DataFrame(rows).to_csv(out/'ranking_and_timing.csv',index=False)
    write_json(out/'report_metadata.json',{'source_run':str(run),'role':args.role,'fixture_only':summary['fixture_only'],
                                         'source_summary':str(run/f'comp_suff_summary_{args.role}.json')})
    print(table.to_string(index=False));print('Report:',out)
if __name__=='__main__':main()
