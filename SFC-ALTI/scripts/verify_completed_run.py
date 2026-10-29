#!/usr/bin/env python3
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sfc_alti.config import setup_environment
setup_environment()
from sfc_alti.pipeline import Experiment
from sfc_alti.io_utils import ROOT,write_json
from unittest.mock import patch
import yaml

def main():
    config=yaml.safe_load((ROOT/'configs/smoke.yaml').read_text())
    experiment=Experiment(config);experiment.prepare()
    paths=list((experiment.run_dir/'attributions').rglob('*.json'))+list((experiment.run_dir/'evaluation').rglob('*.json'))
    paths+=list((ROOT/'checkpoints').rglob('best.pt'))
    if not paths or not (experiment.run_dir/'comp_suff_summary_test.json').exists():
        raise AssertionError('A completed compatible run is required before cache verification')
    before={str(p):p.stat().st_mtime_ns for p in paths}
    def fail(*args,**kwargs):raise AssertionError('Completed scientific stage was unexpectedly recomputed')
    with patch('sfc_alti.train_sae.StandardTrainer',side_effect=fail),\
         patch('sfc_alti.causal_feature_selection.discover_features',side_effect=fail),\
         patch('sfc_alti.causal_feature_selection.validate_candidates',side_effect=fail),\
         patch('sfc_alti.compute_attributions.compute_sample',side_effect=fail),\
         patch('sfc_alti.evaluate_comp_suff.evaluate_sample',side_effect=fail):
        experiment.run()
    after={str(p):p.stat().st_mtime_ns for p in paths}
    assert before==after,'Existing scientific artifacts were overwritten'
    result={'passed':True,'run_dir':str(experiment.run_dir),'artifacts_mtime_unchanged':len(paths),
            'training_discovery_ablation_attribution_evaluation_recomputed':False}
    write_json(ROOT/'logs/cache_validation.json',result)
    print(result)
if __name__=='__main__':main()
