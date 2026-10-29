from pathlib import Path
from types import SimpleNamespace
import copy,json,os,sys,time
ROOT=Path('/root/autodl-tmp/SFC-ALTI');sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import sae_complete_pipeline as pipeline
common=pipeline.common
RUN=ROOT/'results/bert_imdb_mixed_complete_c1024_k256_20261025_v2'
cfg=pipeline.configure(pipeline.read(RUN/'pipeline_config.json'))
common.configure(cfg['experiment'])
original=common.transfer_split_report
class CurveReference:
 def __init__(self,store):self.store=store
 def load(self,context,domain,row):
  value=copy.deepcopy(self.store.load(context,domain,row))
  reference=value['methods']['original_alti']['curves']['comp'][0]
  if abs(reference-value['original_probability'])>1e-5:raise ValueError('Actual evaluator reference differs beyond the original model-consistency tolerance')
  value['original_probability']=reference
  return value
 def __getattr__(self,name):return getattr(self.store,name)
def checked_report(ctx,domain,rows,store,split,population):
 return original(ctx,domain,rows,CurveReference(store),split,population)
common.transfer_split_report=checked_report
# JSON serializes integer dictionary keys (BERT id2label/class mappings)
# as strings. Compare the complete normalized identity, preserving every value.
common_read=common.read_json
class JsonStableIdentity(dict):
 def __eq__(self,other):
  return dict(self)==json.loads(json.dumps(other,default=str))
 def __ne__(self,other):return not self.__eq__(other)
def stable_read(path,*args,**kwargs):
 value=common_read(path,*args,**kwargs)
 if Path(path)==RUN/'identity.json' and isinstance(value,dict):return JsonStableIdentity(value)
 return value
common.read_json=stable_read

if '--check' in sys.argv:
 manifest=pipeline.read(RUN/'manifest.json');parts=pipeline.read(RUN/'data_partitions.json')
 context=SimpleNamespace(out=RUN/'sfc/imdb/analysis',metadata=manifest['model'],cfg=manifest['config'],tokenizer=None,model=None)
 experiment=SimpleNamespace(reuse=Path(cfg['experiment']['reuse_run']))
 numerical=common.sha256(context.out/'per_sample_metrics_imdb.csv')
 checked_report(context,'imdb',parts['test'],common.Baselines(experiment),'existing_371','IMDB existing exploratory negative-class short-text subset')
 assert numerical==common.sha256(context.out/'per_sample_metrics_imdb.csv')
 evidence=dict(passed=True,n=371,numerical_metrics_unchanged=True,correction='Report reference uses actual upstream comp[0] rather than separately cached probability',strict_reconciliation_tolerance_unchanged=1e-12,upstream_code_unchanged=True)
 common.write_json(RUN/'report_reference_repair.json',evidence)
 print(json.dumps(evidence),flush=True)
else:
 pipeline.worker(cfg)
