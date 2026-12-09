from pathlib import Path
import sys,json
root=Path('/root/autodl-tmp/SFC-ALTI');sys.path.insert(0,str(root))
from sfc_alti.config import setup_environment
setup_environment()
from sfc_alti.io_utils import read_json
from sfc_alti.model_loader import load_model
from sfc_alti.mixed_sae_data import prepare_partitions
manifest=read_json(root/'results/bert_sst2/manifest.json');cfg=dict(manifest['config']);cfg['revision']=manifest['model']['resolved_revision']
model,tokenizer,metadata=load_model(cfg)
assert metadata['model_fingerprint']==manifest['model']['model_fingerprint']
prepare_partitions(root,root/'results/bert_sst2_mixed_sst2_imdb_yelp',tokenizer,cfg,root/'results/bert_sst2/concept_ig/bert_sst2_layer11_cls_top32_369e1520d7d541dc')
