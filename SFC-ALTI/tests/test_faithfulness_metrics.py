import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch
from sfc_alti.io_utils import ROOT
from sfc_alti.alti_baseline import official_modules,compute_alti
from sfc_alti.evaluate_comp_suff import evaluate_sample,probability_envelope
from .helpers import fixture

class TestFaithfulness(unittest.TestCase):
    def test_envelopes(self):
        np.testing.assert_allclose(probability_envelope([.8,.5,.7,.4],'comp'),[.8,.5,.5,.4])
        np.testing.assert_allclose(probability_envelope([.2,.6,.4,.8],'suff'),[.2,.6,.6,.8])
    def test_actual_upstream_aupc_probability_curve_parity(self):
        config,model,tokenizer,meta,row,batch,sae=fixture()
        official_modules(config['alti_root'])
        spec=importlib.util.spec_from_file_location('_sfc_alti_official_aupc',Path(config['alti_root'])/'aupc.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        alti=compute_alti(model,batch,config['alti_root'])
        target=int(alti.logits.argmax(-1));p0=float(alti.logits.softmax(-1)[0,target])
        scores=alti.scores.tolist()
        record={'sample_id':row['sample_id'],'role':'validation','input_ids':batch['input_ids'][0].tolist(),
                'target_class':target,'original_probability':p0,'model_weights_sha256':meta['weights_sha256'],
                'methods':{'original_alti':{'scores':scores}},'fixture_only':True}
        ours=evaluate_sample(model,record,tokenizer,config,meta['weights_sha256'])
        class Partition:
            features={'sentence':None,'label':None}
            def __getitem__(self,index):return {'sentence':row['text'],'label':row['label']}
        names=['ours','rollout','norm','norm2','grad','ig_l2','ig_abs_mean','grad_input_l2','grad_input_mean_abs_mean','ours_l2']
        runtime=ROOT/'tests/runtime';runtime.mkdir(exist_ok=True)
        cwd=Path.cwd()
        try:
            with tempfile.TemporaryDirectory(dir=runtime) as temporary:
                path=Path(temporary);(path/'data').mkdir()
                np.save(path/'data/bert_sst2_attributions.npy',{name:np.array([scores]) for name in names})
                os.chdir(path)
                for kind in ['comp','suff']:
                    args=types.SimpleNamespace(model='bert',dataset='sst2',samples=1,fidelity_type=kind,
                                               bins=True,max_len=200,max_skip=30,test=False)
                    with patch.object(module,'load_model_data',return_value=(model,tokenizer,Partition())),contextlib.redirect_stdout(io.StringIO()):
                        module.main(args)
                    reference=json.loads((path/f'data/AUPC/bert_sst2_{kind}_bins.json').read_text())['ours'][0]
                    np.testing.assert_allclose(ours['methods']['original_alti']['curves'][kind]['envelope_probability'],reference,rtol=0,atol=0)
                    expected=sum(p0-p for p in reference[1:])/6
                    self.assertAlmostEqual(ours['methods']['original_alti']['metrics'][kind],expected,places=10)
        finally:os.chdir(cwd)
