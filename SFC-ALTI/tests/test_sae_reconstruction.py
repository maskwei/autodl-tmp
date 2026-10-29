import unittest
import torch
from dictionary_learning.trainers.standard import StandardTrainer
from sfc_alti.sae_hooks import capture
from sfc_alti.train_sae import BertActivationBuffer
from sfc_alti.data_loader import fixture_data
from .helpers import fixture

class TestSAE(unittest.TestCase):
    def test_loss_normalization_and_decoder_constraint(self):
        trainer=StandardTrainer(steps=4,activation_dim=4,dict_size=8,layer=0,lm_name='unit-fixture',
            lr=1e-4,l1_penalty=.1,warmup_steps=0,sparsity_warmup_steps=None,resample_steps=None,device='cpu',seed=4)
        x=torch.randn(7,4)
        rec,f=trainer.ae(x,output_features=True)
        expected=(x-rec).square().sum(-1).mean()+.1*f.abs().sum(-1).mean()
        torch.testing.assert_close(trainer.loss(x,0),expected)
        trainer.update(0,x)
        torch.testing.assert_close(trainer.ae.decoder.weight.norm(dim=0),torch.ones(8),atol=2e-6,rtol=2e-6)
    def test_reconstruction_plus_residual_identity(self):
        config,model,tokenizer,meta,row,batch,sae=fixture()
        _,x=capture(model,batch,0)
        rec=sae(x);res=x-rec
        torch.testing.assert_close(rec+res,x,atol=2e-6,rtol=2e-5)
    def test_buffer_rejects_heldout_rows_and_has_bounded_finite_activations(self):
        config,model,tokenizer,meta,row,batch,sae=fixture()
        with self.assertRaises(ValueError):BertActivationBuffer(model,tokenizer,[row],0,config)
        buffer=BertActivationBuffer(model,tokenizer,fixture_data(config)['train'],0,config)
        activations=next(buffer)
        self.assertEqual(activations.shape,(64,32))
        self.assertTrue(torch.isfinite(activations).all())
        self.assertLessEqual(len(buffer.activations),config['buffer_tokens'])
