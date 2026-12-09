import torch
from sfc_alti.config import load_config,setup_environment
setup_environment()
from sfc_alti.model_loader import load_model,encode
from sfc_alti.data_loader import fixture_data
from dictionary_learning.dictionary import AutoEncoder

def fixture():
    torch.set_num_threads(2)
    # Synthetic software tests keep the model, inputs, and random SAEs on CPU.
    config=load_config(overrides={"device": "cpu"})
    model,tokenizer,metadata=load_model(config)
    row=fixture_data(config)['validation'][0]
    batch=encode(tokenizer,row['text'],config,'cpu')
    torch.manual_seed(7)
    sae=AutoEncoder(model.config.hidden_size,64).eval().requires_grad_(False)
    return config,model,tokenizer,metadata,row,batch,sae
