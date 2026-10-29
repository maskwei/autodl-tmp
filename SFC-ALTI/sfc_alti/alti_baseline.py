from dataclasses import dataclass
import importlib
import os
from pathlib import Path
import random
import threading
import numpy as np
import torch
from .sae_hooks import assert_frozen

_IMPORT_LOCK=threading.RLock()

def official_modules(alti_root):
    """Load unmodified upstream modules; its relative config path is scoped to import only."""
    import sys
    root=Path(alti_root).resolve()
    with _IMPORT_LOCK:
        cwd=Path.cwd();py_rng=random.getstate();np_rng=np.random.get_state();torch_rng=torch.get_rng_state()
        original_path=list(sys.path)
        try:
            sys.path.insert(0,str(root));os.chdir(root)
            core=importlib.import_module('src.contributions')
            utils=importlib.import_module('src.utils_contributions')
            if not Path(core.__file__).resolve().is_relative_to(root):
                raise RuntimeError('src module collision: upstream ALTI module came from another project')
            return core,utils
        finally:
            os.chdir(cwd);sys.path[:]=original_path
            random.setstate(py_rng);np.random.set_state(np_rng);torch.set_rng_state(torch_rng)

@dataclass
class AltiResult:
    logits:torch.Tensor
    matrices:torch.Tensor
    rollout:torch.Tensor
    scores:torch.Tensor
    transformed:torch.Tensor
    bias:torch.Tensor
    hook_activations:torch.Tensor
    decomposition_max_error:float
    official_to_exact_ln_max_relative_change:float

def compute_alti(model,batch,alti_root):
    assert_frozen(model)
    if batch['input_ids'].shape[0]!=1:raise ValueError('ALTI extraction is per-example to preserve upstream tensor semantics')
    core,utils=official_modules(alti_root)
    wrapped=core.ModelWrapper(model)
    try:
        logits,hidden,attentions,data=wrapped(batch)
        norms=torch.linalg.vector_norm(data['resultants'],ord=1,dim=-1)
        matrices=utils.normalize_contributions(data['contributions'],scaling='min_sum',resultant_norm=norms)
        rollout=utils.compute_joint_attention(matrices)
        if not torch.isfinite(rollout).all():raise FloatingPointError('Nonfinite upstream ALTI result; baseline is not silently repaired')
        exact=[];biases=[];ys=[];max_error=0.;max_correction=0.
        for layer,block in enumerate(model.bert.encoder.layer):
            ln=block.attention.output.LayerNorm
            name=f'bert.encoder.layer.{layer}.attention.output.LayerNorm'
            z=wrapped.func_inputs[name][0][0].detach().cpu()[0]
            y=wrapped.func_outputs[name][0].detach().cpu()[0]
            # Upstream divides by std(z + eps). D2 alone uses the actual LN sqrt(var(z)+eps).
            sigma=(z.var(-1,unbiased=False)+ln.eps).sqrt()
            official_sigma=(z+ln.eps).std(-1,unbiased=False)
            ratio=official_sigma/sigma
            transformed=data['transformed_vectors'][layer]*ratio[:,None,None]
            dense_bias=block.attention.output.dense.bias.detach().cpu()
            bias=(dense_bias-dense_bias.mean())*ln.weight.detach().cpu()/sigma[:,None]+ln.bias.detach().cpu()
            error=(transformed.sum(1)+bias-y).abs().max().item()
            max_error=max(max_error,error);max_correction=max(max_correction,(ratio-1).abs().max().item())
            if not torch.allclose(transformed.sum(1)+bias,y,atol=2e-5,rtol=2e-5):
                raise AssertionError(f'Hook/decomposition mismatch at layer {layer}: {error}')
            exact.append(transformed);biases.append(bias);ys.append(y)
        return AltiResult(logits.detach().cpu(),matrices,rollout,rollout[-1,0].clone(),
            torch.stack(exact),torch.stack(biases),torch.stack(ys),max_error,max_correction)
    finally:
        if hasattr(wrapped,'handles'):wrapped.clean_hooks()
