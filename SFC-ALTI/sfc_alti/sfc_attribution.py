import torch
from .sae_hooks import attention_module,output_hook,margin,assert_frozen

def feature_attribution(model,batch,sae,layer,reference=None):
    """SFC-style node gradient attribution with detached, preserved reconstruction error.

    margin_drop approximation=(clean_feature-reference)*dmargin/dfeature.
    SFC's patch-minus-clean IE has the opposite sign and is returned separately.
    """
    assert_frozen(model)
    with torch.no_grad():clean_logits=model(**batch).logits.detach()
    target=clean_logits.argmax(-1)
    state={}
    def intervene(output):
        x=output.detach()
        f=sae.encode(x).detach().requires_grad_(True)
        with torch.no_grad():error=x-sae.decode(f.detach())
        state.update(features=f,activation=x,error=error)
        return sae.decode(f)+error
    with torch.enable_grad(),output_hook(attention_module(model,layer),intervene):
        logits=model(**batch).logits
        grad=torch.autograd.grad(margin(logits,target).sum(),state['features'])[0].detach()
    if not torch.allclose(logits.detach(),clean_logits,atol=2e-6,rtol=2e-5):
        raise AssertionError('Gradient-path no-op changed model output')
    f=state['features'].detach()
    ref=torch.zeros_like(f) if reference is None else torch.as_tensor(reference,device=f.device,dtype=f.dtype).expand_as(f)
    drop=(f-ref)*grad
    return {'features':f,'gradient':grad,'attribution_drop':drop,'sfc_ie':-drop,
            'target':int(target.item()),'original_margin':float(margin(clean_logits,target).item()),
            'hook_activation':state['activation'],'error':state['error'],
            'noop_max_logit_error':float((logits.detach()-clean_logits).abs().max().item())}
