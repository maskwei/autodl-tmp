import torch
import torch.nn.functional as F
from .model_loader import encode
from .sae_hooks import attention_module,capture,output_hook,assert_frozen

@torch.no_grad()
def evaluate_sae(model,tokenizer,sae,layer,rows,config,class_mapping,feature_statistics=False):
    assert_frozen(model)
    activations=[];reconstructions=[];features=[];cls_acts=[];cls_recons=[]
    logits_clean=[];logits_rec=[];labels=[]
    for row in rows[:config['sae_validation_samples']]:
        batch=encode(tokenizer,row['text'],config,next(model.parameters()).device,training=True)
        clean,x=capture(model,batch,layer)
        rec,f=sae(x,output_features=True)
        valid=batch['attention_mask'].bool()
        activations.append(x[valid].cpu());reconstructions.append(rec[valid].cpu());features.append(f[valid].cpu())
        cls_acts.append(x[:,0].cpu());cls_recons.append(rec[:,0].cpu())
        with output_hook(attention_module(model,layer),lambda output:sae(output)):
            altered=model(**batch).logits.detach()
        logits_clean.append(clean.cpu());logits_rec.append(altered.cpu())
        labels.append(row['label'])
    x=torch.cat(activations);rec=torch.cat(reconstructions);f=torch.cat(features)
    def quality(a,b):
        mse=(a-b).square().mean().item()
        total=(a-a.mean(0,keepdim=True)).square().sum().item()
        ve=1-(a-b).square().sum().item()/total if total>1e-12 else None
        return {'mse':mse,'variance_explained':ve,'total_centered_sum_squares':total}
    clean=torch.cat(logits_clean);altered=torch.cat(logits_rec)
    valid=[i for i,v in enumerate(labels) if v in (0,1)]
    pred=clean.argmax(-1);pred_rec=altered.argmax(-1)
    result={'layer':layer,'tokens':len(x),'samples':len(rows[:config['sae_validation_samples']]),
            'reconstruction':quality(x,rec),'cls_reconstruction':quality(torch.cat(cls_acts),torch.cat(cls_recons)),
            'l0':(f>0).sum(-1).float().mean().item(),'alive_features':int((f>0).any(0).sum()),
            'total_features':f.shape[-1],'prediction_agreement':(pred==pred_rec).float().mean().item(),
            'error_policy':'reconstruction only; no error term restored, to measure SAE distortion'}
    if feature_statistics:
        # Observational exports only; thresholds and original quality metrics are unchanged.
        firing = f > 0
        result['feature_activation_frequency'] = firing.float().mean(0).tolist()
        result['per_token_active_features'] = firing.sum(-1).tolist()
        result['dead_feature_ratio'] = 1 - result['alive_features'] / result['total_features']
    if valid:
        inverse={v:k for k,v in class_mapping.items()}
        target=torch.tensor([inverse[labels[i]] for i in valid],dtype=torch.long)
        ce=F.cross_entropy(clean[valid],target).item();ce_rec=F.cross_entropy(altered[valid],target).item()
        accuracy=(pred[valid]==target).float().mean().item();accuracy_rec=(pred_rec[valid]==target).float().mean().item()
        result.update(original_ce=ce,reconstructed_ce=ce_rec,ce_change=ce_rec-ce,
                      original_accuracy=accuracy,reconstructed_accuracy=accuracy_rec,accuracy_change=accuracy_rec-accuracy)
    result['quality_gate_passed']=(result['reconstruction']['variance_explained'] is not None
        and result['reconstruction']['variance_explained']>=config['quality_min_ve']
        and result['prediction_agreement']>=config['quality_min_agreement']
        and result.get('ce_change',float('inf'))<=config['quality_max_ce_increase'])
    return result
