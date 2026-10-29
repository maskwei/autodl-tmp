"""Development-only quadrature diagnosis; never evaluates formal test tokens."""
import sys,time,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from sfc_concept_ig_workflow import Context,read_json,write_json
from types import SimpleNamespace
import numpy as np
import torch
from sfc_alti.sae_hooks import output_hook

ctx=Context(SimpleNamespace(dev_samples=256,ig_steps=100,max_ig_steps=1600))
engine=ctx.engine();records=read_json(ctx.out/'stage_a_records.json')['selected_default']
i=next(i for i,r in enumerate(records) if r['target_class']==0)
ids=ctx.tokenizer(ctx.dev[i]['text'])['input_ids'];_,word,base=engine.inputs(ids)
delta=(word-base).detach();indices=torch.as_tensor(ctx.selected,device=engine.device)
def forward(embedding):
    state={}
    def observe(hidden):state['z']=ctx.sae.encode(hidden[:,0,:])[:,indices];return hidden
    with output_hook(engine.module,observe):
        ctx.model(inputs_embeds=embedding,attention_mask=torch.ones(embedding.shape[:2],device=engine.device,dtype=torch.long))
    return state['z']
with torch.no_grad():difference=(forward(word)-forward(base))[0].cpu().double().numpy()
history=[]
for total_nodes in [400,800,1600]:
    began=time.perf_counter();segments=16;order=total_nodes//segments
    nodes,weights=np.polynomial.legendre.leggauss(order)
    alphas=np.concatenate([(s+(nodes+1)/2)/segments for s in range(segments)])
    ws=np.tile(weights/(2*segments),segments)
    integral=torch.zeros((32,len(ids)),device=engine.device,dtype=torch.float64)
    for offset in range(0,len(alphas),2):
        a=torch.tensor(alphas[offset:offset+2],device=engine.device,dtype=torch.float32)
        w=torch.tensor(ws[offset:offset+2],device=engine.device,dtype=torch.float64)
        x=(base+a[:,None,None]*delta).detach().requires_grad_(True)
        with torch.enable_grad():
            z=forward(x)
            basis=torch.eye(32,device=engine.device)[:,None,:].expand(32,len(a),32)
            grad=torch.autograd.grad(z,x,grad_outputs=basis,is_grads_batched=True)[0]
        integral+=((grad.double()*delta[None]).sum(-1)*w[None,:,None]).sum(1)
        del grad,x,z
    matrix=integral.T.cpu().numpy();error=np.abs(matrix.sum(0)-difference);tolerance=.005+.03*np.abs(difference)
    summary=dict(nodes=total_nodes,segments=segments,seconds=time.perf_counter()-began,max_error=float(error.max()),
        failed=int((error>tolerance).sum()),per_feature=[dict(feature_id=f,error=float(error[j]),difference=float(difference[j]),tolerance=float(tolerance[j])) for j,f in enumerate(ctx.selected)])
    history.append(summary);write_json(ctx.out/'development_quadrature_probe.json',history)
    print('COMPOSITE_PROBE',json.dumps({k:v for k,v in summary.items() if k!='per_feature'}),flush=True)
    if summary['failed']==0:break
