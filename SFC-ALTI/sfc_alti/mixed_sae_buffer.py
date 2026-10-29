"""Position-balanced input sampling for the EXISTING exact-resume SAE trainer.

Four indexed queues retain the original total32768-position capacity, half-refresh,
raw FP32, PAD exclusion and CLS/SEP inclusion. Optimizer batch size stays1024.
"""
import os
from pathlib import Path
import torch
from scripts.sae_state import IndexedActivationBuffer, execution_identity
from sfc_alti.io_utils import canonical_hash
from sfc_alti.sae_hooks import attention_module, output_hook, capture
from sfc_alti.mixed_sae_data import TRAIN_DOMAINS as DOMAINS


class SharedForwardShards:
    """Bounded FP32 tmpfs shards reuse one native BERT forward across SAE layers.

    The first fixed-size working set is retained; misses stream through unchanged
    native BERT. Cache loss affects speed only: resume buffers contain actual values.
    """
    def __init__(self,model,metadata,identity,max_bytes=12*1024**3):
        self.model=model;self.device=next(model.parameters()).device
        self.key=canonical_hash(dict(model=metadata['model_fingerprint'],data=identity,execution=execution_identity()))[:24]
        self.folder=Path('/dev/shm/sfc_alti_mixed_cache')/self.key
        self.folder.mkdir(parents=True,exist_ok=True)
        self.max_bytes=max_bytes;self.used=sum(p.stat().st_size for p in self.folder.glob('*.pt'))
        self.hits=0;self.misses=0;self.shared_forwards=0

    def batch(self,tokenizer,rows,layer):
        ids=[r['training_input_ids'] for r in rows]
        batch=tokenizer.pad({'input_ids':ids},padding=True,return_attention_mask=True,return_tensors='pt')
        fingerprint=canonical_hash(dict(cache=self.key,input_ids=ids))
        path=self.folder/(fingerprint+'.pt')
        if path.exists():
            saved=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
            if saved['fingerprint']!=fingerprint:raise ValueError('Shared-forward cache identity mismatch')
            self.hits+=1
            return saved['layers'][str(layer)]
        self.misses+=1
        batch={k:v.to(self.device) for k,v in batch.items()};active=batch['attention_mask'].bool()
        estimate=int(active.sum())*self.model.config.hidden_size*4*12+65536
        if self.used+estimate>self.max_bytes:
            _,hidden=capture(self.model,batch,layer)
            return hidden[active].detach().cpu()
        states={}
        import contextlib
        with torch.no_grad(),contextlib.ExitStack() as stack:
            for index in range(12):
                def save(output,index=index):
                    states[str(index)]=output[active].detach().cpu();return output
                stack.enter_context(output_hook(attention_module(self.model,index),save))
            self.model(**batch)
        temporary=path.with_suffix('.pt.tmp')
        torch.save(dict(fingerprint=fingerprint,layers=states),temporary)
        os.replace(temporary,path);self.used+=path.stat().st_size;self.shared_forwards+=1
        return states[str(layer)]

    def statistics(self):
        return dict(path=str(self.folder),capacity_bytes=self.max_bytes,used_bytes=self.used,hits=self.hits,
                    misses=self.misses,shared_all12_forwards=self.shared_forwards,
                    precision='original raw FP32, no quantization or normalization',
                    persistence='bounded tmpfs shards; cache loss is safe for exact training resume')


class DomainQueue(IndexedActivationBuffer):
    def __init__(self,model,tokenizer,rows,layer,config,broker):
        super().__init__(model,tokenizer,rows,layer,config)
        self.broker=broker

    def _refresh(self):
        chunks=[self.activations[self.unread]];count=len(self.unread)
        while count<self.capacity:
            rows=[self.rows[(self.position+i)%len(self.rows)] for i in range(self.config['model_batch_size'])]
            self.position+=len(rows)
            values=self.broker.batch(self.tokenizer,rows,self.layer)
            chunk=values[:self.capacity-count]
            if not len(chunk):raise ValueError('Empty mixed-domain activation batch')
            chunks.append(chunk);count+=len(chunk);self.contexts_seen+=len(rows)
        self.activations=torch.cat(chunks);self.unread=torch.arange(len(self.activations));self.refreshes+=1

    def draw(self,count):
        if len(self.unread)<self.capacity//2 or len(self.unread)<count:self._refresh()
        order=torch.randperm(len(self.unread),generator=self.generator)
        batch=self.activations[self.unread[order[:count]]]
        self.unread=self.unread[order[count:]]
        return batch


class BalancedActivationBuffer:
    broker=None
    instances={}

    def __init__(self,model,tokenizer,rows,layer,config):
        if self.broker is None:raise RuntimeError('Shared forward broker not configured')
        self.capacity=config['buffer_tokens'];self.batch_size=config['sae_batch_size']
        self.layer=layer;self.queues={};self.phase=0;self.initialized=False
        self.consumed={d:0 for d in DOMAINS};self.bias_consumed={d:0 for d in DOMAINS}
        self.generator=torch.Generator().manual_seed(config['seed']+layer+100123)
        type(self).instances[layer]=self
        for index,domain in enumerate(DOMAINS):
            local=dict(config,buffer_tokens=self.capacity//len(DOMAINS)+(index<self.capacity%len(DOMAINS)))
            selected=[r for r in rows if r['domain']==domain]
            if not selected or any(r['role']!='train' for r in selected):raise ValueError('Invalid mixed training rows')
            queue=DomainQueue(model,tokenizer,selected,layer,local,self.broker)
            queue.generator.manual_seed(config['seed']+layer+123+index*10000)
            self.queues[domain]=queue

    def __iter__(self):return self

    def __next__(self):
        width=len(DOMAINS)
        counts=[self.batch_size//width]*width
        for i in range(self.batch_size%width):counts[(self.phase+i)%width]+=1
        values=[self.queues[d].draw(n) for d,n in zip(DOMAINS,counts)]
        batch=torch.cat(values)
        if self.initialized:
            for d,n in zip(DOMAINS,counts):self.consumed[d]+=n
            self.phase=(self.phase+self.batch_size%width)%width
        else:
            self.bias_consumed=dict(zip(DOMAINS,counts));self.initialized=True
        return batch[torch.randperm(len(batch),generator=self.generator)]

    @property
    def contexts_seen(self):return sum(q.contexts_seen for q in self.queues.values())

    @property
    def refreshes(self):return sum(q.refreshes for q in self.queues.values())

    def state_dict(self):
        return dict(schema=1,capacity=self.capacity,batch_size=self.batch_size,phase=self.phase,
                    initialized=self.initialized,consumed=self.consumed.copy(),bias_consumed=self.bias_consumed.copy(),
                    queues={d:q.state_dict() for d,q in self.queues.items()},generator=self.generator.get_state())

    def load_state_dict(self,state):
        if state['schema']!=1 or state['capacity']!=self.capacity or state['batch_size']!=self.batch_size:
            raise ValueError('Mixed buffer resume configuration changed')
        for d,q in self.queues.items():q.load_state_dict(state['queues'][d])
        for name in ('phase','initialized','consumed','bias_consumed'):setattr(self,name,state[name])
        self.generator.set_state(state['generator'].cpu())


def verify_sampler(model,tokenizer,metadata,rows,config,broker):
    """One actual-batch check of FP32 cache equivalence, quotas and exact next draw."""
    results=[];device=next(model.parameters()).device
    for domain in DOMAINS:
        batch_rows=[r for r in rows if r['domain']==domain][:config['model_batch_size']]
        expected=tokenizer([r['text'] for r in batch_rows],truncation=True,max_length=config['max_length'])['input_ids']
        if expected!=[r['training_input_ids'] for r in batch_rows]:raise AssertionError('Pretokenization changed IDs')
        cpu=tokenizer.pad({'input_ids':expected},padding=True,return_tensors='pt')
        batch={k:v.to(device) for k,v in cpu.items() if k!='token_type_ids'}
        for layer in (0,11):
            _,hidden=capture(model,batch,layer);reference=hidden[batch['attention_mask'].bool()].detach().cpu()
            shared=broker.batch(tokenizer,batch_rows,layer)
            error=float((reference-shared).abs().max())
            if error!=0.:raise AssertionError(f'Shared FP32 forward differs from original: {error}')
            results.append(dict(domain=domain,layer=layer,max_absolute_error=error,positions=len(shared)))
    buffer=BalancedActivationBuffer(model,tokenizer,rows,11,config)
    next(buffer)  # Original bias initialization, separately accounted.
    for _ in range(6):next(buffer)
    if sum(buffer.consumed.values())!=6*config['sae_batch_size'] or max(buffer.consumed.values())-min(buffer.consumed.values())>1:
        raise AssertionError('Effective-position quotas differ')
    state=buffer.state_dict();expected=next(buffer)
    restored=BalancedActivationBuffer(model,tokenizer,rows,11,config);restored.load_state_dict(state)
    actual=next(restored)
    if not torch.equal(expected,actual):raise AssertionError('Mixed buffer exact resume failed')
    return dict(passed=True,shared_forward_checks=results,resume_next_batch_exact=True,
                optimizer_positions_after_seven_batches=restored.consumed,
                bias_positions_separate=restored.bias_consumed,total_buffer_capacity=buffer.capacity,
                optimizer_batch_size=buffer.batch_size)
