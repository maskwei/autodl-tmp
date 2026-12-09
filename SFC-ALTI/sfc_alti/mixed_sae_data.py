"""New mixed-corpus input adapter; frozen model and existing split/hash rules reused."""
import hashlib
import json
import os
import time
from pathlib import Path

DOMAINS = ('sst2', 'imdb', 'yelp')
TRAIN_DOMAINS = DOMAINS + ('wikitext2',)
NAME = 'bert_sst2_mixed_sst2_imdb_yelp_wikitext2'


def download_sources(root, output):
    """Pin the existing IMDB/Yelp dataset identities, then download public parquet."""
    import requests
    from huggingface_hub import hf_hub_download
    from sfc_alti.config import DATASETS
    from sfc_alti.io_utils import read_json, write_json
    from scripts.sae_state import sha256
    path = output/'dataset_sources.json'
    previous=output.parent/'bert_sst2_mixed_sst2_imdb_yelp/dataset_sources.json'
    sources = read_json(path) if path.exists() else read_json(previous) if previous.exists() else {}
    for domain in ('imdb', 'yelp'):
        spec = DATASETS[domain]
        if domain == 'yelp' and spec['hf_path'] != 'yelp_polarity':
            raise ValueError('Yelp specification changed; inspect before proceeding')
        if domain not in sources:
            response = requests.get('https://hf-mirror.com/api/datasets/'+spec['hf_path'], timeout=(15, 60))
            response.raise_for_status()
            info = response.json()
            files = [r['rfilename'] for r in info['siblings'] if r['rfilename'].endswith('.parquet')
                     and any('/'+split+'-' in r['rfilename'] for split in ('train', 'test'))]
            if not files or not all(any('/'+s+'-' in f for f in files) for s in ('train', 'test')):
                raise RuntimeError('Unexpected dataset parquet layout: '+info['id'])
            sources[domain] = dict(configured_path=spec['hf_path'], resolved_id=info['id'],
                                   revision=info['sha'], files=files, local_files={})
            write_json(path, sources)
        item = sources[domain]
        for filename in item['files']:
            saved = item['local_files'].get(filename)
            if saved and Path(saved['path']).exists() and sha256(saved['path']) == saved['sha256']:
                continue
            print('DOWNLOAD', domain, filename, flush=True)
            location = hf_hub_download(item['resolved_id'], filename, repo_type='dataset',
                                       revision=item['revision'], endpoint='https://hf-mirror.com',
                                       cache_dir=str(root/'cache/huggingface/hub'))
            item['local_files'][filename] = dict(path=location, sha256=sha256(location))
            write_json(path, sources)
    write_json(path,sources)
    return sources


def prepare_partitions(root, output, tokenizer, cfg, historical):
    from datasets import Dataset, load_dataset
    from sfc_alti.data_loader import text_hash, validate_disjoint
    from sfc_alti.io_utils import read_json, write_json, canonical_hash
    from scripts.sae_state import sha256
    path = output/'data_partitions.json'
    protocol_path = output/'data_protocol.json'
    if path.exists():
        protocol = read_json(protocol_path)
        if protocol['partitions_sha256'] != sha256(path):
            raise ValueError('Mixed partitions integrity failure')
        return read_json(path), protocol
    sources = download_sources(root, output)
    dataset = {}
    for domain in DOMAINS:
        if domain == 'sst2':
            folder = root/'cache/datasets/glue/sst2'
            dataset[domain] = {split: Dataset.from_file(str(next(folder.rglob('glue-'+split+'.arrow'))))
                               for split in ('train', 'validation', 'test')}
        else:
            files = {split: [r['path'] for name,r in sources[domain]['local_files'].items() if '/'+split+'-' in name]
                     for split in ('train', 'test')}
            dataset[domain] = load_dataset('parquet', data_files=files, cache_dir=str(root/'cache/datasets'))
    all_test_hashes = {text_hash(r['sentence' if d=='sst2' else 'text'])
                       for d in DOMAINS for r in dataset[d]['test']}
    old = read_json(root/'results/bert/bert_sst2/data_partitions.json')
    old_fixed = read_json(historical/'fixed_samples.json')
    parts = {}; training_candidates = {}; audit = {}

    def adapt(domain, split, index, raw, role):
        text = raw['sentence' if domain=='sst2' else 'text']
        return dict(sample_id=f'{domain}:mixed:{split}:{index}', text=text, label=int(raw['label']),
                    text_hash=text_hash(text), role=role, source=f'{domain}:{split}', domain=domain, original_index=index)

    def short(rows,limit=None):
        if not rows: return []
        result=[]
        for start in range(0,len(rows),256):
            batch=rows[start:start+256]
            lengths=tokenizer([r['text'] for r in batch],truncation=False,return_length=True)['length']
            result.extend(r for r,n in zip(batch,lengths) if n<=cfg['max_length'])
            if limit is not None and len(result)>=limit:return result[:limit]
        return result

    reserved = set()
    for domain in DOMAINS:
        part = {k:[] for k in ('train','validation','reference','discovery','causal_validation','concept_development','test')}
        excluded = set(all_test_hashes)|reserved
        if domain == 'sst2':
            split_overlap={role:[r['sample_id'] for r in old[role] if r['text_hash'] in all_test_hashes]
                           for role in ('train','validation','discovery','causal_validation')}
            for role in ('validation','discovery','causal_validation'):
                candidates=[dict(r,domain=domain) for r in old[role] if r['text_hash'] not in all_test_hashes]
                if len(candidates)<128:
                    # Preserve the existing hash-bucket/sorted-ID split rule; replace
                    # only text overlaps, without looking at feature effects or test labels.
                    held_val={text_hash(r['sentence']) for r in dataset['sst2']['validation']}
                    pool=[];seen=set()
                    for i,raw in enumerate(dataset['sst2']['train']):
                        h=text_hash(raw['sentence'])
                        if h in all_test_hashes or h in held_val or h in seen:continue
                        seen.add(h)
                        bucket=int(hashlib.sha256(f"{cfg['seed']}:{h}".encode()).hexdigest()[:8],16)%100
                        actual='train' if bucket<70 else 'validation' if bucket<80 else 'discovery' if bucket<90 else 'causal_validation'
                        if actual==role:
                            row=adapt('sst2','train',i,raw,role);row['sample_id']=f'sst2:official_train:{i}';pool.append(row)
                    pool.sort(key=lambda r:hashlib.sha256(f"{cfg['seed']}:{r['sample_id']}".encode()).hexdigest())
                    existing={r['text_hash'] for r in candidates}
                    candidates.extend(r for r in pool if r['text_hash'] not in existing)
                part[role] = candidates[:128]
            # Preserve original reference and IG development texts exactly. SAE validation and
            # mean reference intentionally overlap, as in the historical comparison; neither trains SAE.
            part['reference'] = [dict(r,role='reference') for r in part['validation']]
            part['concept_development'] = [dict(r,domain=domain,role='concept_development') for r in old_fixed['development']]
            training_candidates[domain] = [dict(r,domain=domain) for r in old['train'] if r['source'].startswith('glue:')]
        else:
            pools = {k:[] for k in ('train','validation','discovery','causal_validation')}
            seen = set()
            for i,raw in enumerate(dataset[domain]['train']):
                h = text_hash(raw['text'])
                if not raw['text'].strip() or h in seen or h in excluded: continue
                seen.add(h)
                bucket = int(hashlib.sha256(f"{cfg['seed']}:{h}".encode()).hexdigest()[:8],16)%100
                role = 'train' if bucket<70 else 'validation' if bucket<80 else 'discovery' if bucket<90 else 'causal_validation'
                pools[role].append(adapt(domain,'train',i,raw,role))
            for rows in pools.values():
                rows.sort(key=lambda r:hashlib.sha256(f"{cfg['seed']}:{r['sample_id']}".encode()).hexdigest())
            for role in ('discovery','causal_validation'):
                part[role] = short(pools[role],128)
            val = pools['validation']; part['validation'] = val[:128]
            eligible = short(val[128:],384); part['reference'] = [dict(r,role='reference') for r in eligible[:128]]
            part['concept_development'] = [dict(r,role='concept_development') for r in eligible[128:384]]
            training_candidates[domain] = pools['train']
        final = []
        raw_final = dataset[domain]['test']
        first = [adapt(domain,'test',i,raw_final[i],'test') for i in range(min(1000,len(raw_final)))]
        eligible = {r['sample_id'] for r in short(first)}
        for r in first:
            if r['sample_id'] not in eligible: continue
            if domain=='sst2':
                r['sample_id']=f"sst2:official_test:{r['original_index']}"
            final.append(r)
        part['test']=final
        for role in ('validation','reference','discovery','causal_validation','concept_development'):
            expected = 256 if role=='concept_development' else 128
            if len(part[role]) != expected: raise ValueError(f'Insufficient {domain}/{role}: {len(part[role])}/{expected}')
            reserved.update(r['text_hash'] for r in part[role])
        parts[domain]=part
        audit[domain]=dict(final_consider_first=len(first), final_included=len(final), final_length_skipped=len(first)-len(final),
                           raw_train_rows=len(dataset[domain]['train']), final_dataset_fingerprint=raw_final._fingerprint)
        if domain=='sst2':audit[domain]['historical_role_text_overlaps_removed']=split_overlap
    # Match the old text-pool order of magnitude; preserve the exact OPTIMIZER POSITION budget.
    # An 8-row aligned pool avoids changing batch padding when revisiting a training batch.
    wiki=[dict(r,domain='wikitext2') for r in old['train'] if r['sample_id'].startswith('general_train:')]
    if not wiki or any('wikitext-2-raw-v1:train' not in r['source'] for r in wiki):
        raise ValueError('Cannot identify the original WikiText2 TRAIN corpus; do not substitute a split')
    training_candidates['wikitext2']=wiki
    parts['wikitext2']={k:[] for k in ('train','validation','reference','discovery','causal_validation','concept_development','test')}
    audit['wikitext2']=dict(raw_train_pool_rows=len(wiki),official_source='wikitext:wikitext-2-raw-v1:train',evaluation_requested=False)
    sources['wikitext2']=dict(configured_path='wikitext',name='wikitext-2-raw-v1',split='train',
        source='original verified training rows, same cached dataset',training_pool_hash=canonical_hash([r['text_hash'] for r in wiki]))
    texts_per_domain = (len(old['train'])//(len(TRAIN_DOMAINS)*cfg['model_batch_size']))*cfg['model_batch_size']
    globally_seen = set(reserved)|all_test_hashes
    for domain in TRAIN_DOMAINS:
        selected=[]
        for r in training_candidates[domain]:
            if r['text_hash'] in globally_seen: continue
            globally_seen.add(r['text_hash']);selected.append(r)
            if len(selected)==texts_per_domain: break
        if len(selected)!=texts_per_domain: raise ValueError('Insufficient mixed training text pool for '+domain)
        parts[domain]['train']=selected
        tokenized=tokenizer([r['text'] for r in selected],truncation=True,max_length=cfg['max_length'],return_length=True)
        for r,ids in zip(selected,tokenized['input_ids']):r['training_input_ids']=ids
        audit[domain].update(train_texts=len(selected),unique_effective_positions=sum(tokenized['length']),
                             train_order_sha256=canonical_hash([(r['sample_id'],r['text_hash']) for r in selected]))
        # Validate train vs EVERY held-out/discovery/weight/development role. Reference ==
        # SAE-validation is the intentional historical SST2 overlap, recorded explicitly.
        role_hashes={k:{r['text_hash'] for r in rows} for k,rows in parts[domain].items()}
        if any(role_hashes['train']&h for k,h in role_hashes.items() if k!='train'):raise ValueError('Mixed train overlap')
        for a,b in [('discovery','causal_validation'),('discovery','concept_development'),('causal_validation','concept_development')]:
            if role_hashes[a]&role_hashes[b]:raise ValueError('Feature/development split overlap')
    # Cross-domain selection/development overlap must not leak into any final test set.
    if any(r['text_hash'] in all_test_hashes for p in parts.values() for k,rows in p.items() if k!='test' for r in rows):
        raise ValueError('A non-final partition overlaps an official final test text')
    write_json(path,parts)
    write_json(output/'dataset_sources.json',sources)
    steps,batch=cfg['sae_steps'],cfg['sae_batch_size'];total=steps*batch
    protocol=dict(seed=cfg['seed'],domains=list(TRAIN_DOMAINS),evaluation_domains=list(DOMAINS),datasets=sources,counts=audit,
                  partitions_sha256=sha256(path),training_pool_texts=len(TRAIN_DOMAINS)*texts_per_domain,
                  per_layer_optimizer_steps=steps,effective_batch_size=batch,per_layer_optimizer_positions=total,
                  optimizer_positions_per_domain={d:total//len(TRAIN_DOMAINS)+(i<total%len(TRAIN_DOMAINS)) for i,d in enumerate(TRAIN_DOMAINS)},
                  quota_rule='rotate the remainder across domains each batch; each prefix differs by at most one position',
                  bias_initialization_positions=batch,bias_initialization_excluded_from_optimizer_budget=True,
                  padding_excluded=True,cls_sep_included=True,training_truncation=cfg['max_length'],
                  final_length_policy='first1000 original rows, >200 including CLS/SEP skip, no refill',
                  text_deduplication='existing text_hash: lowercase, strip, whitespace collapse; global across mixed training',
                  sae_checkpoint_selection='original SST2 SAE-validation128 and original validation cadence, unchanged',
                  reference_overlap_note='SST2 reference intentionally reuses original SAE validation128, as historical baseline',
                  old_training_corpus='SST2 train10000 + WikiText2 train4730, not strictly SST2-only',
                  new_training_corpus='SST2 + IMDB + Yelp Polarity + WikiText2 TRAIN; four equal effective-position budgets',
                  test_tuning=False)
    write_json(protocol_path,protocol)
    print('MIXED_DATA_READY',json.dumps({d:audit[d] for d in TRAIN_DOMAINS}),flush=True)
    return parts,protocol


if __name__=='__main__':
    import sys
    root=Path(__file__).resolve().parents[1];sys.path[:0]=[str(root),str(root/'scripts')]
    from sfc_alti.config import setup_environment
    setup_environment()
    os.environ.setdefault('HF_ENDPOINT','https://hf-mirror.com')
    os.environ['HF_HUB_DISABLE_XET']='1'
    from sfc_alti.io_utils import ROOT
    out=ROOT/'results'/('bert' if str(NAME).startswith('bert_') else '.') / NAME;out.mkdir(parents=True,exist_ok=True)
    download_sources(ROOT,out)
