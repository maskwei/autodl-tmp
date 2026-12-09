#!/usr/bin/env python3
"""Retrain the 12 SAEs as TopK SAEs (stage 0 redo; the old ReLU/L1 SAEs have L0 ~ 9,000).

Same hook (attention.output.LayerNorm), same model, same data roles as before:
training activations come only from data the existing partitions call ``train``
(plus a general English corpus); quality is measured on the ``validation`` role
with the existing ``evaluate_sae`` (VE, CLS VE, splice agreement, CE).

Training corpus (no evaluation text can enter):
  * every official SST-2 training sentence the original partition rule assigns
    to ``train`` (same seed / hash buckets as data_loader.load_data; checked to
    contain the existing train rows and to exclude every other role);
  * wikitext-2-raw-v1 train (the general corpus already used before), every
    non-empty non-heading line, cut into windows of --window wordpieces.

Model (sfc_alti/topk_sae.py): z = TopK(ReLU(W_enc(s x - b_dec) + b_enc)),
x_hat = (W_dec z + b_dec) / s, unit-norm decoder columns, W_enc initialised as
W_dec^T, b_dec as the mean, s such that E||s x||^2 = 768.
Loss: ||s x - s x_hat||^2 + alpha * AuxK (dead latents reconstruct the residual,
normalised by its variance; Gao et al. 2024).  Adam, linear warmup, linear decay
over the last 20 %.  Checkpoint = final weights (L0 is fixed, so the old
"lowest-MSE checkpoint" problem cannot reappear); the validation curve is logged.

Outputs (old checkpoints untouched), same layout as the original run root:
  results/bert_topk/bert_sst2/<set>/checkpoints/layer_XX_attention_output_ln/{sae.pt, complete.json, training_log.json}
  results/bert_topk/bert_sst2/<set>/sae_quality.json     (same format as the old one)
  results/bert_topk/bert_sst2/train_log.txt
with <set> = topk_k{K}_x{EXPANSION}.  The input scale is folded into the saved weights.

Run from the workspace root:
    python SFC-ALTI/scripts/train_topk_sae.py --ks 32 64 --expansion 16
    python SFC-ALTI/scripts/train_topk_sae.py --ks 32 --layers 11 --epochs 2      # quick check
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_module_circuit import Workspace, read   # noqa: E402

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_DATASETS_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')


def build_corpus(ws, cfg, tokenizer, partitions, window, log):
    """Token-id sequences ([CLS] ... [SEP]) of the training corpus, plus provenance."""
    from sfc_alti.config import setup_environment, DATASETS
    from sfc_alti.data_loader import text_hash
    setup_environment()
    from datasets import load_dataset
    spec = DATASETS[cfg['dataset']]
    args = [spec['hf_path']] + ([spec['hf_name']] if spec['hf_name'] else [])
    train = load_dataset(*args, split='train')
    test = load_dataset(*args, split=spec['test_split'])
    heldout = {text_hash(r[spec['text_key']]) for r in test}
    other = {r['text_hash'] for role, rows in partitions.items() if role != 'train' for r in rows}
    seen = set(heldout)
    sst2 = []
    for row in train:                     # data_loader.load_data rule, official_train source
        text = row[spec['text_key']]; key = text_hash(text)
        if key in seen or not text.strip():
            continue
        seen.add(key)
        bucket = int(hashlib.sha256(f"{cfg['seed']}:{key}".encode()).hexdigest()[:8], 16) % 100
        if bucket < 70:
            sst2.append(text)
    keys = {text_hash(t) for t in sst2}
    if keys & other:
        raise RuntimeError(f'{len(keys & other)} SST-2 training texts collide with evaluation roles')
    old_train = {r['text_hash'] for r in partitions['train'] if str(r['sample_id']).startswith(cfg['dataset'] + ':')}
    missing = old_train - keys
    if missing:
        raise RuntimeError(f'partition rule not reproduced: {len(missing)} existing train rows missing')
    gc = cfg.get('general_corpus') or {'path': 'wikitext', 'name': 'wikitext-2-raw-v1', 'split': 'train'}
    wiki = load_dataset(gc['path'], gc.get('name'), split='train')
    lines = [r['text'].strip() for r in wiki if r['text'].strip() and not r['text'].strip().startswith('=')]
    lines = [t for t in lines if text_hash(t) not in other]
    seqs = []
    cls, sep = tokenizer.cls_token_id, tokenizer.sep_token_id
    for t in sst2:
        ids = tokenizer(t, truncation=True, max_length=cfg['max_length'])['input_ids']
        seqs.append(ids)
    n_sst2_tokens = sum(map(len, seqs))
    for t in lines:
        ids = tokenizer(t, add_special_tokens=False)['input_ids']
        for i in range(0, len(ids), window):
            w = ids[i:i + window]
            if len(w) >= 8:
                seqs.append([cls] + w + [sep])
    prov = {'sst2_sentences': len(sst2), 'sst2_tokens': n_sst2_tokens, 'existing_train_rows_contained': len(old_train),
            'general_corpus': f"{gc['path']}:{gc.get('name')}:train", 'general_lines': len(lines),
            'general_windows': len(seqs) - len(sst2), 'general_tokens': sum(map(len, seqs)) - n_sst2_tokens,
            'total_sequences': len(seqs), 'total_tokens': sum(map(len, seqs)), 'window': window,
            'evaluation_texts_excluded': len(other) + len(heldout)}
    log(f"corpus: {prov['sst2_sentences']} SST-2 sentences ({prov['sst2_tokens']} tokens) + {prov['general_windows']} "
        f"wikitext windows ({prov['general_tokens']} tokens) = {prov['total_tokens']} tokens")
    return seqs, prov


def harvest(model, seqs, layer, device, pad_id, batch_tokens, dtype):
    """Activations of every real token (CLS/SEP included, padding excluded) at the SAE hook."""
    import torch
    from sfc_alti.sae_hooks import attention_module, output_hook
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    chunks, i = [], 0
    with torch.no_grad():
        while i < len(order):
            L = len(seqs[order[i]]); j = i
            while j < len(order) and (j - i + 1) * len(seqs[order[j]]) <= batch_tokens:
                j += 1
            j = max(j, i + 1)
            batch = [seqs[k] for k in order[i:j]]
            T = max(map(len, batch))
            ids = torch.full((len(batch), T), pad_id, dtype=torch.long)
            mask = torch.zeros((len(batch), T), dtype=torch.long)
            for r, s in enumerate(batch):
                ids[r, :len(s)] = torch.tensor(s); mask[r, :len(s)] = 1
            got = {}
            with output_hook(attention_module(model, layer), lambda o: got.__setitem__('x', o.detach())):
                model(input_ids=ids.to(device), attention_mask=mask.to(device))
            chunks.append(got['x'][mask.to(device).bool()].to('cpu', dtype))
            i = j
    return torch.cat(chunks)


def train_one(X, Xv, layer, k, dict_size, args, device, log):
    """Train one TopK SAE on CPU-resident activations X [N, d] (fp16); Xv = validation tokens."""
    import torch
    from sfc_alti.topk_sae import TopKSAE
    N, d = X.shape
    torch.manual_seed(args.seed + layer)
    gen = torch.Generator().manual_seed(args.seed + 1000 + layer)
    msq = sum(float(X[i:i + 65536].float().square().sum()) for i in range(0, N, 65536)) / N
    scale = math.sqrt(d / msq)
    sae = TopKSAE(d, dict_size, k).to(device)
    with torch.no_grad():
        sae.input_scale.fill_(scale)
        mean = sum(X[i:i + 65536].float().sum(0) for i in range(0, N, 65536)) / N
        sae.b_dec.copy_(mean.to(device) * scale)
    lr = args.lr if args.lr else 2e-4 / math.sqrt(dict_size / 2 ** 14)
    opt = torch.optim.Adam(sae.parameters(), lr=lr, betas=(0.9, 0.999))
    steps = max(1, math.ceil(args.epochs * N / args.batch_size))
    decay_start = int(steps * .8)
    since = torch.zeros(dict_size, dtype=torch.long, device=device)
    aux_k = args.aux_k or d // 2
    xv = Xv.float().to(device)
    xv_s = xv * scale
    var_v = float((xv_s - xv_s.mean(0)).square().sum(-1).mean())
    logs = []; perm = torch.randperm(N, generator=gen); pos = 0
    first_mem = float('inf')
    started = time.perf_counter()
    for step in range(steps):
        if pos + args.batch_size > N:
            perm = torch.randperm(N, generator=gen); pos = 0
        idx = perm[pos:pos + args.batch_size]; pos += args.batch_size
        xs = X[idx].to(device).float() * scale
        pre = torch.relu(sae.encoder(xs - sae.b_dec))
        z = TopKSAE.keep_top(pre, k)
        rec = sae.decode_scaled(z)
        e = xs - rec
        loss_main = e.square().sum(-1).mean()
        dead = since > args.dead_tokens
        n_dead = int(dead.sum())
        aux = torch.zeros((), device=device)
        if n_dead:
            pd = torch.where(dead[None, :], pre, torch.full_like(pre, -1.))
            za = TopKSAE.keep_top(pd, min(aux_k, n_dead))
            za = torch.where(za > 0, za, torch.zeros_like(za))
            ea = sae.decoder(za)
            et = e.detach()
            aux = (ea - et).square().sum(-1).mean() / (et - et.mean(0)).square().sum(-1).mean().clamp_min(1e-8)
        loss = loss_main + args.aux_alpha * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        sae.remove_parallel_decoder_grad()
        f = min(1., (step + 1) / args.warmup) if step < decay_start else max(0., (steps - step) / max(1, steps - decay_start))
        for g in opt.param_groups:
            g['lr'] = lr * f
        opt.step()
        sae.normalize_decoder()
        with torch.no_grad():
            since += idx.numel()
            since.masked_fill_((z > 0).any(0), 0)
        loss_value, aux_value = float(loss_main), float(aux)
        del xs, pre, z, rec, e, loss_main, aux, loss
        if step % args.log_every == 0 or step == steps - 1 or (step < 1000 and step % 100 == 0):
            with torch.no_grad():
                sae.eval()
                zv = sae.encode(xv)
                fvu = float((xv_s - sae.decode_scaled(zv)).square().sum(-1).mean()) / var_v
                sae.train()
            mem = torch.cuda.memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.
            if step == 100:
                first_mem = mem
            if step >= 200 and mem > 2 * max(first_mem, .5):
                raise RuntimeError(f'GPU memory grows during training ({first_mem:.2f} -> {mem:.2f} GiB): leak, stopping early')
            rec_log = {'step': step, 'lr': lr * f, 'train_loss': loss_value, 'aux_loss': aux_value, 'gpu_allocated_gib': mem,
                       'val_ve': 1 - fvu, 'val_l0': float((zv > 0).sum(-1).float().mean()),
                       'dead_fraction': n_dead / dict_size, 'elapsed_seconds': time.perf_counter() - started}
            logs.append(rec_log)
            log(f"  L{layer} k={k} step {step}/{steps}: val VE {rec_log['val_ve']:.4f}  L0 {rec_log['val_l0']:.1f}  "
                f"dead {rec_log['dead_fraction']:.3f}  loss {rec_log['train_loss']:.3f}  aux {rec_log['aux_loss']:.3f}  GPU {mem:.2f} GiB")
    sae.eval().requires_grad_(False)
    # alive over a fixed sample of training tokens (independent of the training-time counter)
    alive = torch.zeros(dict_size, dtype=torch.bool, device=device)
    with torch.no_grad():
        for i in range(0, min(N, args.alive_tokens), 8192):
            alive |= (sae.encode(X[i:i + 8192].to(device).float()) > 0).any(0)
    sae.fold_scale()          # saved model works in raw activation space; decoder() is raw-space linear
    info = {'steps': steps, 'lr_peak': lr, 'input_scale': scale, 'input_scale_folded_into_weights': True, 'tokens_seen': steps * args.batch_size,
            'epochs': args.epochs, 'final_dead_fraction_training_counter': n_dead / dict_size,
            'alive_fraction_on_training_sample': float(alive.float().mean()), 'alive_sample_tokens': min(N, args.alive_tokens),
            'seconds': time.perf_counter() - started}
    return sae, logs, info


def run(args):
    ws = Workspace(args.workspace_root)
    sys.path.insert(0, str(ws.project))
    import torch
    torch.set_num_threads(args.threads)
    from sfc_alti.circuit_graph import write_json, digest
    from sfc_alti.model_loader import load_model
    from sfc_alti.evaluate_sae import evaluate_sae
    from sfc_alti.io_utils import canonical_hash
    from sfc_alti.bert_module_graph import disable_tf32
    disable_tf32()
    manifest = read(ws.base / 'manifest.json')
    cfg = manifest['config'].copy()
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg.update(device=device, revision=manifest['model']['resolved_revision'])
    from sfc_alti.topk_sae import sae_set_root
    root = ws.base.parents[1] / 'bert_topk' / ws.base.name
    root.mkdir(parents=True, exist_ok=True)
    logfile = root / 'train_log.txt'

    def log(x):
        line = time.strftime('%H:%M:%S ') + str(x); print(line, flush=True)
        with open(logfile, 'a', encoding='utf-8') as f:
            f.write(line + '\n')

    model, tokenizer, meta = load_model(cfg)
    assert meta['weights_sha256'] == manifest['model']['weights_sha256'], 'model weights differ from manifest'
    partitions = read(ws.base / 'data_partitions.json')
    seqs, prov = build_corpus(ws, cfg, tokenizer, partitions, args.window, log)
    val_rows = partitions['validation']
    val_seqs = [tokenizer(r['text'], truncation=True, max_length=cfg['max_length'])['input_ids'] for r in val_rows]
    mapping = {int(k): v for k, v in meta['class_to_dataset_label'].items()}
    d = model.config.hidden_size
    dict_size = d * args.expansion
    code = {p.name: digest(p) for p in [Path(__file__).resolve(), ws.project / 'sfc_alti' / 'topk_sae.py']}
    corpus_hash = canonical_hash([hashlib.sha256(json.dumps(s).encode()).hexdigest() for s in seqs[:: max(1, len(seqs) // 2000)]] + [prov])
    for layer in args.layers:
        todo = []
        for k in args.ks:
            sdir = sae_set_root(ws.base, f'topk_k{k}_x{args.expansion}') / 'checkpoints' / f"layer_{layer:02d}_{cfg['sae_hook']}"
            params = {'layer': layer, 'k': k, 'expansion': args.expansion, 'epochs': args.epochs, 'batch_size': args.batch_size,
                      'lr': args.lr, 'warmup': args.warmup, 'aux_k': args.aux_k, 'aux_alpha': args.aux_alpha,
                      'dead_tokens': args.dead_tokens, 'seed': args.seed, 'window': args.window,
                      'model_fingerprint': meta['model_fingerprint'], 'corpus': corpus_hash, 'code': code}
            key = canonical_hash(params)
            if (sdir / 'complete.json').exists() and read(sdir / 'complete.json').get('identity') == key:
                log(f'L{layer} k={k}: complete, skipped'); continue
            todo.append((k, sdir, params, key))
        if not todo:
            continue
        t0 = time.perf_counter()
        X = harvest(model, seqs, layer, device, tokenizer.pad_token_id, args.harvest_tokens, torch.float16)
        Xv = harvest(model, val_seqs, layer, device, tokenizer.pad_token_id, args.harvest_tokens, torch.float32)
        log(f'L{layer}: harvested {X.shape[0]} training / {Xv.shape[0]} validation tokens in {time.perf_counter() - t0:.0f}s')
        for k, sdir, params, key in todo:
            sae, logs, info = train_one(X, Xv, layer, k, dict_size, args, device, log)
            sdir.mkdir(parents=True, exist_ok=True)
            write_json(sdir / 'training_log.json', logs)
            torch.save(sae.payload(), sdir / 'sae.pt')
            quality = evaluate_sae(model, tokenizer, sae, layer, val_rows, cfg, mapping)
            gates = {'ve_ge_0.80': (quality['reconstruction']['variance_explained'] or 0) >= .8,
                     'cls_ve_ge_0.80': (quality['cls_reconstruction']['variance_explained'] or 0) >= .8,
                     'agreement_ge_0.95': quality['prediction_agreement'] >= .95,
                     'ce_change_le_0.10': quality.get('ce_change', 1.) <= .1,
                     'dead_lt_0.10': 1 - info['alive_fraction_on_training_sample'] < .1}
            completion = {'identity': key, 'arch': 'topk', 'layer': layer, 'hook': 'attention.output.LayerNorm', 'k': k,
                          'dict_size': dict_size, 'activation_dim': d, 'model_fingerprint': meta['model_fingerprint'],
                          'model_weights_sha256': meta['weights_sha256'],
                          'best_checkpoint': (sdir / 'sae.pt').relative_to(ws.project).as_posix(),
                          'checkpoint_sha256': digest(sdir / 'sae.pt'), 'checkpoint_rule': 'final weights (L0 fixed by TopK)',
                          'training': info, 'parameters': params, 'corpus': prov, 'quality': quality,
                          'acceptance_gates': gates, 'acceptance_passed': all(gates.values()),
                          'loss': 'mean_tokens ||s x - s x_hat||^2 + aux_alpha * AuxK / Var(residual)'}
            write_json(sdir / 'complete.json', completion)
            log(f"L{layer} k={k}: VE {quality['reconstruction']['variance_explained']:.4f}  CLS VE "
                f"{quality['cls_reconstruction']['variance_explained']:.4f}  L0 {quality['l0']:.1f}  agreement "
                f"{quality['prediction_agreement']:.3f}  dCE {quality.get('ce_change', float('nan')):+.4f}  alive "
                f"{info['alive_fraction_on_training_sample']:.3f}  {info['seconds']:.0f}s  gates {'PASS' if completion['acceptance_passed'] else gates}")
            # set-level quality file in the old format (rebuilt from every finished layer)
            sset = sdir.parent.parent
            rows = []
            for c in sorted(sset.glob('checkpoints/layer_*/complete.json')):
                cc = read(c)
                rows.append({'layer': cc['layer'], 'arch': 'topk', 'k': cc['k'], 'quality': cc['quality'],
                             'best_checkpoint': cc['best_checkpoint'], 'acceptance_passed': cc['acceptance_passed']})
            write_json(sset / 'sae_quality.json', rows)
            del sae
            if device == 'cuda':
                torch.cuda.empty_cache()
        del X, Xv
    log('done')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--workspace-root', default='.')
    p.add_argument('--layers', type=int, nargs='+', default=list(range(12)))
    p.add_argument('--ks', type=int, nargs='+', default=[32, 64])
    p.add_argument('--expansion', type=int, default=16, help='dict_size = 768 * expansion (16 -> 12,288)')
    p.add_argument('--epochs', type=float, default=20.)
    p.add_argument('--batch-size', type=int, default=4096)
    p.add_argument('--lr', type=float, default=0., help='0 = 2e-4 / sqrt(dict_size / 2^14)')
    p.add_argument('--warmup', type=int, default=1000)
    p.add_argument('--aux-k', type=int, default=0, help='0 = activation_dim // 2')
    p.add_argument('--aux-alpha', type=float, default=1 / 32)
    p.add_argument('--dead-tokens', type=int, default=5_000_000, help='latent counted dead after this many tokens without firing')
    p.add_argument('--alive-tokens', type=int, default=2_000_000)
    p.add_argument('--window', type=int, default=126, help='wordpieces per general-corpus window')
    p.add_argument('--harvest-tokens', type=int, default=16384, help='padded tokens per harvesting batch')
    p.add_argument('--log-every', type=int, default=500)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--threads', type=int, default=4)
    run(p.parse_args())


if __name__ == '__main__':
    main()
