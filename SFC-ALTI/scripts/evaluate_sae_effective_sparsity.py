#!/usr/bin/env python3
"""Effective sparsity of the existing SAEs (L0 is ~7,000-9,700 of 49,152 per token).

Question: is the code "a few dominant features + very many tiny activations"
(then a per-token top-k truncation is an honest effective dictionary), or does
the model really need thousands of features per token?

Per token, features are ranked by their decoder contribution |z_f| * ||d_f||.
For every k in --ks only the top-k coordinates are kept (the rest set to 0,
decoder bias kept, NO error term):

  * reconstruction: VE_k (same definition as sae_quality.json), plus "full"
    (all coordinates) as a cross-check against sae_quality.json
  * concentration: per-token number of features needed to reach 50 / 90 / 99 %
    of the total contribution mass sum_f |z_f| ||d_f||, measured L0
  * behaviour: single-layer splice and simultaneous stacks (default L9-11,
    L6-11, L0-11) with the top-k reconstruction: prediction agreement, KL,
    margin change and CE change against the clean model

Read-only: SAEs are hash-checked; sae_quality.json's checkpoint is compared by
SHA-256 with the one loaded.  Output:
results/circuit/bert_sst2/sae_effective_sparsity/<run-id>/

Run from the workspace root:
    python SFC-ALTI/scripts/evaluate_sae_effective_sparsity.py --run-id eff_sparsity_v1
"""
import argparse
import contextlib
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_module_circuit import Workspace, read   # noqa: E402
from evaluate_sae_stack import parse_stacks, stack_name   # noqa: E402

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
QUANTILES = (.5, .9, .99)


def run(args):
    ws = Workspace(args.workspace_root)
    sys.path.insert(0, str(ws.project))
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(args.threads)
    from sfc_alti.circuit_graph import write_json, digest
    from sfc_alti.model_loader import load_model, encode
    from sfc_alti.topk_sae import load_any_sae as load_sae, completion_path, quality_path, sae_set_root
    from sfc_alti.sae_hooks import attention_module, output_hook, assert_frozen, margin
    from sfc_alti.io_utils import canonical_hash
    from sfc_alti.result_paths import result_path
    from sfc_alti.bert_module_graph import disable_tf32
    disable_tf32()
    # TopK sets keep every derived result inside their own root (results/bert_topk/...); original SAEs as before
    out = (sae_set_root(ws.base, args.sae_set) / 'sae_effective_sparsity' / args.run_id) if args.sae_set else ws.circuit_base / 'sae_effective_sparsity' / args.run_id
    (out / 'logs').mkdir(parents=True, exist_ok=True)

    def log(x):
        line = time.strftime('%H:%M:%S ') + str(x); print(line, flush=True)
        with open(out / 'logs' / 'run.log', 'a', encoding='utf-8') as f:
            f.write(line + '\n')

    manifest = read(ws.base / 'manifest.json')
    cfg = manifest['config'].copy()
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg.update(device=device, revision=manifest['model']['resolved_revision'])
    layers = list(range(12))
    ks = sorted(set(args.ks))
    stacks = parse_stacks(args.stacks, 12)
    completions = {}
    for l in layers:
        path = completion_path(ws.base, cfg, l, args.sae_set)
        if not path.exists():
            raise SystemExit(f'{ws.rel(path)} missing')
        c = read(path)
        if c['layer'] != l or c['hook'] != 'attention.output.LayerNorm':
            raise SystemExit(f'SAE mapping mismatch at layer {l}')
        completions[l] = c
    quality = {q['layer']: q for q in read(quality_path(ws.base, args.sae_set))}
    ckpt = {}
    for l, c in completions.items():
        q = quality.get(l, {})
        p = result_path(ws.project / q.get('best_checkpoint', ''))
        ckpt[l] = {'loaded': c.get('best_checkpoint'), 'loaded_sha256': c['checkpoint_sha256'],
                   'sae_quality_json': q.get('best_checkpoint'),
                   'same_checkpoint': (digest(p) == c['checkpoint_sha256']) if p.is_file() else None}
    partitions = read(ws.base / 'data_partitions.json')
    identity = {'run_id': args.run_id, 'sae_set': args.sae_set, 'ks': ks, 'stacks': stacks, 'role': args.role, 'max_samples': args.max_samples,
                'batch_size': args.batch_size, 'device': device, 'sae': {l: c['checkpoint_sha256'] for l, c in completions.items()},
                'data_partitions_sha256': digest(ws.base / 'data_partitions.json'), 'code_sha256': digest(Path(__file__).resolve())}
    key = canonical_hash(identity)
    if (out / 'config.json').exists() and read(out / 'config.json')['identity'] != key:
        raise SystemExit('configuration or code changed: use a fresh --run-id')
    write_json(out / 'config.json', identity | {'identity': key})
    for l, v in ckpt.items():
        if v['same_checkpoint'] is not True:
            log(f'NOTE layer {l}: loaded checkpoint vs sae_quality.json -> same_checkpoint={v["same_checkpoint"]} '
                f'(loaded {v["loaded"]}; sae_quality {v["sae_quality_json"]})')

    model, tokenizer, meta = load_model(cfg)
    assert_frozen(model)
    assert meta['weights_sha256'] == manifest['model']['weights_sha256']
    saes = {l: load_sae(c, meta, device) for l, c in completions.items()}
    dnorm = {l: s.decoder.weight.norm(dim=0).detach() for l, s in saes.items()}     # ||d_f||, [dict]
    inverse = {v: k for k, v in meta['class_to_dataset_label'].items()}
    rows = [r for r in partitions[args.role] if len(tokenizer.encode(r['text'])) <= cfg['max_length']][:args.max_samples]
    batches = [encode(tokenizer, [r['text'] for r in rows[i:i + args.batch_size]], cfg, device)
               for i in range(0, len(rows), args.batch_size)]
    labels = torch.tensor([inverse.get(r.get('label'), -1) for r in rows])
    log(f'{len(rows)} {args.role} rows, {len(batches)} batches, ks={ks}')

    def truncated(sae, l, x, k):
        """Top-k reconstruction (k=None: all coordinates); no error term."""
        z = sae.encode(x)
        if k is not None and k < z.shape[-1]:
            score = z * dnorm[l]
            thr = score.topk(k, dim=-1).values[..., -1:]
            z = torch.where((score >= thr) & (z > 0), z, torch.zeros_like(z))
        return sae.decode(z)

    # ------------------------------------------------------------ reconstruction / concentration
    levels = [None] + ks
    stats = {l: {'sse': {str(k): 0. for k in levels}, 'n': 0, 'sum': None, 'sumsq': 0., 'l0': [], 'need': {q: [] for q in QUANTILES}}
             for l in layers}
    with torch.no_grad():
        for batch in batches:
            cap = {}
            with contextlib.ExitStack() as st:
                for l in layers:
                    st.enter_context(output_hook(attention_module(model, l), lambda o, l=l: cap.__setitem__(l, o.detach())))
                model(**batch)
            mask = batch['attention_mask'].bool()
            for l in layers:
                x = cap[l][mask]                                   # [N, 768] valid tokens
                s = stats[l]
                s['n'] += x.shape[0]
                s['sum'] = x.double().sum(0) if s['sum'] is None else s['sum'] + x.double().sum(0)
                s['sumsq'] += float(x.double().square().sum())
                z = saes[l].encode(x)
                s['l0'].append((z > 0).sum(-1).float().cpu())
                for i in range(0, x.shape[0], args.chunk):
                    c = (z[i:i + args.chunk] * dnorm[l]).sort(dim=-1, descending=True).values
                    # cumsum has no deterministic CUDA kernel (deterministic mode is on): do it on CPU
                    cum = c.double().cpu().cumsum(-1); tot = cum[:, -1:].clamp_min(1e-12)
                    for q in QUANTILES:
                        s['need'][q].append(((cum < q * tot).sum(-1) + 1).float().cpu())
                for k in levels:
                    rec = truncated(saes[l], l, x, k)
                    s['sse'][str(k)] += float((x - rec).double().square().sum())
    recon = {}
    for l in layers:
        s = stats[l]
        total = s['sumsq'] - float(s['sum'].square().sum()) / s['n']
        l0 = torch.cat(s['l0'])
        qq = quality.get(l, {}).get('quality', {})
        recon[l] = {'tokens': s['n'], 'l0_mean': float(l0.mean()), 'l0_median': float(l0.median()),
                    've': {k: 1 - v / total for k, v in s['sse'].items()},
                    'features_for_mass': {f'{int(q * 100)}%': {'median': float(torch.cat(s['need'][q]).median()),
                                                               'p90': float(torch.cat(s['need'][q]).quantile(.9))} for q in QUANTILES},
                    'sae_quality_json': {'l0': qq.get('l0'), 've': (qq.get('reconstruction') or {}).get('variance_explained')},
                    'checkpoint': ckpt[l]}
        log(f"L{l:02d}: L0 {recon[l]['l0_mean']:.0f} | features for 50/90/99% mass "
            + '/'.join(f"{recon[l]['features_for_mass'][f'{int(q * 100)}%']['median']:.0f}" for q in QUANTILES)
            + ' | VE ' + ' '.join(f'k={k}:{recon[l]["ve"][str(k)]:.3f}' for k in levels))

    # ------------------------------------------------------------ behaviour
    def logits(spliced, k):
        res = []
        with torch.no_grad():
            for batch in batches:
                with contextlib.ExitStack() as st:
                    for l in spliced:
                        st.enter_context(output_hook(attention_module(model, l), lambda o, l=l: truncated(saes[l], l, o, k)))
                    res.append(model(**batch).logits.detach().cpu())
        return torch.cat(res)

    clean = logits([], None)
    pred = clean.argmax(-1); logp = F.log_softmax(clean, -1); m0 = margin(clean, pred)
    lab = labels >= 0
    ce0 = F.cross_entropy(clean[lab], labels[lab], reduction='none') if lab.any() else None

    def compare(alt):
        kl = (logp.exp() * (logp - F.log_softmax(alt, -1))).sum(-1)
        r = {'agreement': float((alt.argmax(-1) == pred).float().mean()), 'kl_mean': float(kl.mean()),
             'abs_margin_change_median': float((margin(alt, pred) - m0).abs().median())}
        if ce0 is not None:
            r['ce_change'] = float((F.cross_entropy(alt[lab], labels[lab], reduction='none') - ce0).mean())
        return r
    behaviour = {'single': {}, 'stacks': {}}
    for l in layers:
        behaviour['single'][l] = {str(k): compare(logits([l], k)) for k in levels}
    for s in stacks:
        behaviour['stacks'][stack_name(s)] = {str(k): compare(logits(s, k)) for k in levels}
        log(f"{stack_name(s)}: " + ' '.join(f"k={k}: agree {behaviour['stacks'][stack_name(s)][str(k)]['agreement']:.3f} "
                                            f"KL {behaviour['stacks'][stack_name(s)][str(k)]['kl_mean']:.4f}" for k in levels))
    write_json(out / 'results.json', {'reconstruction': recon, 'behaviour': behaviour, 'ks': ks, 'rows': len(rows), 'role': args.role,
               'meaning': {'k': 'per token only the top-k features by |z_f|*||d_f|| are kept; None = all (the SAE as is)',
                           'features_for_mass': 'features needed per token to reach that share of sum_f |z_f| ||d_f||',
                           'error_policy': 'no error term anywhere in this diagnostic'}})

    f = lambda v, d=3: '—' if v is None else f'{v:.{d}f}'
    kh = ' | '.join(f'k={k}' for k in ks)
    lines = ['# SAE effective sparsity', '', f'Run `{args.run_id}`, role `{args.role}` ({len(rows)} rows). Top-k per token by '
             '|z_f|·||d_f||; no error term.', '', '## Reconstruction (VE) and concentration', '',
             f'| layer | L0 | feat. for 50% | 90% | 99% | VE all | {kh} | sae_quality VE | same ckpt |',
             '|---|---|---|---|---|---|' + '---|' * len(ks) + '---|---|']
    for l in layers:
        r = recon[l]; fm = r['features_for_mass']
        lines.append(f"| L{l} | {r['l0_mean']:.0f} | {fm['50%']['median']:.0f} | {fm['90%']['median']:.0f} | {fm['99%']['median']:.0f} | "
                     f"{f(r['ve']['None'])} | " + ' | '.join(f(r['ve'][str(k)]) for k in ks) +
                     f" | {f(r['sae_quality_json']['ve'])} | {r['checkpoint']['same_checkpoint']} |")
    for title, block in [('Single-layer splice: prediction agreement / KL', {f'L{l}': v for l, v in behaviour['single'].items()}),
                         ('Simultaneous stacks: prediction agreement / KL', behaviour['stacks'])]:
        lines += ['', f'## {title}', '', f'| splice | all | {kh} |', '|---|---|' + '---|' * len(ks)]
        for name, v in block.items():
            lines.append(f'| {name} | ' + ' | '.join(f"{v[str(k)]['agreement']:.3f} / {v[str(k)]['kl_mean']:.4f}" for k in levels) + ' |')
    lines += ['', 'Reading: if a modest k (e.g. 64-128) keeps VE >= 0.9 and agreement ~1 in the stacks, the top-k truncated',
              'dictionary is an honest effective sparse code (report L0 and use top-k downstream); if thousands are needed,',
              'retraining with a stronger sparsity penalty / TopK SAE is required.']
    (out / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    log(f'COMPLETE -> {ws.rel(out)}/summary.md')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--workspace-root', default='.')
    p.add_argument('--sae-set', default=None, help='TopK set under results/bert_topk/bert_sst2/ (e.g. topk_k32_x16); outputs then go inside that set; default = original SAEs')
    p.add_argument('--run-id', required=True, help='folder under SFC-ALTI/results/circuit/bert_sst2/sae_effective_sparsity/')
    p.add_argument('--ks', type=int, nargs='+', default=[16, 32, 64, 128, 256, 512, 1024, 2048])
    p.add_argument('--stacks', default='9-11,6-11,0-11')
    p.add_argument('--role', default='test', help='data_partitions role (test = held-out, labelled)')
    p.add_argument('--max-samples', type=int, default=200)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--chunk', type=int, default=256, help='tokens per sort chunk (memory)')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--threads', type=int, default=4)
    run(p.parse_args())


if __name__ == '__main__':
    main()
