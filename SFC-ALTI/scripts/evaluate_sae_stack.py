#!/usr/bin/env python3
"""Stage 0: SAE quality when SEVERAL layers are spliced at the same time.

For a stack S of layers, every layer in S has its attention.output.LayerNorm
output replaced by the SAE reconstruction D(E(h)) simultaneously (error terms
dropped).  Against the unmodified model on the same inputs it reports

  * prediction agreement (argmax unchanged),
  * KL(p_clean || p_spliced) and the change of the original-class margin,
  * cross entropy / accuracy on labelled rows and their change,
  * CE / KL recovered relative to mean-ablating the SAME layers
    (1 = as good as the clean model, 0 = no better than the mean).

Default stacks: every single layer (cross-check with sae_quality.json) and the
top-down suffixes {11}, {10,11}, ..., {0..11} (the layer ranges a circuit that
starts at layer k replaces when it drops the error term).

Nothing is trained or overwritten: SAEs are loaded read-only (hash checked) from
results/bert/bert_sst2/checkpoints; outputs go to
results/circuit/bert_sst2/sae_stack_quality/<run-id>/.

Run from the workspace root (the folder holding SFC-ALTI/):
    python SFC-ALTI/scripts/evaluate_sae_stack.py --run-id stack_v1
"""
import argparse
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_module_circuit import Workspace, read   # noqa: E402  (existing helpers, reused)

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')


def parse_stacks(spec, n_layers):
    """'single' | 'suffix' | 'all' | 'a-b' | 'a', comma separated; duplicates removed, order kept."""
    out = []
    last = n_layers - 1
    for token in [t.strip() for t in spec.split(',') if t.strip()]:
        if token == 'single':
            out += [[l] for l in range(n_layers)]
        elif token == 'suffix':
            out += [list(range(k, n_layers)) for k in range(last, -1, -1)]
        elif token == 'all':
            out.append(list(range(n_layers)))
        elif '-' in token:
            a, b = (int(x) for x in token.split('-'))
            if not 0 <= a <= b <= last:
                raise ValueError(f'bad layer range {token}')
            out.append(list(range(a, b + 1)))
        else:
            l = int(token)
            if not 0 <= l <= last:
                raise ValueError(f'bad layer {token}')
            out.append([l])
    seen, unique = set(), []
    for s in out:
        if tuple(s) not in seen:
            seen.add(tuple(s)); unique.append(s)
    return unique


def stack_name(layers):
    return f'L{layers[0]}' if len(layers) == 1 else f'L{layers[0]}-{layers[-1]}' if layers == list(range(layers[0], layers[-1] + 1)) \
        else 'L' + '+'.join(map(str, layers))


def run(args):
    ws = Workspace(args.workspace_root)
    sys.path.insert(0, str(ws.project))
    import contextlib
    import numpy as np
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(args.threads)
    from sfc_alti.circuit_graph import write_json, digest
    from sfc_alti.model_loader import load_model, encode
    from sfc_alti.topk_sae import load_any_sae as load_sae, completion_path, quality_path, sae_set_root
    from sfc_alti.sae_hooks import attention_module, output_hook, assert_frozen, margin
    from sfc_alti.io_utils import canonical_hash, bootstrap_ci
    from sfc_alti.bert_module_graph import disable_tf32
    disable_tf32()

    # TopK sets keep every derived result inside their own root (results/bert_topk/...); original SAEs as before
    out = (sae_set_root(ws.base, args.sae_set) / 'sae_stack_quality' / args.run_id) if args.sae_set else ws.circuit_base / 'sae_stack_quality' / args.run_id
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
    n_layers = 12
    stacks = parse_stacks(args.stacks, n_layers)
    needed = sorted({l for s in stacks for l in s})
    completions = {}
    for l in needed:
        path = completion_path(ws.base, cfg, l, args.sae_set)
        if not path.exists():
            raise SystemExit(f'{ws.rel(path)} missing: no SAE for layer {l} (nothing is trained here)')
        c = read(path)
        if c['layer'] != l or c['hook'] != 'attention.output.LayerNorm':
            raise SystemExit(f'SAE mapping mismatch at layer {l}: {c["layer"]} {c["hook"]}')
        completions[l] = c
    quality = {q['layer']: q for q in read(quality_path(ws.base, args.sae_set))}
    from sfc_alti.result_paths import result_path

    def same_checkpoint(q, completion):
        """True/False by SHA-256 of the file sae_quality.json points to; None if that file is absent."""
        path = result_path(ws.project / q.get('best_checkpoint', ''))
        return digest(path) == completion['checkpoint_sha256'] if path.is_file() else None
    partitions = read(ws.base / 'data_partitions.json')
    identity = {'run_id': args.run_id, 'sae_set': args.sae_set, 'stacks': stacks, 'roles': args.roles, 'max_samples': args.max_samples,
                'mean_role': args.mean_role, 'mean_rows': args.mean_rows, 'batch_size': args.batch_size, 'device': device,
                'sae': {l: c['checkpoint_sha256'] for l, c in completions.items()},
                'model_weights_sha256': manifest['model']['weights_sha256'],
                'data_partitions_sha256': digest(ws.base / 'data_partitions.json'),
                'code_sha256': digest(Path(__file__).resolve())}
    key = canonical_hash(identity)
    if (out / 'config.json').exists() and read(out / 'config.json')['identity'] != key:
        raise SystemExit('configuration or code changed: use a fresh --run-id')
    write_json(out / 'config.json', identity | {'identity': key})
    if (out / 'complete.json').exists():
        log('already complete'); return

    model, tokenizer, meta = load_model(cfg)
    assert_frozen(model)
    assert meta['weights_sha256'] == manifest['model']['weights_sha256'], 'model weights differ from manifest'
    log(f'loading {len(completions)} SAEs (read-only, hash checked) on {device}')
    saes = {l: load_sae(c, meta, device) for l, c in completions.items()}
    inverse = {v: k for k, v in meta['class_to_dataset_label'].items()}   # dataset label -> model class

    def eligible(rows):
        return [r for r in rows if len(tokenizer.encode(r['text'])) <= cfg['max_length']]

    def batches(rows):
        for i in range(0, len(rows), args.batch_size):
            chunk = rows[i:i + args.batch_size]
            yield chunk, encode(tokenizer, [r['text'] for r in chunk], cfg, device)

    # ---------------------------------------------------------------- mean-ablation reference
    mean_rows = [r for r in eligible(partitions.get(args.mean_role, [])) if r.get('label') is not None][:args.mean_rows]
    if len(mean_rows) < min(args.mean_rows, 32):
        raise SystemExit(f'only {len(mean_rows)} rows for the mean reference in role {args.mean_role}')
    sums = {l: torch.zeros(model.config.hidden_size, dtype=torch.float64, device=device) for l in needed}
    count = 0
    with torch.no_grad():
        for chunk, batch in batches(mean_rows):
            mask = batch['attention_mask'].bool()
            captured = {}
            with contextlib.ExitStack() as stack:
                for l in needed:
                    stack.enter_context(output_hook(attention_module(model, l),
                                                    lambda o, l=l: captured.__setitem__(l, o.detach())))
                model(**batch)
            for l in needed:
                sums[l] += captured[l][mask].double().sum(0)
            count += int(mask.sum())
    means = {l: (s / count).float() for l, s in sums.items()}
    log(f'mean reference: {len(mean_rows)} {args.mean_role} rows, {count} tokens')

    def forward(batch, layers, mode):
        with contextlib.ExitStack() as stack:
            for l in layers:
                if mode == 'sae':
                    fn = lambda o, s=saes[l]: s(o)
                elif mode == 'mean':
                    fn = lambda o, m=means[l]: m.expand_as(o).clone()
                elif mode == 'noop':
                    fn = lambda o, s=saes[l]: s(o) + (o - s(o))
                else:
                    raise ValueError(mode)
                stack.enter_context(output_hook(attention_module(model, l), fn))
            return model(**batch).logits.detach()

    results = {'roles': {}, 'meaning': {
        'agreement': 'argmax(spliced) == argmax(clean), over every evaluated row',
        'kl': 'KL(softmax(clean) || softmax(spliced)), nats, per row',
        'margin_change': 'margin of the ORIGINAL predicted class, spliced - clean',
        'ce_recovered': '(CE_mean - CE_sae) / (CE_mean - CE_clean): 1 = clean, 0 = mean ablation of the same layers',
        'kl_recovered': '1 - KL_sae / KL_mean',
        'error_policy': 'reconstruction only; SAE error terms are NOT restored'}}
    with torch.no_grad():
        for role in args.roles:
            rows = eligible(partitions.get(role, []))[:args.max_samples]
            if not rows:
                log(f'role {role}: no rows'); continue
            labels = torch.tensor([inverse.get(r.get('label'), -1) if r.get('label') in inverse else -1 for r in rows])
            labelled = labels >= 0
            clean = torch.cat([forward(b, [], 'sae').cpu() for _, b in batches(rows)])
            noop = torch.cat([forward(b, needed, 'noop').cpu() for _, b in batches(rows[:args.batch_size])])
            noop_err = float((noop - clean[:len(noop)]).abs().max())
            pred = clean.argmax(-1)
            logp = F.log_softmax(clean, -1)
            m_clean = margin(clean, pred)
            ce_clean_rows = F.cross_entropy(clean[labelled], labels[labelled], reduction='none') if labelled.any() else None
            role_res = {'rows': len(rows), 'labelled_rows': int(labelled.sum()),
                        'clean_accuracy': float((pred[labelled] == labels[labelled]).float().mean()) if labelled.any() else None,
                        'clean_ce': float(ce_clean_rows.mean()) if labelled.any() else None,
                        'noop_max_abs_logit_error': noop_err, 'noop_passed': noop_err <= 1e-3, 'stacks': {}}
            log(f'role {role}: {len(rows)} rows ({int(labelled.sum())} labelled), noop max |dlogit|={noop_err:.2e}')
            for layers in stacks:
                name = stack_name(layers)
                rec = {'layers': layers}
                for mode in ['sae', 'mean']:
                    alt = torch.cat([forward(b, layers, mode).cpu() for _, b in batches(rows)])
                    kl = (logp.exp() * (logp - F.log_softmax(alt, -1))).sum(-1)
                    agree = (alt.argmax(-1) == pred).float()
                    dm = margin(alt, pred) - m_clean
                    r = {'agreement': float(agree.mean()), 'agreement_ci': bootstrap_ci(agree.numpy(), seed=0),
                         'kl_mean': float(kl.mean()), 'kl_median': float(kl.median()),
                         'margin_change_mean': float(dm.mean()), 'margin_change_median': float(dm.median()),
                         'abs_margin_change_median': float(dm.abs().median()),
                         'relative_margin_change_median': float((dm / m_clean.abs().clamp_min(1e-6)).median())}
                    if labelled.any():
                        ce_rows = F.cross_entropy(alt[labelled], labels[labelled], reduction='none')
                        r.update(ce=float(ce_rows.mean()), ce_change=float((ce_rows - ce_clean_rows).mean()),
                                 ce_change_ci=bootstrap_ci((ce_rows - ce_clean_rows).numpy(), seed=0),
                                 accuracy=float((alt.argmax(-1)[labelled] == labels[labelled]).float().mean()))
                        r['accuracy_change'] = r['accuracy'] - role_res['clean_accuracy']
                    rec[mode] = r
                s, m = rec['sae'], rec['mean']
                if 'ce' in s:
                    den = m['ce'] - role_res['clean_ce']
                    rec['ce_recovered'] = (m['ce'] - s['ce']) / den if abs(den) > 1e-6 else None
                rec['kl_recovered'] = 1 - s['kl_mean'] / m['kl_mean'] if m['kl_mean'] > 1e-9 else None
                if len(layers) == 1 and layers[0] in quality:
                    q = quality[layers[0]]
                    qq = q.get('quality', q)            # metrics are nested under 'quality'
                    rec['sae_quality_json'] = {k: qq.get(k) for k in ['prediction_agreement', 'ce_change', 'samples', 'l0', 'alive_features']}
                    rec['sae_quality_json']['variance_explained'] = (qq.get('reconstruction') or {}).get('variance_explained')
                    rec['sae_quality_json']['same_checkpoint'] = same_checkpoint(q, completions[layers[0]])
                role_res['stacks'][name] = rec
                log(f"  {role} {name:>7}: agree {s['agreement']:.3f}  KL {s['kl_mean']:.4f}  "
                    f"dCE {s.get('ce_change', float('nan')):+.4f}  CE-rec {rec.get('ce_recovered') if rec.get('ce_recovered') is None else round(rec['ce_recovered'], 3)}"
                    f"  (mean-abl agree {m['agreement']:.3f})")
            results['roles'][role] = role_res
    write_json(out / 'results.json', results)
    lines = ['# SAE stack splicing quality', '',
             f'Run `{args.run_id}`; error terms dropped in every spliced layer; mean ablation of the same layers as the floor.', '']
    for role, rr in results['roles'].items():
        lines += [f'## role `{role}` ({rr["rows"]} rows, {rr["labelled_rows"]} labelled; clean acc {rr["clean_accuracy"]}, '
                  f'clean CE {rr["clean_ce"]}; no-op gate {"passed" if rr["noop_passed"] else "FAILED"})', '',
                  '| stack | agreement | KL | ΔCE | acc | CE recovered | KL recovered | mean-abl agreement | L0 (sae_quality) | same ckpt |',
                  '|---|---|---|---|---|---|---|---|---|---|']
        fmt = lambda v, d=3: '—' if v is None else f'{v:.{d}f}'
        for name, rec in rr['stacks'].items():
            s, m = rec['sae'], rec['mean']
            lines.append(f"| {name} | {fmt(s['agreement'])} | {fmt(s['kl_mean'], 4)} | {fmt(s.get('ce_change'), 4)} | "
                         f"{fmt(s.get('accuracy'))} | {fmt(rec.get('ce_recovered'))} | {fmt(rec.get('kl_recovered'))} | {fmt(m['agreement'])} | "
                         f"{fmt((rec.get('sae_quality_json') or {}).get('l0'), 0)} | {(rec.get('sae_quality_json') or {}).get('same_checkpoint', '—')} |")
        lines.append('')
    (out / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    write_json(out / 'complete.json', {'identity': key, 'artifacts': {p: digest(out / p) for p in ['results.json', 'summary.md', 'config.json']}})
    log(f'COMPLETE -> {ws.rel(out)}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--workspace-root', default='.')
    p.add_argument('--sae-set', default=None, help='TopK set under results/bert_topk/bert_sst2/ (e.g. topk_k32_x16); outputs then go inside that set; default = original SAEs')
    p.add_argument('--run-id', required=True, help='folder under SFC-ALTI/results/circuit/bert_sst2/sae_stack_quality/')
    p.add_argument('--stacks', default='single,suffix', help="comma list of: single, suffix, all, a-b, a")
    p.add_argument('--roles', nargs='+', default=['test', 'validation'],
                   help="data_partitions roles to evaluate (test = held-out GLUE validation, labelled)")
    p.add_argument('--max-samples', type=int, default=100000)
    p.add_argument('--mean-role', default='train', help='rows used for the per-layer mean (mean-ablation floor)')
    p.add_argument('--mean-rows', type=int, default=512)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--threads', type=int, default=4)
    run(p.parse_args())


if __name__ == '__main__':
    main()
