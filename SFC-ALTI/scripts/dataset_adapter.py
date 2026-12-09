#!/usr/bin/env python3
"""Run the existing BERT-SST2 TopK scripts on another dataset (IMDB) without editing them.

    python SFC-ALTI/scripts/dataset_adapter.py --dataset imdb [--align-steps-with-sst2] <tool> [tool arguments ...]

tools: train_topk_sae, evaluate_sae_stack, topk_concept_pipeline, run_circuit_graph, run_token_test1000
(run from the workspace root, exactly like the SST-2 commands).  --dataset sst2 runs the tool unchanged.

The SST-2 files are imported, never modified (their code hashes, recorded in every SST-2 identity /
status file, stay valid).  activate() changes inputs and outputs only:

  base run directory     BASE / Workspace.base / wf.RUN  -> results / bert_topk / bert_<dataset>
                         (the TopK root derived by sae_set_root is the same directory: one root per dataset)
  ALTI baseline (M1)     wf.OLD -> <base>/official_protocol/first_1000_test/original_alti
                         (scripts/official_alti_dataset.py; same file layout as the SST-2 baseline)
  evaluation rows        test_rows / build_rows 'test' -> eval_rows_official.json (frozen at prepare:
                         IMDB test rows 0-999 in original order, > 200 tokens skipped, no refill)
  development rows       build_rows 'dev' / 'confirmation' -> dev_pool.json (frozen at prepare)
  official evaluator     dataset label 'imdb' (aupc file names bert_imdb_*; the evaluator reads the
                         first text column either way, so Comp/Suff are unaffected)
  SAE corpus             train_topk_sae.build_corpus: datasets.load_dataset('imdb') answered with the
                         pinned parquet files of the earlier IMDB runs (sha256 checked); recipe unchanged
  report labels          'GLUE SST-2 test first 1000' -> IMDB protocol label (text only)

Engineering option (no algorithmic change): --align-steps-with-sst2 sets train_topk_sae --epochs so
that the step count equals the SST-2 step count of the same layer / k / expansion (the larger IMDB
corpus would otherwise get more optimisation steps at the default 20 epochs).
"""
import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from sfc_alti import dataset_profile as P      # noqa: E402

TOOLS = ['train_topk_sae', 'evaluate_sae_stack', 'topk_concept_pipeline', 'run_circuit_graph', 'run_token_test1000']
STATE = {}
_PINNED = {}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_pinned(dataset):
    """DatasetDict(train, test) from the pinned parquet files of the earlier IMDB runs (same call and file
    order as Notebook 14), every file checked against its recorded sha256."""
    if dataset in _PINNED:
        return _PINNED[dataset]
    from datasets import load_dataset
    prof = P.profile(dataset)
    src_path = ROOT / prof['sources_json']
    source = json.loads(src_path.read_text())[dataset]
    files = {split: [r['path'] for name, r in source['local_files'].items() if f'/{split}-' in name] for split in ('train', 'test')}
    checked = {}
    for name, rec in source['local_files'].items():
        if any(f'/{s}-' in name for s in ('train', 'test')):
            got = sha256(rec['path'])
            if got != rec['sha256']:
                raise ValueError(f'pinned dataset file changed: {rec["path"]}')
            checked[name] = got
    if not files['train'] or not files['test']:
        raise FileNotFoundError(f'no train/test parquet files listed in {src_path}')
    data = load_dataset('parquet', data_files=files, cache_dir=str(ROOT / 'cache' / 'datasets'))
    prov = dict(sources_json=str(src_path), files=files, sha256=checked,
                train_fingerprint=data['train']._fingerprint, test_fingerprint=data['test']._fingerprint)
    _PINNED[dataset] = (data, prov)
    return _PINNED[dataset]


@contextlib.contextmanager
def pinned_load_dataset(dataset):
    """datasets.load_dataset(<hf_path of the dataset>, split=...) -> pinned split; every other call unchanged."""
    import datasets
    from sfc_alti.config import DATASETS
    spec = DATASETS[dataset]
    data, _ = load_pinned(dataset)
    original = datasets.load_dataset

    def patched(path, *args, split=None, **kwargs):
        if path == spec['hf_path'] and not args and not kwargs and split in ('train', spec['test_split']):
            return data[split]
        return original(path, *args, split=split, **kwargs)
    datasets.load_dataset = patched
    try:
        yield
    finally:
        datasets.load_dataset = original


# ---------------------------------------------------------------------------- frozen rows
def read_rows(name):
    from sfc_alti.io_utils import read_json
    return read_json(STATE['base'] / name)


def eval_rows(tokenizer, eval_set='official'):
    """Frozen evaluation rows; tokenisation re-checked with the loaded tokenizer."""
    saved = read_rows(f'eval_rows_{eval_set}.json')
    rows = []
    for r in saved['included']:
        n = len(tokenizer(r['text'])['input_ids'])
        if n != r['token_count'] or n > P.MAX_LENGTH:
            raise ValueError(f"tokenisation of {r['sample_id']} differs from the frozen evaluation rows")
        rows.append(dict(sample_id=r['sample_id'], original_index=r['original_index'], text=r['text'], text_hash=r['text_hash'],
                         role='test', source=r['source']))
    return rows


def check_alignment(rows):
    from sfc_alti.io_utils import read_json
    old = read_json(STATE['old'] / 'sample_alignment.json')
    if [r['sample_id'] for r in rows] != [r['sample_id'] for r in old['included']]:
        raise ValueError('evaluation rows differ from the ALTI baseline alignment')


def build_rows(self):
    """topk_concept_pipeline.Pipeline.build_rows with the frozen IMDB rows (same roles and rules)."""
    a, tok, L = self.args, self.tokenizer, self.cfg['max_length']
    fits = lambda t: len(tok(t)['input_ids']) <= L
    reference = [r for r in self.parts['validation'] if fits(r['text'])][:a.reference_samples]
    pool = read_rows('dev_pool.json')
    # concept development rows are unlabelled in SST-2 (GLUE validation text only): same fields here
    dev = [{k: r[k] for k in ('sample_id', 'original_index', 'text', 'text_hash', 'role', 'source')} for r in pool['dev'][:a.dev_samples]]
    confirmation = [{k: r[k] for k in ('sample_id', 'original_index', 'text', 'label', 'text_hash', 'role', 'source')} for r in pool['confirmation']]
    if len(dev) < a.dev_samples:
        raise RuntimeError(f'only {len(dev)} development rows')
    if len(confirmation) != a.confirmation_samples:
        raise RuntimeError(f'frozen confirmation set has {len(confirmation)} rows, --confirmation-samples is {a.confirmation_samples}')
    if not all(fits(r['text']) for r in dev + confirmation):
        raise ValueError('a frozen development row exceeds max_length')
    formal = eval_rows(tok)
    check_alignment(formal)
    if {r['text_hash'] for r in dev} & {r['text_hash'] for r in confirmation}:
        raise ValueError('development and confirmation overlap')
    used = {r['text_hash'] for rows in self.parts.values() for r in rows}
    if used & ({r['text_hash'] for r in dev} | {r['text_hash'] for r in confirmation}):
        raise ValueError('development / confirmation rows overlap data_partitions')
    return dict(reference=reference, discovery=self.parts['discovery'], causal_validation=self.parts['causal_validation'],
                dev=dev, confirmation=confirmation, test=formal)


def protocol_label():
    return f"{STATE['dataset'].upper()} official test protocol (rows 0-999, > 200 tokens skipped)"


def fix_text(path, pairs):
    path = Path(path)
    if path.exists():
        text = path.read_text(encoding='utf-8')
        for a, b in pairs:
            text = text.replace(a, b)
        path.write_text(text, encoding='utf-8')


# ---------------------------------------------------------------------------- memory-lean prune (engineering only)
class EdgeList:
    """Kept edges of attribution_graph.prune, stored as tensors (sorted, cut).  Indexing / slicing / iteration give the
    same tuples as the original list: (score, target layer or 'out', target index, source index, signed weight)."""
    def __init__(self, score, layer, tgt, src, w):
        self.score, self.layer, self.tgt, self.src, self.w = score, layer, tgt, src, w

    def __len__(self):
        return len(self.score)

    @staticmethod
    def _tuples(score, layer, tgt, src, w):
        return [(v, 'out' if l < 0 else l, t, s, x) for v, l, t, s, x in zip(score.tolist(), layer.tolist(), tgt.tolist(), src.tolist(), w.tolist())]

    def __getitem__(self, k):
        if isinstance(k, slice):
            return self._tuples(self.score[k], self.layer[k], self.tgt[k], self.src[k], self.w[k])
        n = len(self)
        k = k + n if k < 0 else k
        if not 0 <= k < n:
            raise IndexError(k)
        return self._tuples(*(x[k:k + 1] for x in (self.score, self.layer, self.tgt, self.src, self.w)))[0]

    def __iter__(self):
        for i in range(0, len(self), 1 << 20):
            yield from self[i:i + (1 << 20)]


def prune_lowmem(g, infl, node_threshold=.8, edge_threshold=.98):
    """attribution_graph.prune with the candidate edges held in tensors instead of a Python list of tuples.

    Same result, bit for bit: the node selection is the original code; the candidate edges are the same values in the
    same order (out edges, then layers 0..L-1, each in row-major nonzero order); a stable descending sort keeps the
    original order of ties (as list.sort(key=-score)); the cut uses the sequential float64 prefix sums that the
    original loop accumulates (CPU cumsum is sequential; Python 3.10 sum() is plain sequential addition).
    Reason (2026-11-11): on long IMDB rows the tuple list reached > 70 GB at node threshold 0.95 and the process was
    killed at the 80 GB container limit.  Checked against the original on random and real graphs (tests, deployment record)."""
    import torch
    from sfc_alti.attribution_graph import _normalise
    # ---- node selection: verbatim from attribution_graph.prune
    flat = torch.cat([f.cpu() for f in infl['feature']]) if sum(g.n_feat) else torch.zeros(0, dtype=torch.float64)
    keep_cpu = [torch.zeros(n, dtype=torch.bool) for n in g.n_feat]
    if len(flat) and float(flat.sum()) > 0:
        order = flat.argsort(descending=True, stable=True)
        csum = flat[order].cumsum(0)
        need = int((csum < node_threshold * float(flat.sum())).sum()) + 1
        chosen = order[:min(need, len(order))]
        offs = [0]
        for n in g.n_feat:
            offs.append(offs[-1] + n)
        for l in range(g.L):
            keep_cpu[l][chosen[(chosen >= offs[l]) & (chosen < offs[l + 1])] - offs[l]] = True
    keep = [k.to(g.out_w.device) for k in keep_cpu]
    # ---- candidate edges as tensors (same values, same order as the original list)
    dev = g.out_w.device
    a = g.out_w.abs()
    an = a / a.sum() if float(a.sum()) > 0 else a
    ok = torch.cat([keep[-1], torch.ones(g.T, dtype=torch.bool, device=dev)])
    j = (ok & (an > 0)).nonzero().squeeze(1)
    S, LY, TG, SR, WT = ([an[j].double().cpu()], [torch.full((len(j),), -1, dtype=torch.int16)], [torch.zeros(len(j), dtype=torch.int32)],
                         [j.to(torch.int32).cpu()], [g.out_w[j].double().cpu()])
    for l in range(g.L):
        tk = keep[l].nonzero().squeeze(1)
        if g.n_feat[l] == 0 or len(tk) == 0:
            continue
        sok = torch.ones(g.T, dtype=torch.bool, device=dev) if l == 0 else torch.cat([keep[l - 1], torch.ones(g.T, dtype=torch.bool, device=dev)])
        sidx = sok.nonzero().squeeze(1)
        sub = _normalise(g.W[l])[tk][:, sidx] * infl['feature'][l][tk].float()[:, None]
        nz = (sub > 0).nonzero()
        S.append(sub[nz[:, 0], nz[:, 1]].double().cpu())
        LY.append(torch.full((len(nz),), l, dtype=torch.int16))
        TG.append(tk[nz[:, 0]].to(torch.int32).cpu())
        SR.append(sidx[nz[:, 1]].to(torch.int32).cpu())
        WT.append(g.W[l][tk[nz[:, 0]], sidx[nz[:, 1]]].double().cpu())
        del sub, nz
    score = torch.cat(S); del S
    if len(score) == 0:
        return keep, EdgeList(score, torch.zeros(0, dtype=torch.int16), torch.zeros(0, dtype=torch.int32), torch.zeros(0, dtype=torch.int32), score)
    order = torch.sort(score, descending=True, stable=True).indices
    score = score[order]
    csum = score.cumsum(0)                      # sequential float64 accumulation (= the original acc / total)
    total = float(csum[-1])
    prev = torch.cat([torch.zeros(1, dtype=torch.float64), csum[:-1]])
    hit = (prev >= edge_threshold * total).nonzero()
    n = int(hit[0]) if len(hit) else len(score)
    del csum, prev
    idx = order[:n]
    return keep, EdgeList(score[:n].clone(), torch.cat(LY)[idx], torch.cat(TG)[idx], torch.cat(SR)[idx], torch.cat(WT)[idx])


# ---------------------------------------------------------------------------- activation
def activate(dataset, align_steps=False):
    """Redirect the SST-2 scripts to `dataset` (see module docstring).  'sst2' is a no-op."""
    if dataset == 'sst2':
        return
    prof = P.profile(dataset)
    base, old = P.base_dir(dataset, ROOT), P.alti_dir(dataset, 'official', ROOT)
    if not (base / 'manifest.json').exists():
        raise FileNotFoundError(f'{base}/manifest.json missing: run scripts/prepare_dataset_base.py --dataset {dataset} first')
    STATE.update(dataset=dataset, base=base, old=old, profile=prof, align_steps=align_steps)

    # -- engineering only (2026-11-11): memory-lean prune, bit-identical results (see prune_lowmem)
    from sfc_alti import attribution_graph as AG
    if not getattr(AG.prune, '_dataset_adapter', False):
        prune_lowmem._dataset_adapter = True
        prune_lowmem._original = AG.prune
        AG.prune = prune_lowmem

    import run_module_circuit as rmc

    class DatasetWorkspace(rmc.Workspace):
        def __init__(self, root):
            super().__init__(root)
            self.base = P.base_dir(dataset, self.project)
            self.circuit_base = self.base / 'circuit'          # only used without --sae-set

    # -- SAE training and stack quality
    import train_topk_sae as tts
    import evaluate_sae_stack as ess
    tts.Workspace = DatasetWorkspace
    ess.Workspace = DatasetWorkspace
    run0, build0 = tts.run, tts.build_corpus

    def run(args):
        STATE['train_args'] = args
        return run0(args)

    def build_corpus(ws, cfg, tokenizer, partitions, window, log):
        relabel = lambda x: log(str(x).replace('SST-2 sentences', f'{dataset.upper()} texts'))
        with pinned_load_dataset(dataset):
            seqs, prov = build0(ws, cfg, tokenizer, partitions, window, relabel)
        prov = dict(prov, task_dataset=dataset, task_source=load_pinned(dataset)[1])
        if STATE['align_steps']:
            from sfc_alti.io_utils import read_json
            args = STATE['train_args']
            ref = {}
            for l in (0, 11):
                p = (ROOT / 'results' / 'bert_topk' / 'bert_sst2' / f'topk_k{args.ks[0]}_x{args.expansion}' / 'checkpoints'
                     / f"layer_{l:02d}_{cfg['sae_hook']}" / 'complete.json')
                c = read_json(p)
                ref[l] = (c['training']['steps'], c['parameters']['batch_size'])
            if len(set(ref.values())) != 1 or ref[11][1] != args.batch_size:
                raise ValueError(f'SST-2 step budget is not uniform or the batch size differs: {ref}')
            target = ref[11][0]
            args.epochs = P.epochs_for_steps(target, prov['total_tokens'], args.batch_size)
            prov['step_budget'] = dict(rule='same optimisation steps x batch tokens as the SST-2 TopK SAE of the same k / expansion',
                                       sst2_steps=target, batch_size=args.batch_size, tokens=prov['total_tokens'], epochs=args.epochs)
            relabel(f"step budget aligned with SST-2: {target} steps x {args.batch_size} tokens -> --epochs {args.epochs:.6f} "
                    f"on {prov['total_tokens']} tokens")
        return seqs, prov
    tts.run, tts.build_corpus = run, build_corpus

    # -- Part 1 concept pipeline
    import sfc_concept_ig_workflow as wf
    import topk_concept_pipeline as tcp
    wf.RUN, wf.OLD = base, old
    if not getattr(wf.official_evaluate, '_dataset_adapter', False):
        evaluate0 = wf.official_evaluate

        def official_evaluate(ctx, row, methods, directory):
            if not hasattr(ctx, 'evaluation_dataset'):
                ctx.evaluation_dataset = STATE['dataset']
            return evaluate0(ctx, row, methods, directory)
        official_evaluate._dataset_adapter = True
        wf.official_evaluate = official_evaluate
    tcp.BASE = base
    tcp.Pipeline.build_rows = build_rows
    vctx0, report0 = tcp.Pipeline.validation_ctx, tcp.Pipeline.stage_report

    def validation_ctx(self, layers, out, rows):
        ctx = vctx0(self, layers, out, rows)
        ctx.config['model'] = f'bert_{dataset}'
        ctx.evaluation_dataset, ctx.baseline_dir = dataset, old
        return ctx

    def stage_report(self):
        report0(self)
        fix_text(self.out / 'comparison.md', [('GLUE SST-2 test first 1000', protocol_label())])
    tcp.Pipeline.validation_ctx, tcp.Pipeline.stage_report = validation_ctx, stage_report

    # -- Part 2 graphs (Stage A) and the confirmatory evaluation
    import run_circuit_graph as rcg
    import run_token_test1000 as rtt
    rcg.BASE = base

    def cg_test_rows(self):
        rows = eval_rows(self.tokenizer)
        check_alignment(rows)
        return rows[:self.args.formal_limit] if self.args.formal_limit else rows
    rcg.Runner.test_rows = cg_test_rows

    rtt.BASE = base
    # engineering only (2026-11-12): the identity check compares the saved JSON (lists) with METHOD_TABLE / HYP
    # (tuples), so a second run of the same --run-id always failed ("identity.json differs"); same content as lists.
    # Both tables are only unpacked / iterated, so behaviour is unchanged.
    rtt.METHOD_TABLE[:] = [list(r) for r in rtt.METHOD_TABLE]
    rtt.HYP[:] = [list(r) for r in rtt.HYP]

    def tt_test_rows(self):
        rows = eval_rows(self.tokenizer)
        check_alignment(rows)
        return rows
    rtt.Runner.test_rows = tt_test_rows
    rtt.PREREG[:] = [s.replace('Data: GLUE SST-2 test first 1000 (rows of Part 1 and Stage A)',
                               f'Data: {protocol_label()} (rows of Part 1 and Stage A)') for s in rtt.PREREG]
    report_test0 = rtt.Runner.stage_report_test

    def stage_report_test(self):
        report_test0(self)
        n_dev = None
        rows_json = self.set_dir / 'token_sources' / self.args.dev_source / 'rows.json'
        if rows_json.exists():
            n_dev = len(json.loads(rows_json.read_text())['rows'])
        fix_text(self.out / 'report' / 'summary.md',
                 [('# SST-2 test 1000: confirmatory evaluation', f'# {dataset.upper()} test (official protocol): confirmatory evaluation'),
                  ('textattack/bert-base-uncased-SST-2 (manifest)', f"{prof['checkpoint']} (manifest)"),
                  ('data rows (GLUE test first 1000: rows, order, tokenisation, max_length)',
                   f'data rows ({protocol_label()}: rows, order, tokenisation, max_length)'),
                  ('## Development (240 rows) vs test', f'## Development ({n_dev} rows) vs test' if n_dev else '## Development vs test')])
    rtt.Runner.stage_report_test = stage_report_test


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, add_help=True)
    p.add_argument('--dataset', required=True, choices=['sst2'] + sorted(P.PROFILES))
    p.add_argument('--align-steps-with-sst2', action='store_true', help='train_topk_sae only: same step count as the SST-2 SAE')
    p.add_argument('tool', choices=TOOLS)
    p.add_argument('rest', nargs=argparse.REMAINDER)
    a = p.parse_args()
    if a.align_steps_with_sst2 and a.tool != 'train_topk_sae':
        p.error('--align-steps-with-sst2 applies to train_topk_sae only')
    activate(a.dataset, a.align_steps_with_sst2)
    import importlib
    module = importlib.import_module(a.tool)
    sys.argv = [str(ROOT / 'scripts' / f'{a.tool}.py')] + a.rest
    module.main()


if __name__ == '__main__':
    main()
