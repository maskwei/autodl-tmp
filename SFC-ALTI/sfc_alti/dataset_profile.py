"""Dataset profiles: run the frozen BERT-SST2 TopK workflow on another dataset (IMDB).

Pure helpers (paths, evaluation rows, development-pool split, step budget); no torch / numpy at
import time, so the rules can be unit-tested anywhere.  Methods and hyper-parameters are NOT
defined here: every scientific step still runs the existing SST-2 code (scripts/dataset_adapter.py
only redirects its input/output paths and data rows).

Layout (new directories only; SST-2 results are never written).  Everything of a dataset lives in ONE root,
results / bert_topk / bert_<dataset>/ (decided 2026-11-11):
  <root>/                 base: manifest.json, data_partitions.json, dev_pool.json, eval_rows_<set>.json,
                          data_protocol.json, model_check.json, train_log.txt,
                          official_protocol/<folder>/original_alti/  (ALTI baseline, M1)
  <root>/<set>/           TopK SAEs and every downstream result (same layout as SST-2)
The base IS the root: the SST-2 scripts derive the TopK root as base.parents[1] / 'bert_topk' / base.name
(topk_sae.sae_set_root), which for <root> is <root> itself.
(Written with spaces on purpose: scripts/migrate_bert_results.py rewrites the slash-joined literal,
including the bert_topk root; no new file contains it, see tests/test_dataset_profile.py.)
"""
import hashlib
import math
from pathlib import Path
import re

PROJECT = Path(__file__).resolve().parents[1]
MAX_LENGTH = 200                     # ALTI attributions.py:114 / aupc.py:61 (--max-len 200); SST-2 manifest max_length
SEED = 42

# Model of the earlier IMDB experiments (old SAE; max512 N=1000 and skip200 N=371), recorded in
# notebooks/bert_imdb_only/14_BERT_IMDB_Only_SFC_Concept_IG.ipynb (cell 1) and CODE_REUSE_AUDIT.md;
# it is also the checkpoint of the ALTI repository's --model bert IMDB branch
# (transformer-contributions/src/utils_contributions.py:95-96).
IMDB = dict(
    dataset='imdb',
    checkpoint='textattack/bert-base-uncased-imdb',
    revision='c70b9f391af2067f7eff69a03940218bba9b8d39',
    weights_sha256='70933b4c724a76bba02facda476d1c598bf45007cce0d9e20b31f79b9210671d',
    model_fingerprint='fd82ba828545cf1e6689bfe0866d67ffdc26136dd2f34b8463ebff9c1e6ef7b6',
    class_to_dataset_label={0: 0, 1: 1},
    # pinned parquet files (path + sha256) used by the earlier IMDB runs; dataset provenance only
    sources_json='results/bert/bert_sst2_mixed_sst2_imdb_yelp_wikitext2/dataset_sources.json',
    test_size=25000,
    test_negative_block=(0, 12500),          # HF imdb test: label 0 rows first, then label 1 (checked at prepare)
)
PROFILES = {'imdb': IMDB}

# Evaluation sets.  'official' is the main protocol (ALTI repository: original order, first N=1000,
# skip > 200 tokens incl. CLS/SEP, no refill); 'balanced' is the appendix (decided 2026-11-10).
EVAL_SETS = {
    'official': dict(folder='first_1000_test', indices=tuple(range(1000)),
                     description='IMDB test, original order, rows 0-999; tokenised length incl. CLS/SEP > 200 skipped, '
                                 'no refill (ALTI attributions.py:107-116, aupc.py:48-62, attributions.sh:20)'),
    'balanced': dict(folder='balanced_500neg_500pos_test', indices=tuple(range(500)) + tuple(range(12500, 13000)),
                     description='appendix: IMDB test rows 0-499 (label 0) + 12500-12999 (label 1), original order, '
                                 'same > 200 skip rule, no refill'),
}

# Development-pool sizes (SST-2 equivalents: concept development 256, confirmation 256 label-balanced;
# token development reduced from 240 to 64 rows, decided 2026-11-10: sanity check only).
DEV_SIZES = dict(dev=256, confirmation=256, token_dev=64)
RESERVE = 2000                       # training-side rows per role taken before the <= 200 filter


def profile(dataset):
    if dataset not in PROFILES:
        raise ValueError(f'unknown dataset profile {dataset!r}; known: {sorted(PROFILES)} (sst2 runs the original scripts)')
    return PROFILES[dataset]


def base_dir(dataset, project=PROJECT):
    return topk_root(dataset, project)


def topk_root(dataset, project=PROJECT):
    return Path(project) / 'results' / 'bert_topk' / f'bert_{dataset}'


def alti_dir(dataset, eval_set='official', project=PROJECT):
    return base_dir(dataset, project) / 'official_protocol' / EVAL_SETS[eval_set]['folder'] / 'original_alti'


def text_hash(text):
    """Identical to sfc_alti.data_loader.text_hash (tested on the server); kept here so this module has no heavy imports."""
    return hashlib.sha256(re.sub(r'\s+', ' ', text.strip().lower()).encode()).hexdigest()


def eval_sample_id(dataset, index):
    return f'{dataset}:official_test:{index}'


def select_eval_rows(dataset, eval_set, text_of, label_of, n_tokens, max_length=MAX_LENGTH):
    """Evaluation rows in the order of EVAL_SETS[eval_set]['indices']; a row is skipped when its tokenised
    length (CLS/SEP included, no truncation) exceeds max_length; skipped rows are not refilled.
    text_of(i), label_of(i): raw test row i; n_tokens(text): len(tokenizer(text)['input_ids'])."""
    included, skipped = [], []
    for i in EVAL_SETS[eval_set]['indices']:
        text = text_of(i)
        n = n_tokens(text)
        if n > max_length:
            skipped.append(dict(dataset_index=i, token_count=n))
            continue
        included.append(dict(sample_id=eval_sample_id(dataset, i), original_index=i, text=text, text_hash=text_hash(text),
                             label=int(label_of(i)), token_count=n, role='test', source=f'{dataset}:test'))
    return included, skipped


def alignment(considered, included, skipped):
    """sample_alignment.json in the layout of scripts/official_comp_suff.py."""
    return dict(considered=considered,
                included=[dict(dataset_index=r['original_index'], sample_id=r['sample_id'], token_count=r['token_count']) for r in included],
                skipped=skipped)


def pool_order(rows, dataset, seed=SEED):
    return sorted(rows, key=lambda r: hashlib.sha256(f"{seed}:dev_pool:{dataset}:{r['sample_id']}".encode()).hexdigest())


def dev_pool_split(pool, dataset, sizes=DEV_SIZES, seed=SEED):
    """Split the (already ordered, length-eligible, role-disjoint) development pool exactly like the SST-2 rules:
    concept development = first `dev` rows (topk_concept_pipeline.build_rows: eligible[:dev_samples]);
    confirmation = remaining rows in salted-hash order, label-balanced (same rule and salt pattern);
    token development = next unused rows in pool order (run_token_sources tier 1: never used anywhere)."""
    if len({r['text_hash'] for r in pool}) != len(pool):
        raise ValueError('duplicate texts in the development pool')
    head = pool[:sizes['dev']]
    if len(head) < sizes['dev']:
        raise RuntimeError(f"only {len(head)} development rows (need {sizes['dev']})")
    dev = [dict(sample_id=f"{dataset}:concept_dev:{r['original_index']}", original_index=r['original_index'], text=r['text'],
                text_hash=r['text_hash'], label=r['label'], role='validation', source=r['source'], pool_sample_id=r['sample_id'])
           for r in head]
    rest = sorted(pool[sizes['dev']:], key=lambda r: hashlib.sha256(
        f"{seed}:confirmation:{dataset}:{r['original_index']}:{r['text_hash']}".encode()).hexdigest())
    half, counts, confirmation, used = sizes['confirmation'] // 2, {0: 0, 1: 0}, [], set()
    for r in rest:
        lab = int(r['label'])
        if lab in counts and counts[lab] < half:
            counts[lab] += 1
            used.add(r['sample_id'])
            confirmation.append(dict(sample_id=f"{dataset}:confirmation:{r['original_index']}", original_index=r['original_index'],
                                     text=r['text'], label=lab, text_hash=r['text_hash'], role='confirmation', source=r['source'],
                                     pool_sample_id=r['sample_id']))
    if min(counts.values()) < half:
        raise RuntimeError(f'not enough unused balanced confirmation rows: {counts}')
    taken = {r['sample_id'] for r in head} | used
    token_dev = [dict(sample_id=f"{dataset}:token_dev:{r['original_index']}", original_index=r['original_index'], text=r['text'],
                      label=int(r['label']), text_hash=r['text_hash'], tier=1, source=r['source'], pool_sample_id=r['sample_id'],
                      provenance='never used: training-side pool (buckets 70-99), not SAE corpus / quality / reference / discovery / '
                                 'causal, not concept development or confirmation, not IMDB test')
                 for r in pool if r['sample_id'] not in taken][:sizes['token_dev']]
    if len(token_dev) < sizes['token_dev']:
        raise RuntimeError(f"only {len(token_dev)} token-development rows (need {sizes['token_dev']})")
    return dict(dev=dev, confirmation=confirmation, token_dev=token_dev,
                available=dict(pool=len(pool), after_dev=len(rest), unused_after_all=len(pool) - len(taken) - len(token_dev)))


def epochs_for_steps(target_steps, n_tokens, batch_size):
    """Epochs (train_topk_sae --epochs) so that its step count ceil(epochs * N / batch) equals target_steps:
    the SST-2 SAE optimisation budget (steps x batch tokens) is kept on a different corpus size."""
    epochs = (target_steps * batch_size - .5) / n_tokens
    if math.ceil(epochs * n_tokens / batch_size) != target_steps:
        raise ArithmeticError('cannot reproduce the target step count')
    return epochs
