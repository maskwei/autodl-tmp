#!/usr/bin/env python3
"""Experiment C: auditable token -> frozen SAE feature integrated gradients.

Run from the project environment. See notebooks/rc_concept_ig.ipynb.
Historical NPZ is strictly read-only. No training, circuit discovery or repeated
equal-norm confirmation is performed. Numerical failures stop the experiment.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import itertools
import json
import logging
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback
import uuid

# Set BEFORE importing torch/transformers; do not inherit malformed thread vars.
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['MKL_NUM_THREADS'] = '4'
_cache = '/root/autodl-tmp/.cache/huggingface'
os.environ.setdefault('HF_HOME', _cache)
for _key in ('HF_HUB_CACHE', 'HUGGINGFACE_HUB_CACHE', 'TRANSFORMERS_CACHE'):
    os.environ.setdefault(_key, _cache + '/hub')
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

VERSION = '1.1.0'
MODEL = 'EleutherAI/pythia-70m-deduped'
ROOT = Path(__file__).resolve().parents[1]
ROLES = ['determiner', 'subject', 'relative_marker', 'determiner', 'distractor', 'relative_verb']
KINDS = ['contrastive', 'multi_token']
STOP_REQUESTED = False


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False).encode()).hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def atomic_csv(path, frame):
    path = Path(path)
    temp = path.with_suffix('.csv.tmp')
    frame.to_csv(temp, index=False)
    os.replace(temp, path)


def atomic_npz(path, arrays):
    path = Path(path)
    temp = path.with_suffix('.npz.tmp')
    with open(temp, 'wb') as f:
        np.savez_compressed(f, **arrays)
    os.replace(temp, path)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def request_stop(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True
    logging.warning('Signal %s: will stop after the current checkpoint-safe batch.', signum)


class StopSafely(Exception):
    pass


def check_stop(start, max_hours):
    if STOP_REQUESTED or time.monotonic() - start >= max_hours * 3600:
        raise StopSafely('Paused safely. Resume the SAME run directory with --resume.')


def read_history(path):
    """Read only known fields, never deserialize pickles or write the archive."""
    required = ['config_json', 'confirmation_plan_json', 'confirmation_summary_json',
                'confirmation_p_holm', 'confirm_clean_feature', 'confirm_patch_feature',
                'confirm_baseline_margin', 'candidate_vectors', 'confirm_noop_error']
    with np.load(path, allow_pickle=False) as z:
        require(all(k in z for k in required), 'Historical NPZ lacks completed confirmation fields.')
        config = json.loads(str(z['config_json'].item()))
        plan = json.loads(str(z['confirmation_plan_json'].item()))
        targets = config['targets']
        examples = plan['examples']
        arrays = {k: np.array(z[k]) for k in required if not k.endswith('_json')}
        schema = {k: {'shape': list(z[k].shape), 'dtype': str(z[k].dtype)} for k in z.files}
    require(len(targets) == 17 and len(examples) == 320, 'Expected exactly 17 frozen targets and 320 examples.')
    identities = [(t['module'], int(t['position']), int(t['feature_id'])) for t in targets]
    require(len(set(identities)) == 17, 'Duplicate frozen target identity.')
    require(len({t['candidate_rank'] for t in targets}) == 17, 'Duplicate candidate rank.')
    require(all(2 <= int(t['module'].split('_')[1]) <= 5 for t in targets), 'Unexpected frozen layer.')
    for key in ('confirm_clean_feature', 'confirm_patch_feature', 'confirm_noop_error'):
        require(arrays[key].shape == (320, 17), f'Unexpected shape: {key}')
    require(arrays['confirm_baseline_margin'].shape == (320,), 'Baseline shape mismatch.')
    require(arrays['candidate_vectors'].shape == (17, 512), 'Decoder vector shape mismatch.')
    for key, value in arrays.items():
        require(np.isfinite(value).all(), f'Non-finite historical array: {key}')
    require(arrays['confirmation_p_holm'].shape == (17,), 'Holm p-value shape mismatch.')
    families = pd.Series([e['family_id'] for e in examples]).value_counts()
    require(len(families) == 80 and (families == 4).all(), 'Expected 80 families x four number cases.')
    for family in families.index:
        require(len({e['case'] for e in examples if e['family_id'] == family}) == 4,
                f'Incomplete number cases in {family}')
    return targets, examples, arrays, {
        'source_path': str(path.resolve()), 'source_sha256': sha256(path), 'schema': schema,
        'historical_holm_pass_count': int((arrays['confirmation_p_holm'] < .05).sum()),
        'historical_noop_max_error': float(np.abs(arrays['confirm_noop_error']).max()),
        'historical_plan_status': plan.get('status'),
        'status_note': 'Completed arrays and full-precision p values govern; plan status may be stale.',
        'n_samples': 320, 'n_families': 80,
        'scope': 'Existing inspected confirmation samples reused for exploratory method development; not a new confirmation.',
        'frozen_config_sha256': digest_json(config), 'frozen_plan_sha256': digest_json(plan),
    }


def prepare_inputs(tokenizer, examples, seed):
    """References depend ONLY on text, tokenization, case and a frozen seed."""
    clean, patch, answers, rejected = [], [], [], []
    for i, e in enumerate(examples):
        require(e['case'] in {'singular_singular', 'singular_plural', 'plural_singular', 'plural_plural'},
                f'Sample {i}: unexpected number case.')
        pair = []
        for prefix in ('clean_prefix', 'patch_prefix'):
            words = e[prefix].split()
            ids = tokenizer(e[prefix], add_special_tokens=False)['input_ids']
            good_template = len(words) == 6 and words[0] == 'The' and words[2:4] == ['that', 'the']
            allowed_verbs = {'sees', 'likes', 'loves', 'knows'} if e['case'].endswith('singular') else {'see', 'like', 'love', 'know'}
            good_template = good_template and words[-1] in allowed_verbs
            # Every position must correspond to exactly its expected word.
            decoded = [tokenizer.decode([x]).strip() for x in ids]
            if not good_template or len(ids) != 6 or decoded != words:
                rejected.append({'sample_id': i, 'field': prefix, 'reason': 'template/length/word-token alignment'})
            pair.append(ids)
        answer_pair = []
        for prefix, answer in [('clean_prefix', 'clean_answer'), ('patch_prefix', 'patch_answer')]:
            ids = tokenizer(e[answer], add_special_tokens=False)['input_ids']
            require(len(ids) == 1, f'Sample {i}: answer must be a single token.')
            require(tokenizer(e[prefix] + e[answer], add_special_tokens=False)['input_ids'] ==
                    tokenizer(e[prefix], add_special_tokens=False)['input_ids'] + ids,
                    f'Sample {i}: answer tokenization not compositional.')
            answer_pair.append(ids[0])
        clean.append(pair[0]); patch.append(pair[1]); answers.append(answer_pair)
    # Do not silently drop any of the fixed 320 examples. A mismatch stops the audit.
    if rejected:
        raise RuntimeError('Incompatible fixed samples; exclusions are not automatic: ' + json.dumps(rejected))
    clean, patch, answers = map(np.asarray, (clean, patch, answers))
    require(np.all((clean != patch).sum(1) == 1) and np.all(clean[:, 1] != patch[:, 1]),
            'Expected only the subject token to change in clean/patch pairs.')
    rng = np.random.default_rng(seed)
    ref_indices, reference_plan = [], []
    for i, e in enumerate(examples):
        # Same number case preserves grammar when restoring individual nouns.
        candidates = [j for j, r in enumerate(examples)
                      if r['case'] == e['case'] and r['family_id'] != e['family_id']
                      and all(clean[j, p] != clean[i, p] for p in (1, 4, 5))]
        require(bool(candidates), f'No grammatical multi-token reference for sample {i}.')
        j = int(rng.choice(candidates))
        ref_indices.append(j)
        changed = np.flatnonzero(clean[i] != clean[j]).tolist()
        require(set(changed).issubset({1, 4, 5}), 'Reference changes structural tokens.')
        reference_plan.append({'sample_id': i, 'family_id': e['family_id'], 'case': e['case'],
                               'clean_prefix': e['clean_prefix'], 'patch_prefix': e['patch_prefix'],
                               'reference_sample_id': j, 'reference_family_id': examples[j]['family_id'],
                               'multi_reference_prefix': examples[j]['clean_prefix'],
                               'changed_positions': changed})
    return {'clean_ids': clean.astype(np.int64), 'patch_ids': patch.astype(np.int64),
            'multi_ids': clean[ref_indices].astype(np.int64), 'answer_ids': answers.astype(np.int64),
            'attention_mask': np.ones_like(clean, dtype=np.int64),
            'reference_indices': np.asarray(ref_indices, dtype=np.int64)}, reference_plan


class Engine:
    """Native hooks at the same Pythia outputs as loading_utils.Submodule."""
    def __init__(self, targets, device, alpha_microbatch):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from dictionary_learning.dictionary import AutoEncoder
        self.torch, self.device = torch, device
        torch.manual_seed(12)
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True,
                                                       cache_dir=os.environ['HF_HUB_CACHE'])
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = 'right'
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL, torch_dtype=torch.float32, attn_implementation='eager',
            local_files_only=True, cache_dir=os.environ['HF_HUB_CACHE']).to(device).eval()
        self.model.requires_grad_(False)
        self.targets = targets
        self.alpha_microbatch = alpha_microbatch
        self.groups, self.saes, self.modules, self.sae_hashes = {}, {}, {}, {}
        for j, target in enumerate(targets):
            self.groups.setdefault(target['module'], []).append(j)
        for name in self.groups:
            kind, layer = name.split('_')
            block = self.model.gpt_neox.layers[int(layer)]
            self.modules[name] = block if kind == 'resid' else getattr(block, 'attention' if kind == 'attn' else 'mlp')
            path = ROOT / 'dictionaries/pythia-70m-deduped' / f'{kind}_out_layer{layer}/10_32768/ae.pt'
            require(path.exists(), f'SAE checkpoint missing: {path}')
            self.sae_hashes[name] = sha256(path)
            # Same normalization and encode implementation as the project loader.
            self.saes[name] = AutoEncoder.from_pretrained(str(path), dtype=torch.float32, device=device).eval()
            self.saes[name].requires_grad_(False)

    def tensor(self, array):
        return self.torch.as_tensor(array, device=self.device)

    def forward(self, ids, answers, embeds=None, selected=None):
        t = self.torch
        selected = list(range(17)) if selected is None else list(selected)
        values, handles = {}, []
        for name, columns in self.groups.items():
            columns = [j for j in columns if j in selected]
            if not columns:
                continue
            positions = sorted({int(self.targets[j]['position']) for j in columns})
            def capture(module, args, output, name=name, columns=columns, positions=positions):
                hidden = output[0] if isinstance(output, tuple) else output
                z = self.saes[name].encode(hidden[:, positions, :])
                for j in columns:
                    target = self.targets[j]
                    values[j] = z[:, positions.index(int(target['position'])), int(target['feature_id'])]
            handles.append(self.modules[name].register_forward_hook(capture))
        try:
            size, length = ids.shape
            mask = t.ones((size, length), dtype=t.long, device=self.device)
            positions = t.arange(length, device=self.device)[None].expand(size, -1)
            kwargs = {'input_ids': ids} if embeds is None else {'inputs_embeds': embeds}
            out = self.model(**kwargs, attention_mask=mask, position_ids=positions, use_cache=False)
            row = t.arange(size, device=self.device)
            margin = out.logits[row, -1, answers[:, 0]] - out.logits[row, -1, answers[:, 1]]
            return t.stack([values[j] for j in selected] + [margin], dim=1)
        finally:
            for handle in handles:
                handle.remove()

    def endpoints(self, ids, answers, batch=10):
        result = []
        with self.torch.no_grad():
            for begin in range(0, len(ids), batch):
                result.append(self.forward(self.tensor(ids[begin:begin+batch]),
                                           self.tensor(answers[begin:begin+batch])).cpu().numpy())
        return np.concatenate(result)

    def integrate(self, clean, reference, answers, steps, selected=None):
        """Midpoint IG, all requested targets share each interpolated forward.

        Parameters are frozen, but interpolated embeddings are gradient leaves.
        NO detach/no_grad occurs between these leaves and target activations.
        Accumulation is float64; model forward/backward remains historical fp32.
        """
        while True:
            try:
                return self._integrate(clean, reference, answers, steps, selected)
            except self.torch.cuda.OutOfMemoryError:
                if self.alpha_microbatch <= 1:
                    if len(clean) <= 1:
                        raise
                    middle = len(clean) // 2
                    logging.warning('OOM at alpha batch 1: split sample batch %d into %d and %d.',
                                    len(clean), middle, len(clean)-middle)
                    self.torch.cuda.empty_cache()
                    left = self.integrate(clean[:middle], reference[:middle], answers[:middle], steps, selected)
                    right = self.integrate(clean[middle:], reference[middle:], answers[middle:], steps, selected)
                    return {key: np.concatenate([left[key], right[key]]) for key in left}
                self.alpha_microbatch = max(1, self.alpha_microbatch // 2)
                logging.warning('OOM: retry unfinished batch, alpha microbatch -> %d', self.alpha_microbatch)
                self.torch.cuda.empty_cache()

    def _integrate(self, clean, reference, answers, steps, selected):
        t = self.torch
        selected = list(range(17)) if selected is None else list(selected)
        clean_t, ref_t, answer_t = map(self.tensor, (clean, reference, answers))
        # Embeddings have no grad_fn because model parameters are frozen.
        # Enabling grad on the interpolation below creates the required leaf.
        base = self.model.get_input_embeddings()(ref_t)
        delta = self.model.get_input_embeddings()(clean_t) - base
        batch, length = clean.shape
        nt = len(selected) + 1
        total = np.zeros((batch, nt, length), dtype=np.float64)
        grad_max = np.zeros((batch, nt))
        future_max = np.zeros((batch, nt))
        nonzero_points = np.zeros((batch, nt), dtype=np.int64)
        path_max = np.zeros((batch, nt))
        for begin in range(0, steps, self.alpha_microbatch):
            end = min(steps, begin + self.alpha_microbatch)
            a = (t.arange(begin, end, device=self.device, dtype=t.float32) + .5) / steps
            count = len(a)
            embeddings = (base[None] + a[:, None, None, None] * delta[None]).reshape(-1, length, base.shape[-1])
            embeddings.requires_grad_(True)
            outputs = self.forward(clean_t.repeat(count, 1), answer_t.repeat(count, 1),
                                   embeds=embeddings, selected=selected)
            require(t.isfinite(outputs).all().item(), 'NaN/Inf in path target activations.')
            path_max = np.maximum(path_max, outputs.abs().reshape(count, batch, nt).amax(0).detach().cpu().numpy())
            for col, j in enumerate(selected + [-1]):
                gradient = t.autograd.grad(outputs[:, col].sum(), embeddings,
                                          retain_graph=col < nt - 1, create_graph=False)[0]
                require(t.isfinite(gradient).all().item(), f'NaN/Inf input gradient, target {j}.')
                gg = gradient.reshape(count, batch, length, -1)
                max_per_point = gg.abs().amax(dim=(2, 3))
                grad_max[:, col] = np.maximum(grad_max[:, col], max_per_point.amax(0).cpu().numpy())
                nonzero_points[:, col] += (max_per_point > 0).sum(0).cpu().numpy()
                p = int(self.targets[j]['position']) if j >= 0 else length - 1
                if p + 1 < length:
                    leak = gg[:, :, p+1:, :].abs().amax(dim=(0, 2, 3)).cpu().numpy()
                    future_max[:, col] = np.maximum(future_max[:, col], leak)
                # Saved only AFTER the gradient has been computed; not a break in its path.
                contribution = (gg.double() * delta[None].double()).sum(-1).sum(0)
                total[:, col, :] += contribution.cpu().numpy() / steps
                del gradient, gg, contribution
            del outputs, embeddings
        require(np.max(future_max) <= 1e-7, 'Causal mask violation: nonzero future-token gradient.')
        return {'ig': total, 'gradient_max': grad_max, 'future_gradient_max': future_max,
                'nonzero_gradient_points': nonzero_points, 'path_target_max': path_max}


def numerical_pass(ig, difference, cfg):
    error = np.abs(ig.sum(-1) - difference)
    return error <= cfg['completeness_atol'] + cfg['completeness_rtol'] * np.abs(difference)


def convergence_pass(coarse, fine, cfg):
    distance = np.abs(coarse - fine).sum(-1)
    scale = np.maximum(np.abs(coarse).sum(-1), np.abs(fine).sum(-1))
    return distance <= cfg['convergence_atol'] + cfg['convergence_rtol'] * scale


def nnsight_check(engine, ids, answers):
    """Compare actual project Submodule access against native hook activations."""
    from nnsight import LanguageModel
    from loading_utils import Submodule
    t = engine.torch
    native = engine.endpoints(ids, answers, batch=len(ids))[:, :17]
    wrapped = LanguageModel(engine.model, tokenizer=engine.tokenizer)
    saved = []
    with t.no_grad(), wrapped.trace({'input_ids': engine.tensor(ids),
                                    'attention_mask': t.ones_like(engine.tensor(ids))}):
        for target in engine.targets:
            kind, layer = target['module'].split('_')
            block = wrapped.gpt_neox.layers[int(layer)]
            envoy = block if kind == 'resid' else getattr(block, 'attention' if kind == 'attn' else 'mlp')
            submodule = Submodule(target['module'], envoy, is_tuple=kind != 'mlp')
            activation = submodule.get_activation()[:, int(target['position']), :]
            saved.append(engine.saes[target['module']].encode(activation)[:, int(target['feature_id'])].save())
    actual = np.stack([x.value.cpu().numpy() for x in saved], axis=1)
    error = float(np.max(np.abs(actual - native)))
    require(np.allclose(actual, native, atol=2e-5, rtol=1e-4), f'NNsight/native hook mismatch {error}.')
    del wrapped
    return error


def preflight(engine, data, history, cfg, run, state):
    if bool(state.get('preflight_complete', False)):
        logging.info('Verified checkpoint: preflight already complete; reusing it.')
        return
    logging.info('Preflight: decoder vectors, cached features, input_ids/inputs_embeds, NNsight hooks.')
    t = engine.torch
    vectors = np.stack([engine.saes[x['module']].decoder.weight[:, int(x['feature_id'])].detach().cpu().numpy()
                        for x in engine.targets])
    vector_error = float(np.abs(vectors - history['candidate_vectors']).max())
    require(np.allclose(vectors, history['candidate_vectors'], atol=1e-7, rtol=1e-6), 'Historical decoder mismatch.')
    endpoints = []
    for key in ('clean_ids', 'patch_ids', 'multi_ids'):
        endpoints.append(engine.endpoints(data[key], data['answer_ids']))
    endpoints = np.stack(endpoints)
    require(np.isfinite(endpoints).all(), 'Non-finite endpoint activation or margin.')
    for actual, expected, label in [(endpoints[0, :, :17], history['confirm_clean_feature'], 'clean'),
                                     (endpoints[1, :, :17], history['confirm_patch_feature'], 'patch'),
                                     (endpoints[0, :, 17], history['confirm_baseline_margin'], 'margin')]:
        require(np.allclose(actual, expected, atol=3e-5, rtol=2e-4),
                f'Historical {label} cache mismatch; max error {np.max(np.abs(actual-expected))}.')
    ids, ans = engine.tensor(data['clean_ids'][:5]), engine.tensor(data['answer_ids'][:5])
    with t.no_grad():
        normal = engine.forward(ids, ans)
        embedded = engine.forward(ids, ans, embeds=engine.model.get_input_embeddings()(ids))
    require(t.allclose(normal, embedded, atol=2e-5, rtol=1e-4), 'input_ids/inputs_embeds mismatch.')
    hook_error = nnsight_check(engine, data['clean_ids'][:5], data['answer_ids'][:5])
    audit = {'decoder_max_error': vector_error, 'nnsight_native_max_error': hook_error,
             'ids_embeds_max_error': float((normal-embedded).abs().max()),
             'cache_clean_max_error': float(np.abs(endpoints[0, :, :17]-history['confirm_clean_feature']).max()),
             'cache_patch_max_error': float(np.abs(endpoints[1, :, :17]-history['confirm_patch_feature']).max()),
             'cache_margin_max_error': float(np.abs(endpoints[0, :, 17]-history['confirm_baseline_margin']).max()),
             'stages': []}
    noop = engine.integrate(data['clean_ids'][:1], data['clean_ids'][:1], data['answer_ids'][:1], 8, selected=[0])
    audit['identical_embedding_path_noop_max_ig'] = float(np.abs(noop['ig']).max())
    require(audit['identical_embedding_path_noop_max_ig'] == 0, 'Identical-input IG no-op failed.')
    # First 5/10 sample IDs are frozen by identity, not selected by activation/effect.
    for r, kind in enumerate(KINDS):
        refs = data['patch_ids'] if r == 0 else data['multi_ids']
        smoke = engine.integrate(data['clean_ids'][:5], refs[:5], data['answer_ids'][:5], 8, selected=[0])
        require(np.isfinite(smoke['ig']).all(), 'Eight-step smoke failed.')
        audit['stages'].append({'reference': kind, 'samples': 5, 'steps': 8, 'status': 'finite_gradient_smoke_pass'})
        results = {}
        for steps in (32, 64):
            results[steps] = engine.integrate(data['clean_ids'][:10], refs[:10], data['answer_ids'][:10], steps, selected=[0])
        difference = (endpoints[0, :10] - endpoints[r+1, :10])[:, [0, 17]]
        ok = numerical_pass(results[64]['ig'], difference, cfg)
        stable = convergence_pass(results[32]['ig'], results[64]['ig'], cfg)
        steps_used = 64
        if not np.all(ok & stable):
            results[128] = engine.integrate(data['clean_ids'][:10], refs[:10], data['answer_ids'][:10], 128, selected=[0])
            ok = numerical_pass(results[128]['ig'], difference, cfg)
            stable = convergence_pass(results[64]['ig'], results[128]['ig'], cfg)
            steps_used = 128
        audit['stages'].append({'reference': kind, 'samples': 10, 'steps': steps_used,
                                'completeness_pass_count': int(ok.sum()), 'convergence_pass_count': int(stable.sum()),
                                'comparisons_including_direct_ig': int(ok.size),
                                'max_abs_error': float(np.abs(results[steps_used]['ig'].sum(-1)-difference).max())})
        atomic_json(run / 'checkpoint/preflight.json', audit)
        require(np.all(ok & stable), f'{kind}: preflight convergence failed at 128; full run blocked.')
        # Alpha batch and sample batch consistency at identical quadrature nodes.
        old = engine.alpha_microbatch
        engine.alpha_microbatch = 1
        small = engine.integrate(data['clean_ids'][:1], refs[:1], data['answer_ids'][:1], 32, selected=[0])
        engine.alpha_microbatch = old
        require(np.allclose(small['ig'], results[32]['ig'][:1], atol=2e-4, rtol=2e-3), 'IG microbatch inconsistency.')
        for result in results.values():
            broken = (result['gradient_max'] == 0) & (np.abs(difference) > cfg['completeness_atol'])
            require(not broken.any(), 'Zero gradient with a nonzero endpoint change.')
        audit['stages'][-1]['microbatch_max_error'] = float(np.abs(small['ig']-results[32]['ig'][:1]).max())
    audit['status'] = 'passed'
    audit['cuda_peak_memory_bytes'] = int(t.cuda.max_memory_allocated()) if t.cuda.is_available() else 0
    atomic_json(run / 'checkpoint/preflight.json', audit)
    state['endpoints'] = endpoints
    state['preflight_complete'] = np.asarray(True)
    save_state(run, state, cfg)
    logging.info('All preflight gates passed.')


def save_state(run, state, cfg):
    state['protocol_sha256'] = np.asarray(digest_json(cfg))
    atomic_npz(run / 'checkpoint/state.npz', state)


def initialize_state():
    shape = (2, 320, 18)
    return {'ig': np.full(shape + (6,), np.nan), 'ig32': np.full(shape + (6,), np.nan),
            'ig64': np.full(shape + (6,), np.nan), 'steps': np.zeros(shape, np.int16),
            'gradient_max': np.full(shape, np.nan), 'future_gradient_max': np.full(shape, np.nan),
            'nonzero_gradient_points': np.full(shape, -1, np.int16), 'path_target_max': np.full(shape, np.nan),
            'done': np.zeros((2, 320), bool), 'converged': np.zeros(shape, bool),
            'previous_steps': np.zeros(shape, np.int16),
            'last_step_l1_difference': np.full(shape, np.nan),
            'last_step_l1_tolerance': np.full(shape, np.nan),
            'inherited_path': np.zeros(shape, bool),
            'preflight_complete': np.asarray(False)}


def run_main(engine, data, cfg, run, state, start):
    diagnostic = set(cfg['diagnostic_sample_ids'])
    begun = time.monotonic()
    initial_done = int(state['done'].sum())
    for r, kind in enumerate(KINDS):
        refs = data['patch_ids'] if r == 0 else data['multi_ids']
        batch_size = cfg['sample_batch']
        for begin in range(0, 320, batch_size):
            check_stop(start, cfg['max_hours_per_invocation'])
            indices = np.array([i for i in range(begin, min(begin+batch_size, 320)) if not state['done'][r, i]])
            if not len(indices):
                continue
            for steps in cfg['steps']:
                # Each sample/target owns its numerical state. A difficult path must
                # not overwrite already accepted targets in the same shared forward.
                work = (~state['converged'][r, indices]) & (state['steps'][r, indices] < steps)
                if not work.any():
                    continue
                check_stop(start, cfg['max_hours_per_invocation'])
                active_rows = np.flatnonzero(work.any(axis=1))
                active_ids = indices[active_rows]
                selected = np.flatnonzero(work[active_rows, :17].any(axis=0)).tolist()
                result = engine.integrate(data['clean_ids'][active_ids], refs[active_ids],
                                          data['answer_ids'][active_ids], steps, selected=selected)
                for result_col, target_col in enumerate(selected + [17]):
                    mask = work[active_rows, target_col]
                    if not mask.any():
                        continue  # Direct IG can share a forward without being overwritten.
                    ids = active_ids[mask]
                    current = result['ig'][mask, result_col]
                    old_steps = state['steps'][r, ids, target_col].copy()
                    previous = state['ig'][r, ids, target_col].copy()
                    difference = state['endpoints'][0, ids, target_col] - state['endpoints'][r+1, ids, target_col]
                    accepted = numerical_pass(current, difference, cfg)
                    has_previous = old_steps > 0
                    accepted[has_previous] &= convergence_pass(previous[has_previous], current[has_previous], cfg)
                    if steps == 32:
                        accepted &= np.array([i not in diagnostic for i in ids])
                    broken = (result['gradient_max'][mask, result_col] == 0) & (np.abs(difference) > cfg['completeness_atol'])
                    accepted &= ~broken
                    if steps in (32, 64):
                        state[f'ig{steps}'][r, ids, target_col] = current
                    for key in ('ig', 'gradient_max', 'future_gradient_max', 'nonzero_gradient_points', 'path_target_max'):
                        state[key][r, ids, target_col] = result[key][mask, result_col]
                    state['steps'][r, ids, target_col] = steps
                    state['converged'][r, ids, target_col] = accepted
                    state['previous_steps'][r, ids, target_col] = old_steps
                    l1 = np.full(len(ids), np.nan)
                    limit = np.full(len(ids), np.nan)
                    l1[has_previous] = np.abs(previous[has_previous]-current[has_previous]).sum(-1)
                    limit[has_previous] = cfg['convergence_atol'] + cfg['convergence_rtol'] * np.maximum(
                        np.abs(previous[has_previous]).sum(-1), np.abs(current[has_previous]).sum(-1))
                    state['last_step_l1_difference'][r, ids, target_col] = l1
                    state['last_step_l1_tolerance'][r, ids, target_col] = limit
                state['done'][r, indices] = state['converged'][r, indices].all(axis=1)
                save_state(run, state, cfg)
                logging.info('Numerical check %s: steps=%d, computed %d sample-target paths; unfinished in batch=%d',
                             kind, steps, int(work.sum()), int((~state['converged'][r, indices]).sum()))
            if not state['converged'][r, indices].all():
                export_ig(engine, data, cfg, run, state, partial=True)
                failures = []
                for b, j in np.argwhere(~state['converged'][r, indices]):
                    i = int(indices[b])
                    delta = state['endpoints'][0,i,j]-state['endpoints'][r+1,i,j]
                    failures.append({'sample_id': i, 'target_index': int(j), 'reference': kind,
                                     'steps': int(state['steps'][r,i,j]),
                                     'error': float(abs(state['ig'][r,i,j].sum()-delta)),
                                     'completeness_tolerance': cfg['completeness_atol']+cfg['completeness_rtol']*abs(float(delta)),
                                     'step_l1_difference': float(state['last_step_l1_difference'][r,i,j]),
                                     'step_l1_tolerance': float(state['last_step_l1_tolerance'][r,i,j])})
                atomic_json(run / 'checkpoint/numerical_failure.json', {'failures': failures})
                raise RuntimeError('Numerical non-convergence at maximum steps; saved diagnostics and stopped. No failed samples silently omitted.')
            done = int(state['done'].sum())
            rate = (done-initial_done) / max(time.monotonic()-begun, 1e-6)
            logging.info('IG %s: %d/640 sample-reference pairs; %.3f pairs/s; ETA %.1f min; alpha batch %d',
                         kind, done, rate, (640-done)/max(rate, 1e-9)/60, engine.alpha_microbatch)


def export_ig(engine, data, cfg, run, state, partial=False):
    targets, examples = cfg['targets'], cfg['examples']
    token_rows, diagnostics, direct_rows = [], [], []
    for r, kind in enumerate(KINDS):
        refs = data['patch_ids'] if r == 0 else data['multi_ids']
        for i in range(320):
            for j in range(18):
                if state['steps'][r, i, j] == 0:
                    continue
                target = targets[j] if j < 17 else {'module': 'output_margin', 'position': 5,
                                                    'feature_id': -1, 'candidate_rank': -1}
                identity = {k: target[k] for k in ('module', 'position', 'feature_id', 'candidate_rank')}
                common = dict(identity, sample_id=i, family_id=examples[i]['family_id'],
                              reference_kind=kind, steps=int(state['steps'][r, i, j]))
                clean = float(state['endpoints'][0, i, j]); ref = float(state['endpoints'][r+1, i, j])
                difference = clean-ref
                ig = state['ig'][r, i, j]
                error = abs(ig.sum()-difference)
                comparison = state['ig64'][r, i, j]
                diag = dict(common, target_activation=clean, baseline_activation=ref,
                            activation_difference=difference, sum_token_IG=float(ig.sum()),
                            completeness_error=float(error),
                            relative_completeness_error=error/abs(difference) if abs(difference)>cfg['near_zero'] else np.nan,
                            near_zero_difference=abs(difference)<=cfg['near_zero'],
                            completeness_tolerance=cfg['completeness_atol']+cfg['completeness_rtol']*abs(difference),
                            gradient_max=state['gradient_max'][r,i,j],
                            future_gradient_max=state['future_gradient_max'][r,i,j],
                            nonzero_gradient_points=state['nonzero_gradient_points'][r,i,j],
                            path_target_max=state['path_target_max'][r,i,j],
                            zero_gradient=state['gradient_max'][r,i,j]==0,
                            both_endpoints_zero=(clean==0 and ref==0),
                            converged=bool(state['converged'][r,i,j]),
                            ig32_64_l1_difference=float(np.abs(state['ig32'][r,i,j]-comparison).sum())
                            if np.isfinite(comparison).all() else np.nan)
                diagnostics.append(diag)
                if 'last_step_l1_difference' in state:
                    diag.update(previous_steps=int(state['previous_steps'][r,i,j]),
                                last_step_l1_difference=state['last_step_l1_difference'][r,i,j],
                                last_step_l1_tolerance=state['last_step_l1_tolerance'][r,i,j],
                                inherited_from_parent=bool(state['inherited_path'][r,i,j]))
                eligible = [p for p in range(6) if p <= int(target['position']) and data['clean_ids'][i,p] != refs[i,p]]
                order = sorted(eligible, key=lambda p: (-abs(ig[p]), p))
                for p in range(6):
                    row = dict(common, token_position=p, token_role=ROLES[p],
                               clean_token=engine.tokenizer.decode([int(data['clean_ids'][i,p])]),
                               reference_token=engine.tokenizer.decode([int(refs[i,p])]),
                               clean_token_id=int(data['clean_ids'][i,p]), reference_token_id=int(refs[i,p]),
                               changed=bool(data['clean_ids'][i,p]!=refs[i,p]), visible=p<=int(target['position']),
                               ig=float(ig[p]), abs_ig=float(abs(ig[p])), ig32=float(state['ig32'][r,i,j,p]),
                               abs_rank=order.index(p)+1 if p in order else np.nan)
                    (token_rows if j<17 else direct_rows).append(row)
    atomic_csv(run / 'token_concept_ig.csv', pd.DataFrame(token_rows))
    atomic_csv(run / 'ig_diagnostics.csv', pd.DataFrame(diagnostics))
    atomic_csv(run / 'direct_ig_baseline.csv', pd.DataFrame(direct_rows))
    return pd.DataFrame(token_rows), pd.DataFrame(diagnostics), pd.DataFrame(direct_rows)


def bitmask(positions):
    return sum(1 << (1, 4, 5).index(p) for p in positions)


def interventions(engine, data, cfg, run, state, start):
    """Cache each distinct legal restoration once, share across all 17 targets.

    'random_exact' enumerates ALL uniform size-k subsets (at most three) and
    reports their exact expectation, eliminating avoidable Monte Carlo noise.
    A separately frozen seeded random subset is also reported for audit.
    """
    if 'restoration_values' not in state:
        state['restoration_values'] = np.full((320, 8, 18), np.nan)
        state['restoration_done'] = np.zeros(320, bool)
    for begin in range(0, 320, cfg['sample_batch']):
        check_stop(start, cfg['max_hours_per_invocation'])
        pending_ids, pending_answers, keys = [], [], []
        for i in range(begin, min(begin + cfg['sample_batch'], 320)):
            if state['restoration_done'][i]:
                continue
            changed = np.flatnonzero(data['clean_ids'][i] != data['multi_ids'][i]).tolist()
            require(changed == [1, 4, 5], 'Frozen multi-token references must vary all three content tokens.')
            state['restoration_values'][i, 0] = state['endpoints'][2, i]
            state['restoration_values'][i, 7] = state['endpoints'][0, i]
            for count in (1, 2):
                for subset in itertools.combinations(changed, count):
                    ids = data['multi_ids'][i].copy()
                    ids[list(subset)] = data['clean_ids'][i, list(subset)]
                    text = engine.tokenizer.decode(ids.tolist())
                    require(engine.tokenizer(text, add_special_tokens=False)['input_ids'] == ids.tolist(),
                            'Restored text has incompatible token boundaries.')
                    pending_ids.append(ids); pending_answers.append(data['answer_ids'][i]); keys.append((i, bitmask(subset)))
        if keys:
            values = engine.endpoints(np.asarray(pending_ids), np.asarray(pending_answers), batch=cfg['sample_batch'])
            for (i, mask), value in zip(keys, values):
                state['restoration_values'][i, mask] = value
            for i in set(key[0] for key in keys):
                require(np.isfinite(state['restoration_values'][i]).all(), 'Incomplete restoration cache.')
                state['restoration_done'][i] = True
            save_state(run, state, cfg)
            logging.info('Token restorations: %d/320 examples (all 17 targets share each forward).', state['restoration_done'].sum())

    rows = []
    for r, kind in enumerate(KINDS):
        refs = data['patch_ids'] if r == 0 else data['multi_ids']
        for i, example in enumerate(cfg['examples']):
            for j, target in enumerate(cfg['targets']):
                common = {key: target[key] for key in ('module', 'position', 'feature_id', 'candidate_rank')}
                common.update(sample_id=i, family_id=example['family_id'], reference_kind=kind)
                eligible = [p for p in range(6) if p <= target['position'] and data['clean_ids'][i,p] != refs[i,p]]
                scores = state['ig'][r, i, j]
                direct = state['ig'][r, i, 17]
                concept_order = sorted(eligible, key=lambda p: (-abs(scores[p]), p))
                direct_order = sorted(eligible, key=lambda p: (-abs(direct[p]), p))
                low_order = sorted(eligible, key=lambda p: (abs(scores[p]), p))
                clean, baseline = state['endpoints'][0, i, j], state['endpoints'][r+1, i, j]
                clean_margin, reference_margin = state['endpoints'][0, i, 17], state['endpoints'][r+1, i, 17]
                delta = clean - baseline
                for k in (1, 2):
                    base = dict(common, k=k, n_eligible=len(eligible), target_activation=clean,
                                baseline_activation=baseline, activation_difference=delta,
                                clean_margin=clean_margin, reference_margin=reference_margin,
                                eligible_positions=json.dumps(eligible), concept_ranking=json.dumps(concept_order),
                                direct_ranking=json.dumps(direct_order))
                    if len(eligible) <= k:
                        rows.append(dict(base, policy='not_estimable', status='insufficient_alternative_subsets',
                                         reason='Need more than k variable causal-visible positions for a nontrivial comparison.'))
                        continue
                    subsets = list(itertools.combinations(eligible, k))
                    rng = np.random.default_rng(np.random.SeedSequence([cfg['seed'], r, i, j, k]))
                    random_subset = subsets[int(rng.integers(len(subsets)))]
                    policies = {'concept_top': [tuple(concept_order[:k])], 'direct_top': [tuple(direct_order[:k])],
                                'lowest': [tuple(low_order[:k])], 'random_seeded': [random_subset], 'random_exact': subsets}
                    for policy, choices in policies.items():
                        values = np.stack([state['restoration_values'][i, bitmask(s)] for s in choices])
                        activation = float(values[:, j].mean()); output_margin = float(values[:, 17].mean())
                        raw_recovery = activation - baseline
                        oriented = float(np.sign(delta) * raw_recovery) if abs(delta)>cfg['near_zero'] else np.nan
                        # Expected distance reduction, not distance of the mean activation.
                        closer = float(abs(delta) - np.abs(clean-values[:, j]).mean())
                        margin_delta = clean_margin - reference_margin
                        margin_closer = float(abs(margin_delta) - np.abs(clean_margin-values[:, 17]).mean())
                        rows.append(dict(base, policy=policy, status='evaluated',
                            selected_positions=json.dumps([list(s) for s in choices]),
                            n_enumerated_subsets=len(choices), intervened_activation=activation,
                            activation_recovery=raw_recovery, oriented_activation_recovery=oriented,
                            activation_distance_reduction=closer,
                            recovery_fraction=raw_recovery/delta if abs(delta)>cfg['near_zero'] else np.nan,
                            output_margin=output_margin, margin_change=output_margin-reference_margin,
                            margin_distance_reduction=margin_closer,
                            concept_direct_topk_overlap=len(set(concept_order[:k]) & set(direct_order[:k]))/k,
                            flat_concept_ranking=bool(np.ptp(np.abs(scores[eligible])) <= 1e-10),
                            near_zero_activation_difference=abs(delta)<=cfg['near_zero']))
    frame = pd.DataFrame(rows)
    atomic_csv(run / 'token_intervention_results.csv', frame)
    return frame


def summarize(run, cfg):
    tokens = pd.read_csv(run / 'token_concept_ig.csv')
    diagnostics = pd.read_csv(run / 'ig_diagnostics.csv')
    interventions_df = pd.read_csv(run / 'token_intervention_results.csv')
    rows = []
    for target in cfg['targets']:
        for kind in KINDS:
            select = lambda df: df[(df.module == target['module']) & (df.feature_id == target['feature_id']) &
                                    (df.position == target['position']) & (df.reference_kind == kind)]
            d, tok, interventions_subset = map(select, (diagnostics, tokens, interventions_df))
            require(len(d) == 320, 'Missing target diagnostics during full report.')
            row = {key: target[key] for key in ('module', 'position', 'feature_id', 'candidate_rank', 'layer')}
            row.update(reference_kind=kind, n_samples=len(d), n_families=cfg['n_families'],
                       mean_completeness_error=d.completeness_error.mean(), max_completeness_error=d.completeness_error.max(),
                       converged_count=int(d.converged.sum()), zero_gradient_fraction=d.zero_gradient.mean(),
                       zero_clean_activation_fraction=(d.target_activation == 0).mean(),
                       both_endpoints_zero_fraction=d.both_endpoints_zero.mean(),
                       nonconverged_count=int((~d.converged).sum()),
                       mean_ig32_64_l1_difference=d.ig32_64_l1_difference.mean(),
                       max_future_gradient=d.future_gradient_max.max(),
                       refined_fraction=(d.steps>32).mean())
            role_totals = tok.groupby('token_role').abs_ig.mean()
            total = tok.groupby('token_position').abs_ig.mean().sum()
            for role in ('subject', 'distractor', 'relative_verb'):
                row[role+'_abs_ig_share'] = role_totals.get(role, 0)/total if total>1e-12 else np.nan
            for k in (1, 2):
                frame = interventions_subset[(interventions_subset.k == k) & (interventions_subset.status == 'evaluated')]
                row[f'k{k}_comparable_samples'] = frame.sample_id.nunique()
                if frame.empty:
                    row[f'k{k}_status'] = 'not_estimable'
                    continue
                pivot = frame.pivot(index='sample_id', columns='policy', values='activation_distance_reduction')
                row[f'k{k}_status'] = 'descriptive_method_development'
                row[f'k{k}_concept_minus_random_distance_reduction'] = (pivot.concept_top-pivot.random_exact).mean()
                row[f'k{k}_concept_minus_lowest_distance_reduction'] = (pivot.concept_top-pivot.lowest).mean()
                row[f'k{k}_concept_minus_direct_distance_reduction'] = (pivot.concept_top-pivot.direct_top).mean()
                cp = frame[frame.policy == 'concept_top']
                row[f'k{k}_concept_direct_overlap'] = cp.concept_direct_topk_overlap.mean()
                row[f'k{k}_flat_ranking_fraction'] = cp.flat_concept_ranking.mean()
            rows.append(row)
    summary = pd.DataFrame(rows)
    atomic_csv(run / 'feature_summary.csv', summary)
    make_figures(run, cfg, tokens, diagnostics, interventions_df, summary)
    write_report(run, cfg, diagnostics, interventions_df, summary)
    return summary


def make_figures(run, cfg, tokens, diagnostics, iv, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.dpi': 160})
    labels = [f"{t['module']} / p{t['position']} / f{t['feature_id']}" for t in cfg['targets']]
    ranks = [t['candidate_rank'] for t in cfg['targets']]
    colors = ['#2563a6', '#d97706', '#497b46']
    def finish(fig, name):
        fig.tight_layout()
        fig.savefig(run / 'figures' / (name + '.png'), bbox_inches='tight')
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(14, 8), sharey=True)
    for ax, kind in zip(axes, KINDS):
        s = summary[summary.reference_kind == kind].set_index('candidate_rank').loc[ranks]
        y = np.arange(17)
        ax.barh(y-.15, s.mean_completeness_error, .3, label='Mean absolute error', color=colors[0])
        ax.barh(y+.15, s.max_completeness_error, .3, label='Maximum absolute error', color=colors[1])
        ax.set(title=kind, xlabel='|sum IG - endpoint difference| (feature activation units)', yticks=y, yticklabels=labels)
        ax.legend(fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle('IG completeness: all 17 frozen targets, final accepted quadrature')
    finish(fig, '01_completeness')

    fig, axes = plt.subplots(1, 2, figsize=(14, 8), sharey=True)
    for ax, kind in zip(axes, KINDS):
        matrix = tokens[tokens.reference_kind == kind].groupby(['candidate_rank', 'token_position']).abs_ig.mean().unstack().loc[ranks]
        matrix = matrix.div(matrix.sum(axis=1).replace(0, np.nan), axis=0)
        im = ax.imshow(matrix, aspect='auto', vmin=0, vmax=1, cmap='viridis')
        ax.set(title=kind, yticks=np.arange(17), yticklabels=labels, xticks=np.arange(6),
               xticklabels=['The', 'subject', 'that', 'the', 'distractor', 'RC verb'])
        ax.tick_params(axis='x', rotation=40)
    fig.colorbar(im, ax=list(axes), label='Share of mean absolute IG (normalized within feature)', shrink=.7)
    fig.subplots_adjust(left=.24, right=.84, wspace=.15, bottom=.15, top=.92)
    fig.savefig(run / 'figures/02_token_feature_heatmap.png', dpi=160)
    plt.close(fig)

    s = summary[summary.reference_kind == 'multi_token'].set_index('candidate_rank').loc[ranks]
    fig, ax = plt.subplots(figsize=(11, 8))
    left = np.zeros(17)
    for role, color in zip(('subject', 'distractor', 'relative_verb'), colors):
        values = s[role+'_abs_ig_share'].values
        ax.barh(np.arange(17), values, left=left, label=role, color=color)
        left += np.nan_to_num(values)
    ax.set(yticks=np.arange(17), yticklabels=labels, xlim=(0, 1), xlabel='Within-feature share of mean absolute IG',
           title='Multi-token references: attribution by input role (causal visibility differs)')
    ax.invert_yaxis(); ax.legend(loc='lower right')
    finish(fig, '03_subject_distractor_verb')

    usable = iv[(iv.status == 'evaluated') & (iv.reference_kind == 'multi_token')]
    for k in (1, 2):
        frame = usable[usable.k == k]
        fig, ax = plt.subplots(figsize=(12, 6))
        if frame.empty:
            ax.text(.5, .5, 'Not estimable: insufficient legal alternative subsets', ha='center', transform=ax.transAxes)
        else:
            means = frame.groupby(['candidate_rank', 'policy']).activation_distance_reduction.mean().unstack()
            means = means.reindex([rank for rank in ranks if rank in means.index])
            y = np.arange(len(means))
            for offset, policy, color in zip((-.23, 0, .23), ('concept_top', 'random_exact', 'lowest'), colors):
                ax.barh(y+offset, means[policy], .23, label=policy, color=color)
            names = [labels[ranks.index(rank)] for rank in means.index]
            ax.set(yticks=y, yticklabels=names); ax.invert_yaxis(); ax.legend()
        ax.axvline(0, color='black', lw=.6)
        ax.set(title=f'Top-{k} restoration: descriptive means on comparable samples only',
               xlabel='Reduction in distance to clean feature activation (larger = closer)')
        finish(fig, f'04_top{k}_restoration')

    fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
    frame = usable[usable.k == 1]
    for ax, metric, title in zip(axes, ('activation_distance_reduction', 'margin_distance_reduction'),
                                  ('Feature activation recovery', 'Output margin recovery')):
        if frame.empty:
            ax.text(.5, .5, 'Not estimable', ha='center', transform=ax.transAxes)
            continue
        means = frame.groupby(['candidate_rank', 'policy'])[metric].mean().unstack()
        means = means.reindex([rank for rank in ranks if rank in means.index])
        y = np.arange(len(means))
        for off, policy, color in zip((-.18, .18), ('concept_top', 'direct_top'), colors):
            ax.barh(y+off, means[policy], .36, label=policy, color=color)
        ax.set(yticks=y, yticklabels=[labels[ranks.index(rank)] for rank in means.index],
               title=title, xlabel='Mean distance reduction (target-specific units)')
        ax.axvline(0, color='black', lw=.6); ax.legend()
    axes[0].invert_yaxis()
    finish(fig, '05_direct_vs_concept_restoration')

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, role in zip(axes, ('subject', 'distractor', 'relative_verb')):
        for p, marker, color in zip((1, 2, 5), ('o', 's', '^'), colors):
            rows = s[s.position == p]
            ax.scatter(rows.layer, rows[role+'_abs_ig_share'], marker=marker, color=color, label=f'target position {p}')
        ax.set(title=role, xlabel='SAE layer', xticks=[2, 3, 4, 5], ylim=(-.03, 1.03))
    axes[0].set_ylabel('Within-feature absolute IG share'); axes[-1].legend(fontsize=8)
    fig.suptitle('Attribution by layer and causal measurement position (each point = one feature)')
    finish(fig, '06_layer_distribution')

    fig, ax = plt.subplots(figsize=(10, 5))
    d = diagnostics[diagnostics.module != 'output_margin']
    counts = {'Non-converged': int((~d.converged).sum()),
              'Future-gradient violations': int((d.future_gradient_max > 1e-7).sum()),
              'Zero-gradient paths': int(d.zero_gradient.sum()),
              'Both endpoints zero': int(d.both_endpoints_zero.sum()),
              'Refined beyond 32 steps': int((d.steps > 32).sum()),
              'Non-comparable token tests': int((iv.status != 'evaluated').sum())}
    ax.barh(list(counts), list(counts.values()), color=colors[0])
    ax.set(xlabel='Count (diagnostic categories overlap; token tests count sample-feature-k)',
           title='Numerical diagnostics and structural comparison limits')
    for i, value in enumerate(counts.values()):
        ax.text(value, i, f' {value}', va='center')
    ax.invert_yaxis()
    finish(fig, '07_numerical_and_eligibility_counts')


def write_report(run, cfg, diagnostics, iv, summary):
    d = diagnostics[diagnostics.module != 'output_margin']
    s = summary[summary.reference_kind == 'multi_token']
    columns = ['module', 'position', 'feature_id', 'mean_completeness_error', 'max_completeness_error',
               'converged_count', 'k1_comparable_samples', 'k1_concept_minus_random_distance_reduction']
    # No optional tabulate dependency required.
    table = s.reindex(columns=columns).round(6).to_string(index=False)
    pre = json.loads((run / 'checkpoint/preflight.json').read_text())
    report = f'''# Experiment C: Token -> frozen SAE feature IG

## Status and provenance
Completed method-development analysis on the existing 320 examples / 80 source lexical families.
All 17 frozen feature identities are retained. Historical NPZ SHA256: `{cfg['source_sha256']}`.
This reuses previously inspected data and is NOT a fresh independent confirmation.
Protocol SHA256: `{digest_json(cfg)}`. Code SHA256: `{cfg['script_sha256']}`.

## Numerical checks
- SAE decoder vector maximum discrepancy: {pre['decoder_max_error']:.8g}.
- NNsight/native hook activation maximum discrepancy: {pre['nnsight_native_max_error']:.8g}.
- input_ids/inputs_embeds maximum discrepancy: {pre['ids_embeds_max_error']:.8g}.
- Completed concept paths: {len(d)}; converged: {int(d.converged.sum())}.
- Mean / maximum absolute completeness error: {d.completeness_error.mean():.8g} / {d.completeness_error.max():.8g}.
- Zero-gradient paths: {int(d.zero_gradient.sum())}; these are not automatically errors for inactive ReLUs.
- Both endpoints zero: {int(d.both_endpoints_zero.sum())}; this alone does not prove the entire path is zero.
- Maximum future-token raw gradient: {d.future_gradient_max.max():.8g}.
- Paths refined above 32 midpoint steps: {int((d.steps>32).sum())}.
- Fixed 64-step diagnostic sample IDs are in config.json. Additional refinement is triggered only by numerical criteria.

Acceptance rule: abs(sum IG - endpoint difference) <= {cfg['completeness_atol']} +
{cfg['completeness_rtol']} * abs(endpoint difference). Refined paths must also satisfy
L1(IG fine - IG coarse) <= {cfg['convergence_atol']} + {cfg['convergence_rtol']} * max(L1 fine, L1 coarse).
Relative errors for endpoint differences <= {cfg['near_zero']} are undefined (not set to zero).
`ig32` is preserved in the token files; `ig` is the final numerically accepted estimate.

## Feature summary (multi-token reference)
```
{table}
```

## Reference and intervention definitions
Contrastive IG integrates original corrupted -> clean embeddings. Only the subject token changes;
other token attributions are zero by the embedding difference, not evidence of absence of dependence.

Multi-token references are other frozen clean examples with the SAME subject/distractor number case,
but different subject noun, distractor noun and RC verb. Selection uses text and seed only.
All three content positions are token-aligned; arbitrary subsets can be restored without changing
number agreement. These references probe lexical/context differences within a number condition.
They are not a comprehensive baseline for all number information or the full receptive field.

Token ranking uses absolute IG, ties broken by position. Top-k, lowest-k, seeded random-k and direct-IG
top-k restore the SAME number of allowed causal-visible positions. `random_exact` is the exact
uniform expectation over all size-k subsets. A target with <= k eligible positions has no meaningful
alternative subset: its test is explicitly not estimable. p1/p2 targets therefore cannot support
multi-token ranking comparisons with these references. Flat rankings are separately flagged.

Raw activation recovery = intervened activation - reference activation. Oriented recovery multiplies
by sign(clean-reference); near-zero endpoint differences are excluded from this oriented metric.
Distance reduction = abs(clean-reference) - abs(clean-intervened), and penalizes overshoot.
For random_exact the distance reduction is averaged OVER interventions, not computed on their mean.
Model margins use the original clean-answer minus patch-answer logits for EVERY intervention.
Activation recovery and margin recovery have different units and are reported separately.

## Interpretation limits and next evidence
Numerical integration protocol version: {cfg['version']}; allowed steps: {cfg['steps']}.
Protocol amendment (if present): {json.dumps(cfg.get('numerical_amendment', {}), ensure_ascii=False)}.
The extended quadrature limit was introduced AFTER numerical failures were observed. It is a
documented numerical-method amendment, not an unchanged preregistered analysis. Acceptance
tolerances, target identities, input/reference pairs and token ranking definitions are unchanged.
Accepted parent estimates are retained; only unfinished paths are refined. Inherited paths and
the last available step-to-step comparison are identified in ig_diagnostics.csv.

All restoration comparisons are descriptive method-development results. No new significance tests
or independent-validation claims are made. Source and reference families reuse lexical items and
references, so 320 rows are not 320 independent observations. No selection is based on restoration
effects, and no failed feature is deleted. Direct IG is an output-target baseline; raw gradient
magnitudes are not compared across target types.

The two interventions (earlier feature -> output patching, and present token -> feature restoration)
support separate links. They do not identify full Token -> Feature -> Output causal mediation.
Next: freeze the reference policy, token-ranking metric and comparisons, then test on new lexical
families/templates; use a dependence-aware design before confirmation. Mediation requires additional
feature blocking/rescue interventions while changing input tokens.

## Files
config.json / dataset_audit.json / feature_manifest.csv: frozen definitions and identities.
token_concept_ig.csv / ig_diagnostics.csv: token scores and all numerical diagnostics.
token_intervention_results.csv: restoration outcomes and explicit non-comparability reasons.
direct_ig_baseline.csv: direct margin attribution on the same references and quadrature.
feature_summary.csv: all 17 targets, each reference type.
checkpoint/: frozen inputs, progress, preflight, runtime hashes and code snapshot.
logs/: full execution log. figures/: seven requested figure types (Top-1 and Top-2 separate).
'''
    (run / 'report.md').write_text(report, encoding='utf-8')


def branch_numerical_run(args):
    """User-triggered, CPU-only fork of the frozen v1 numerical checkpoint.

    Never edits the parent configuration, log, checkpoint, script or CSVs.
    No model loading / GPU work. All reusable accepted paths are copied exactly.
    """
    import fcntl
    parent = args.refine_from.resolve()
    cfg_path, state_path = parent / 'config.json', parent / 'checkpoint/state.npz'
    with open(parent / 'checkpoint/run.lock', 'rb') as parent_lock:
        try:
            fcntl.flock(parent_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Parent experiment is still running. Stop it before creating a refinement branch.')
        old_cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
        require(old_cfg['version'] == '1.0.0', 'This migration expects v1.0.0; use --resume for an existing v1.1 branch.')
        require(sha256(args.source) == old_cfg['source_sha256'], 'Historical NPZ changed; migration blocked.')
        require(old_cfg['protocol_sha256_without_self'] == digest_json(
            {k:v for k,v in old_cfg.items() if k!='protocol_sha256_without_self'}), 'Parent config checksum mismatch.')
        require(sha256(parent / 'checkpoint/inputs.npz') == old_cfg['inputs_sha256'], 'Parent input checksum mismatch.')
        require(sha256(parent / 'checkpoint/rc_concept_ig.py') == old_cfg['script_sha256'], 'Parent source snapshot changed.')
        with np.load(state_path, allow_pickle=False) as z:
            state = {key: np.array(z[key]) for key in z.files}
        require(str(state['protocol_sha256'].item()) == digest_json(old_cfg), 'Parent checkpoint protocol mismatch.')
        require(bool(state['preflight_complete']), 'Parent preflight was not completed; do not inherit unverified caches.')
        require(np.array_equal(state['done'], state['converged'].all(axis=2)), 'Parent completion masks disagree.')
        # Copy only data required for continuation; old result CSVs remain in the parent.
        run = parent / ('refinement_' + time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6])
        for name in ('checkpoint', 'logs', 'figures'):
            (run / name).mkdir(parents=True, exist_ok=False)
        for relative in ('checkpoint/inputs.npz', 'checkpoint/preflight.json', 'checkpoint/runtime.json',
                         'feature_manifest.csv', 'dataset_audit.json'):
            (run / relative).write_bytes((parent / relative).read_bytes())
        cfg = dict(old_cfg)
        cfg.update(version=VERSION, script_sha256=sha256(__file__), steps=[32,64,128,256,512,1024])
        cfg['numerical_amendment'] = {
            'parent_run': str(parent), 'parent_config_sha256': sha256(cfg_path),
            'parent_state_sha256': sha256(state_path), 'parent_script_sha256': old_cfg['script_sha256'],
            'reason': 'Observed non-convergence at 128 steps; extend only unresolved paths, preserve accepted paths.',
            'old_steps': old_cfg['steps'], 'new_steps': cfg['steps'],
            'tolerances_changed': False, 'targets_or_references_changed': False,
            'inherited_completed_pairs': int(state['done'].sum()),
            'inherited_accepted_paths': int(state['converged'].sum()),
            'scientific_scope': 'Numerical-method development amendment after observed diagnostic failures.'}
        cfg.pop('protocol_sha256_without_self')
        cfg['protocol_sha256_without_self'] = digest_json(cfg)
        shape = state['steps'].shape
        state['previous_steps'] = np.zeros(shape, np.int16)
        state['last_step_l1_difference'] = np.full(shape, np.nan)
        state['last_step_l1_tolerance'] = np.full(shape, np.nan)
        state['inherited_path'] = state['converged'].copy()
        for current_steps, previous_steps in ((64,32),(128,64)):
            mask = state['steps'] == current_steps
            current = state['ig'][mask]
            previous = state[f'ig{previous_steps}'][mask]
            require(np.isfinite(previous).all(), 'Missing parent quadrature needed to audit convergence.')
            state['previous_steps'][mask] = previous_steps
            state['last_step_l1_difference'][mask] = np.abs(current-previous).sum(-1)
            state['last_step_l1_tolerance'][mask] = cfg['convergence_atol'] + cfg['convergence_rtol'] * np.maximum(
                np.abs(current).sum(-1), np.abs(previous).sum(-1))
        atomic_json(run / 'config.json', cfg)
        (run / 'checkpoint/rc_concept_ig.py').write_bytes(Path(__file__).read_bytes())
        save_state(run, state, cfg)
        audit = json.loads((run / 'dataset_audit.json').read_text(encoding='utf-8'))
        audit['numerical_amendment'] = cfg['numerical_amendment']
        atomic_json(run / 'dataset_audit.json', audit)
        print('Copied accepted checkpoint paths; no GPU computation and no parent file changed.', flush=True)
        return run


def load_or_prepare(args):
    from transformers import AutoTokenizer
    targets, examples, history, audit = read_history(args.source)
    source_hash = audit['source_sha256']
    if args.resume:
        run = args.resume.resolve()
        cfg = json.loads((run / 'config.json').read_text(encoding='utf-8'))
        require(cfg['source_sha256'] == source_hash, 'Historical NPZ changed since this run was frozen.')
        require(cfg['targets'] == targets and cfg['examples'] == examples, 'Frozen identities changed.')
        require(cfg['script_sha256'] == sha256(__file__), 'Code changed: cannot mix implementations in one checkpoint.')
        require(cfg['inputs_sha256'] == sha256(run / 'checkpoint/inputs.npz'), 'Frozen inputs changed.')
        require(cfg['protocol_sha256_without_self'] == digest_json({k:v for k,v in cfg.items() if k!='protocol_sha256_without_self'}),
                'Frozen config checksum mismatch.')
        with np.load(run / 'checkpoint/inputs.npz', allow_pickle=False) as z:
            data = {key: np.array(z[key]) for key in z.files}
        state_path = run / 'checkpoint/state.npz'
        if state_path.exists():
            with np.load(state_path, allow_pickle=False) as z:
                state = {key: np.array(z[key]) for key in z.files}
            require(str(state['protocol_sha256'].item()) == digest_json(cfg), 'Checkpoint protocol mismatch.')
        else:
            state = initialize_state()
        return run, cfg, data, history, state
    base = args.output.resolve()
    run = base if not base.exists() or not any(base.iterdir()) else base / ('run_' + time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6])
    for name in ('checkpoint', 'logs', 'figures'):
        (run / name).mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, cache_dir=os.environ['HF_HUB_CACHE'])
    try:
        data, reference_plan = prepare_inputs(tokenizer, examples, args.seed)
    except Exception as exc:
        audit['input_preparation_error'] = str(exc)
        atomic_json(run / 'dataset_audit.json', audit)
        raise
    families = sorted({e['family_id'] for e in examples})
    diagnostic_families = set(np.random.default_rng(args.seed+1).choice(families, size=10, replace=False).tolist())
    diagnostic_ids = [i for i,e in enumerate(examples) if e['family_id'] in diagnostic_families]
    atomic_npz(run / 'checkpoint/inputs.npz', data)
    audit.update(reference_selection='Same number case; different subject, distractor, verb; seeded text-only selection.',
                 reference_plan=reference_plan, tokenization='Six one-word tokens, exact token alignment checked.',
                 attention_mask='All ones: all frozen prefixes have length six; no padding.',
                 excluded_samples=[], reused_existing_inspected_data=True)
    cfg = {'version': VERSION, 'model': MODEL, 'source_path': str(args.source.resolve()),
           'source_sha256': source_hash, 'script_sha256': sha256(__file__), 'targets': targets, 'examples': examples,
           'seed': args.seed, 'device': args.device, 'n_families': len(families), 'sample_batch': args.sample_batch,
           'alpha_microbatch': args.alpha_microbatch, 'max_hours_per_invocation': args.max_hours,
           'steps': [32, 64, 128, 256, 512, 1024], 'integration': 'midpoint', 'diagnostic_sample_ids': diagnostic_ids,
           'completeness_atol': .005, 'completeness_rtol': .03,
           'convergence_atol': .005, 'convergence_rtol': .05, 'near_zero': 1e-4,
           'gradient_future_atol': 1e-7, 'token_ranking': 'absolute IG; ties by lower token position',
           'intervention_k': [1,2], 'reference_policy': 'same_number_case_different_subject_distractor_verb',
           'random_policy': 'seeded subset plus exact uniform expectation over legal size-k subsets',
           'primary_restoration_summary': 'feature distance reduction, descriptive only; no confirmatory p values',
           'scope': 'exploratory method development on existing 320 inspected examples',
           'inputs_sha256': sha256(run / 'checkpoint/inputs.npz')}
    cfg['protocol_sha256_without_self'] = digest_json(cfg)
    atomic_json(run / 'config.json', cfg)
    atomic_json(run / 'dataset_audit.json', audit)
    atomic_csv(run / 'feature_manifest.csv', pd.DataFrame(targets))
    # Exact source snapshot makes each result directory independently reviewable.
    (run / 'checkpoint/rc_concept_ig.py').write_bytes(Path(__file__).read_bytes())
    return run, cfg, data, history, initialize_state()


def record_runtime(engine, run):
    import importlib.metadata
    from transformers.utils.hub import cached_file
    weight_path = None
    for name in ('model.safetensors', 'pytorch_model.bin'):
        try:
            weight_path = cached_file(MODEL, name, local_files_only=True, cache_dir=os.environ['HF_HUB_CACHE'])
        except OSError:
            continue
        if weight_path:
            break
    require(bool(weight_path), 'Cannot resolve model weights for checksum audit.')
    runtime = {'model_weights_sha256': sha256(weight_path), 'sae_sha256': engine.sae_hashes,
               'versions': {name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'nnsight', 'dictionary_learning')},
               'dtype': 'float32', 'attention': 'eager', 'tf32': False,
               'gpu': engine.torch.cuda.get_device_name() if engine.torch.cuda.is_available() else 'CPU',
               'hook_map': 'resid=layer.output[0]; attn=layer.attention.output[0]; mlp=layer.mlp.output'}
    path = run / 'checkpoint/runtime.json'
    if path.exists():
        require(json.loads(path.read_text()) == runtime, 'Runtime, weights or SAE checkpoints changed; cannot resume.')
    else:
        atomic_json(path, runtime)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stage', choices=['audit', 'preflight', 'run', 'report'], default='audit')
    parser.add_argument('--source', type=Path, default=ROOT / 'results/rc_equal_norm_comparison.npz')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/rc_concept_ig_overnight')
    parser.add_argument('--resume', type=Path, help='Exact existing run directory; verifies source/code/config/checkpoint hashes.')
    parser.add_argument('--refine-from', type=Path, help='CPU-only branch from a verified v1.0.0 run; requires --stage audit.')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=12)
    parser.add_argument('--sample-batch', type=int, default=5)
    parser.add_argument('--alpha-microbatch', type=int, default=4)
    parser.add_argument('--max-hours', type=float, default=10.)
    args = parser.parse_args()
    require(args.sample_batch > 0 and args.alpha_microbatch > 0 and 0 < args.max_hours <= 12,
            'Positive batches and max-hours in (0,12] required.')
    if args.stage == 'report':
        require(args.resume is not None, '--stage report requires --resume RUN_DIR.')
    if args.refine_from:
        require(args.stage == 'audit' and args.resume is None, '--refine-from requires --stage audit and no --resume.')
    return args


def main():
    args = parse_args()
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    started = time.monotonic()
    if args.refine_from:
        args.resume = branch_numerical_run(args)
    run, cfg, data, history, state = load_or_prepare(args)
    # OS lock is released even after an unclean exit; prevent two notebook cells writing one run.
    import fcntl
    lock = open(run / 'checkpoint/run.lock', 'a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('This run is already active. Do not launch a second process with the same --resume path.')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(run/'logs/run.log', encoding='utf-8')],
                        force=True)
    print('RUN_DIR=' + str(run), flush=True)
    logging.info('Experiment C %s, stage=%s; user-triggered execution.', VERSION, args.stage)
    status = {'stage': args.stage, 'run_dir': str(run), 'status': 'running', 'pid': os.getpid()}
    atomic_json(run / 'checkpoint/status.json', status)
    try:
        if args.stage == 'audit':
            save_state(run, state, cfg)
            logging.info('Audit frozen: 17 targets, 320 examples, 80 families; NO model/GPU computation in this stage.')
            status['status'] = 'audit_complete'
        elif args.stage == 'report':
            require(state['done'].all() and state.get('restoration_done', np.zeros(320,bool)).all(),
                    'Report blocked: IG or restoration computation incomplete.')
            summarize(run, cfg)
            status['status'] = 'complete'
        else:
            engine = Engine(cfg['targets'], cfg['device'], cfg['alpha_microbatch'])
            record_runtime(engine, run)
            preflight(engine, data, history, cfg, run, state)
            if args.stage == 'preflight':
                status['status'] = 'preflight_passed'
            else:
                run_main(engine, data, cfg, run, state, started)
                export_ig(engine, data, cfg, run, state)
                interventions(engine, data, cfg, run, state, started)
                summarize(run, cfg)
                status['status'] = 'complete'
        require(sha256(args.source) == cfg['source_sha256'], 'Historical source changed DURING this run!')
    except StopSafely as exc:
        save_state(run, state, cfg)
        status.update(status='paused', message=str(exc))
        logging.warning(str(exc))
    except Exception as exc:
        save_state(run, state, cfg)
        status.update(status='failed', error=str(exc), traceback=traceback.format_exc())
        logging.exception('Stopped; no failed numerical result is promoted to a conclusion.')
        raise
    finally:
        status['elapsed_seconds'] = time.monotonic()-started
        status['finished_ig_sample_reference_pairs'] = int(state['done'].sum())
        status['source_sha256_unchanged'] = sha256(args.source) == cfg['source_sha256']
        atomic_json(run / 'checkpoint/status.json', status)
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
    logging.info('Stage finished: %s; elapsed %.1f seconds.', status['status'], status['elapsed_seconds'])


if __name__ == '__main__':
    main()
