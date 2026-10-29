#!/usr/bin/env python3
"""Stage B only: reuse the saved Simple Agreement circuit and pretrained SAEs.

Commands: prepare -> smoke -> evaluate -> development -> confirm -> analyze.
Nothing in Stage A is executed. Existing scientific artifacts are read-only.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from lexicon import noun_pairs
from protocol import digest, file_sha, node_id, pair_id, safe_json, verify_splits

MODEL = "EleutherAI/pythia-70m-deduped"
SOURCE_NAMES = ["ablation.py", "attribution.py", "activation_utils.py", "loading_utils.py",
                "dictionary_loading_utils.py", "data_loading_utils.py", "circuit.py"]
SPLIT_NAMES = ["calibration", "smoke", "evaluation", "confirmation"]


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    # Exclusive creation prevents accidental overwrite of earlier experiments.
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(safe_json(value), f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path, rows, columns=None):
    import pandas as pd
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows, columns=columns)
    with Path(path).open("x", encoding="utf-8", newline="") as f:
        frame.to_csv(f, index=False, float_format="%.12g")


def journal(output, event, **fields):
    record = dict(time_utc=now(), event=event, **fields)
    with (output / "execution.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(safe_json(record), ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps(safe_json(record), ensure_ascii=False, allow_nan=False), flush=True)


def offline(cache):
    os.environ.update(HF_HOME=str(cache), HF_HUB_CACHE=str(Path(cache) / "hub"),
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4",
                      MKL_NUM_THREADS="4", PYTHONUNBUFFERED="1")


def load_circuit(path):
    import torch
    # Trusted, user-owned original SFC serialization includes SparseAct objects.
    from activation_utils import SparseAct
    data = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(data, dict) or not {"nodes", "examples"}.issubset(data):
        raise ValueError("Circuit must contain actual nodes and discovery examples")
    if not data["examples"]:
        raise ValueError("Cannot establish discovery-data independence without examples")
    shapes = {}
    pool = []
    for name, values in data["nodes"].items():
        if name == "y":
            continue
        if not isinstance(values, SparseAct) or values.act is None or values.act.ndim != 2:
            raise ValueError(f"Expected position-resolved SparseAct.act at {name}")
        if not torch.isfinite(values.act).all():
            raise ValueError(f"Nonfinite IE in {name}")
        layer = -1 if name == "embed" else int(name.rsplit("_", 1)[1])
        if name != "embed" and name.rsplit("_", 1)[0] not in {"attn", "mlp", "resid"}:
            raise ValueError(f"Unknown SAE hook identity {name}")
        shapes[name] = dict(act=list(values.act.shape), resc=list(values.resc.shape))
        # Rank act only, never the res/resc reconstruction error channels.
        n = min(20, values.act.numel())
        scores, indices = values.act.abs().flatten().topk(n)
        for absolute, index in zip(scores.tolist(), indices.tolist()):
            position, feature = divmod(index, values.act.shape[1])
            score = float(values.act[position, feature])
            pool.append(dict(submodule=name, layer=layer, feature_id=feature,
                             token_position=position, sfc_ie_score=score,
                             abs_ie_score=absolute,
                             node_id=node_id(name, layer, position, feature)))
    if len({s["act"][0] for s in shapes.values()}) != 1:
        raise ValueError("Mixed circuit sequence lengths")
    pool.sort(key=lambda e: (-e["abs_ie_score"], e["node_id"]))
    return data, shapes, [dict(candidate_rank=i + 1, **row) for i, row in enumerate(pool[:20])]


def sae_paths():
    root = REPO / "dictionaries/pythia-70m-deduped"
    return [root / "embed/10_32768/ae.pt"] + [
        root / f"{kind}_out_layer{layer}/10_32768/ae.pt"
        for layer in range(6) for kind in ("attn", "mlp", "resid")]


def jsonlines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def prepare(args):
    # HF cache constants are initialized at first import; set them beforehand.
    offline(args.hf_home)
    import torch
    from transformers import AutoTokenizer
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    if REPO not in output.parents or not output.is_relative_to(REPO / "results"):
        raise ValueError("New output must be inside this repository's results/ directory")
    circuit_path = args.circuit.resolve()
    data, shapes, candidates = load_circuit(circuit_path)
    if len(candidates) != 20:
        raise ValueError("This protocol requires exactly the original Top-20")
    length = next(iter(shapes.values()))["act"][0]
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True,
                                              cache_dir=str(Path(args.hf_home) / "hub"))
    old_train = jsonlines(REPO / "data/simple_train.json")
    old_test = jsonlines(REPO / "data/simple_test.json")
    old_all = old_train + old_test
    old_prompts = {e[k] for e in old_all for k in ("clean_prefix", "patch_prefix")}
    original_discovery = data["examples"]
    if not all(e in old_train for e in original_discovery):
        raise ValueError("Circuit discovery examples are not from the recorded simple_train")
    if any(len(tokenizer(e[k]).input_ids) != length for e in original_discovery
           for k in ("clean_prefix", "patch_prefix")):
        raise ValueError("Discovery prompts disagree with circuit positions")
    answer_pairs = set()
    for e in old_all:
        if e["case"] == "singular":
            answer_pairs.add((e["clean_answer"], e["patch_answer"]))
        elif e["case"] == "plural":
            answer_pairs.add((e["patch_answer"], e["clean_answer"]))
        else:
            raise ValueError("Unknown original number label")
    answer_pairs = sorted(answer_pairs)
    if set(answer_pairs) != {(" is", " are"), (" does", " do"),
                             (" goes", " go"), (" has", " have")}:
        raise ValueError("Review the protocol for a different original answer vocabulary")
    # Avoid splitting spelling variants of the same lexical subject.
    aliases = {"advisor", "neighbour", "traveller"}
    eligible, excluded = [], []
    for singular, plural in noun_pairs():
        reason = None
        if singular in aliases:
            reason = "spelling_variant"
        elif any("The " + w in old_prompts for w in (singular, plural)):
            reason = "previously_exposed_subject"
        elif any(len(tokenizer("The " + w).input_ids) != length for w in (singular, plural)):
            reason = "circuit_token_alignment"
        if reason:
            excluded.append(dict(singular=singular, plural=plural, reason=reason))
        else:
            eligible.append((singular, plural))
    counts = dict(zip(SPLIT_NAMES, [args.calibration_lemmas, args.smoke_lemmas,
                                   args.evaluation_lemmas, args.confirmation_lemmas]))
    if min(counts.values()) < 2 or counts["smoke"] not in range(4, 9):
        raise ValueError("Use at least two clusters per split and 8-16 smoke samples")
    if sum(counts.values()) > len(eligible):
        raise ValueError(f"Only {len(eligible)} novel aligned noun pairs, need {sum(counts.values())}")
    np.random.default_rng(args.seed).shuffle(eligible)
    splits, start = {}, 0
    for name, count in counts.items():
        examples = []
        for i, (singular, plural) in enumerate(eligible[start:start + count]):
            singular_answer, plural_answer = answer_pairs[i % len(answer_pairs)]
            for case in ("singular", "plural"):
                clean, patch = (singular, plural) if case == "singular" else (plural, singular)
                ca, pa = ((singular_answer, plural_answer) if case == "singular"
                          else (plural_answer, singular_answer))
                e = dict(clean_prefix="The " + clean, patch_prefix="The " + patch,
                         clean_answer=ca, patch_answer=pa, case=case, lemma=singular,
                         plural_form=plural, verb_pair=singular_answer.strip() + "/" + plural_answer.strip(),
                         split=name, stimulus_source="predeclared_novel_count_noun_lexicon")
                for prefix, answer in ((e["clean_prefix"], ca), (e["patch_prefix"], pa)):
                    if (len(tokenizer(answer).input_ids) != 1 or
                        tokenizer(prefix).input_ids + tokenizer(answer).input_ids !=
                            tokenizer(prefix + answer).input_ids):
                        raise ValueError(f"Answer token boundary mismatch for {e}")
                e["clean_answer_id"] = tokenizer(ca).input_ids[0]
                e["patch_answer_id"] = tokenizer(pa).input_ids[0]
                e["cluster_id"] = pair_id(e)
                e["sample_id"] = digest([name, e["cluster_id"], case, ca, pa])[:24]
                examples.append(e)
        splits[name] = examples
        start += count
    verify_splits(splits, old_prompts)
    # Record an independent pre-inference audit of all source inputs.
    paths = sae_paths()
    if not all(p.is_file() and p.stat().st_size for p in paths):
        raise FileNotFoundError("The existing 19 pretrained SAE files are incomplete")
    model_cache = Path(args.hf_home) / "hub/models--EleutherAI--pythia-70m-deduped"
    revisions = sorted(p.name for p in (model_cache / "snapshots").glob("*"))
    if len(revisions) != 1:
        raise ValueError(f"Pin the cached model revision unambiguously; found {revisions}")
    audit = dict(time_utc=now(), python=sys.executable, python_version=sys.version,
                 platform=platform.platform(), model=MODEL, model_revision=revisions[0],
                 model_cache=str(model_cache), hf_home=str(args.hf_home.resolve()),
                 versions={p: metadata.version(p) for p in ["torch", "nnsight", "transformers",
                           "dictionary_learning", "numpy", "pandas", "scipy", "matplotlib"]},
                 cuda_available=torch.cuda.is_available(), cuda_build=torch.version.cuda,
                 gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                 core_sources={n: dict(path=str(REPO / n), sha256=file_sha(REPO / n)) for n in SOURCE_NAMES},
                 sae_weights=[dict(path=str(p), bytes=p.stat().st_size, sha256=file_sha(p)) for p in paths],
                 circuit=dict(path=str(circuit_path), sha256=file_sha(circuit_path),
                              keys=list(data), node_shapes=shapes, discovery_rows=len(original_discovery)),
                 original_data={n: dict(path=str(REPO / "data" / n), sha256=file_sha(REPO / "data" / n))
                                for n in ("simple_train.json", "simple_test.json")})
    config = dict(model=MODEL, revision=revisions[0], circuit=str(circuit_path),
                  hf_home=str(args.hf_home.resolve()), device=args.device, seed=args.seed,
                  batch_size=args.batch_size, bootstrap_repeats=args.bootstrap_repeats,
                  circuit_length=length, candidates=20, smoke_candidates=5,
                  methods=["mean", "counterfactual"], controls_per_candidate=1,
                  error_handling="retain original clean residual at the sole intervened hook",
                  intervention="x + (replacement - clean_feature) * decoder_column at one token",
                  primary_baseline="fixed patch-feature mean on independent calibration subjects",
                  match_tolerances=dict(activation_ratio=[0.5, 2.0], frequency_difference=0.15,
                                        counterfactual_delta_ratio=[0.5, 2.0]),
                  criteria=dict(min_abs_mean_effect=0.05, fdr=0.05,
                                min_direction_consistency=0.65, min_changed_fraction=0.10),
                  numerical=dict(logit_atol=2e-4, logit_rtol=2e-5,
                                 margin_atol=3e-4, margin_rtol=2e-5, effect_epsilon=5e-4,
                                 original_function_margin_atol=1e-3),
                  split_lemmas=counts)
    protocol = dict(frozen_before_inference=True, created_utc=now(), config=config,
                    data_hashes={n: digest(e) for n, e in splits.items()},
                    candidate_hash=digest(candidates),
                    selection_rule="primary mean effect gate in evaluation and confirmation, same sign; "
                                   "counterfactual CI excludes zero in both splits with same sign as primary",
                    control_rule="paired mean absolute effect differences; match failures are disclosed and "
                                 "excluded from claims of successful activation matching",
                    multiple_testing="BH within 20 fixed candidates, separately per intervention and split; "
                                     "40 feature-control contrasts per intervention and split",
                    bootstrap="5000 subject-pair cluster resamples; both number orientations move together",
                    confirmation_use="not read by the model before development decisions are written",
                    result_scope="new lexical subjects under the same two-token grammar template; "
                                 "no model-accuracy or output-effect filtering")
    output.mkdir(parents=True, exist_ok=False)
    (output / "datasets").mkdir()
    write_json(output / "config.json", config)
    write_json(output / "protocol.json", protocol)
    write_json(output / "resource_audit.json", audit)
    write_csv(output / "candidate_features.csv", candidates)
    write_csv(output / "lexicon_exclusions.csv", excluded)
    for name, examples in splits.items():
        write_json(output / "datasets" / f"{name}.json", examples)
    train_pairs = {pair_id(e) for e in old_train}
    test_pairs = {pair_id(e) for e in old_test}
    write_json(output / "split_integrity.json", dict(
        original_train_rows=len(old_train), original_test_rows=len(old_test),
        original_train_subject_pairs=len(train_pairs), original_test_subject_pairs=len(test_pairs),
        original_train_test_subject_pair_overlap=len(train_pairs & test_pairs),
        discovery_subject_pairs=len({pair_id(e) for e in original_discovery}),
        conservative_exclusion="all original simple_train AND simple_test prompts, not only known first40",
        novel_eligible_subject_pairs=len(eligible),
        new_split_rows={n: len(e) for n, e in splits.items()},
        new_split_subject_pairs=counts, pair_overlap=0, prompt_overlap=0,
        historical_use_caveat="full prior manual history cannot be reconstructed; all original simple "
                             "subjects are therefore excluded",
        provenance="Human-authored morphological noun pairs; all effects require actual pretrained-model inference"))
    journal(output, "prepare_pass", command=shlex.join([sys.executable, *sys.argv]),
            candidates=len(candidates), split_rows={n: len(e) for n, e in splits.items()},
            script_hashes=script_hashes())


def script_hashes():
    return {p.name: file_sha(p) for p in sorted(HERE.glob("*.py"))}


def context(output):
    output = Path(output).resolve()
    config = read_json(output / "config.json")
    offline(config["hf_home"])
    protocol = read_json(output / "protocol.json")
    if config != protocol["config"]:
        raise ValueError("Frozen configuration was changed")
    import pandas as pd
    candidates = pd.read_csv(output / "candidate_features.csv").to_dict("records")
    # CSV round-tripping slightly changes floats; verify against frozen tensors.
    data, _, actual = load_circuit(config["circuit"])
    if digest(actual) != protocol["candidate_hash"]:
        raise ValueError("Original circuit Top-20 changed since protocol freeze")
    if len(candidates) != len(actual):
        raise ValueError("Candidate count changed since prepare")
    for row, truth in zip(candidates, actual):
        if row["node_id"] != truth["node_id"] or not np.isclose(row["sfc_ie_score"], truth["sfc_ie_score"], atol=1e-10):
            raise ValueError("Candidate CSV changed since prepare")
    audit = read_json(output / "resource_audit.json")
    if file_sha(config["circuit"]) != audit["circuit"]["sha256"]:
        raise ValueError("Original circuit bytes changed")
    for n, info in audit["core_sources"].items():
        if file_sha(REPO / n) != info["sha256"]:
            raise ValueError(f"Original SFC source changed: {n}")
    return output, config, candidates


def examples_for(output, name):
    data = read_json(output / "datasets" / f"{name}.json")
    protocol = read_json(output / "protocol.json")
    if digest(data) != protocol["data_hashes"][name]:
        raise ValueError(f"Frozen {name} stimuli changed")
    return data


def runtime(config):
    import torch
    from nnsight import LanguageModel
    from dictionary_loading_utils import load_saes_and_submodules
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the selected existing SFC environment")
    torch.set_num_threads(4)
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = LanguageModel(MODEL, revision=config["revision"], local_files_only=True,
                          cache_dir=str(Path(config["hf_home"]) / "hub"),
                          device_map=config["device"], dispatch=True,
                          torch_dtype=torch.float32, attn_implementation="eager")
    model.eval()
    modules, dictionaries = load_saes_and_submodules(
        model, include_embed=True, dtype=torch.float32, device=config["device"])
    by_name = {s.name: s for s in modules}
    for s, dictionary in dictionaries.items():
        dictionary.eval()
        dictionary.requires_grad_(False)
        if dictionary.decoder.weight.shape != (512, dictionary.dict_size):
            raise ValueError(f"Unexpected decoder orientation at {s.name}")
    if model.config._name_or_path != MODEL:
        raise ValueError("The model identifier no longer selects the original Pythia SAE branch")
    return model, by_name, dictionaries


def metric(model, examples, device):
    import torch
    clean_ids = torch.tensor([e["clean_answer_id"] for e in examples], device=device)
    patch_ids = torch.tensor([e["patch_answer_id"] for e in examples], device=device)
    logits = model.output.logits[:, -1, :]
    return (torch.gather(logits, -1, clean_ids[:, None]).squeeze(-1)
            - torch.gather(logits, -1, patch_ids[:, None]).squeeze(-1))


def capture(model, by_name, dictionaries, groups, examples, key, device):
    import torch
    features = {}
    with torch.no_grad(), model.trace([e[key] for e in examples]):
        for name, position in groups:
            s = by_name[name]
            features[name, position] = dictionaries[s].encode(
                s.get_activation()[:, position, :]).save()
        margin = metric(model, examples, device).save()
    features = {k: v.value.detach().cpu().double() for k, v in features.items()}
    if not all(torch.isfinite(v).all() for v in features.values()):
        raise ValueError("Nonfinite SAE activations")
    return margin.value.detach().cpu().double().numpy(), features


def calibration(output, config, candidates, model, by_name, dictionaries):
    import torch
    from protocol import seeded_rng
    folder = output / "design"
    folder.mkdir(exist_ok=False)
    examples = examples_for(output, "calibration")
    groups = sorted({(r["submodule"], r["token_position"]) for r in candidates})
    totals = {}
    for begin in range(0, len(examples), config["batch_size"]):
        batch = examples[begin:begin + config["batch_size"]]
        _, clean = capture(model, by_name, dictionaries, groups, batch, "clean_prefix", config["device"])
        _, patch = capture(model, by_name, dictionaries, groups, batch, "patch_prefix", config["device"])
        for group in groups:
            c, p = clean[group], patch[group]
            diff = (c - p).abs()
            values = torch.stack((c.abs().sum(0), (c > 1e-6).double().sum(0), p.sum(0),
                                  diff.sum(0), (diff > 1e-6).double().sum(0)))
            totals[group] = totals.get(group, torch.zeros_like(values)) + values
        journal(output, "calibration_batch", completed=min(begin + len(batch), len(examples)), total=len(examples))
    stats = {k: (v / len(examples)).numpy() for k, v in totals.items()}
    with (folder / "calibration_stats.npz").open("xb") as f:
        np.savez_compressed(f, **{f"{name}__pos{p}": v for (name, p), v in stats.items()})
    circuit, _, _ = load_circuit(config["circuit"])
    used = set()
    targets = []
    rng = seeded_rng(config["seed"], "uniform_random_controls")
    for candidate in candidates:
        rank = int(candidate["candidate_rank"])
        name, pos, feature = candidate["submodule"], int(candidate["token_position"]), int(candidate["feature_id"])
        values = stats[name, pos]
        width = values.shape[1]
        excluded = {int(r["feature_id"]) for r in candidates
                    if r["submodule"] == name and int(r["token_position"]) == pos}
        available = np.array([i for i in range(width) if i not in excluded and (name, pos, i) not in used])
        random_id = int(rng.choice(available))
        used.add((name, pos, random_id))
        available = available[available != random_id]
        ref = values[:, feature]
        ratios = (values[[0, 3]][:, available] + 1e-6) / (ref[[0, 3], None] + 1e-6)
        freq_diff = np.abs(values[1, available] - ref[1])
        good = (((ratios >= 0.5) & (ratios <= 2.0)).all(0) & (freq_diff <= 0.15))
        distances = (np.log(ratios) ** 2).sum(0)
        distances += (freq_diff / 0.15) ** 2
        choices = np.flatnonzero(good) if good.any() else np.arange(len(available))
        best = int(choices[np.argmin(distances[choices])])
        matched_id = int(available[best])
        used.add((name, pos, matched_id))
        for group, fid in [("sfc", feature), ("random", random_id), ("matched", matched_id)]:
            identity = node_id(name, candidate["layer"], pos, fid)
            targets.append(dict(candidate_rank=rank, group=group, node_id=identity,
                target_node_id=candidate["node_id"], submodule=name, layer=int(candidate["layer"]),
                token_position=pos, feature_id=fid,
                sfc_ie_score=float(circuit["nodes"][name].act[pos, fid]),
                target_sfc_ie_score=float(candidate["sfc_ie_score"]),
                calibration_mean_abs_activation=float(values[0, fid]),
                calibration_activation_frequency=float(values[1, fid]),
                mean_replacement=float(values[2, fid]),
                calibration_mean_abs_counterfactual_delta=float(values[3, fid]),
                calibration_changed_frequency=float(values[4, fid]),
                match_within_tolerance=bool(good[best]) if group == "matched" else None,
                match_distance=float(distances[best]) if group == "matched" else None,
                matching_eligible_count=int(good.sum()) if group == "matched" else None))
    write_csv(folder / "intervention_targets.csv", targets)
    write_json(folder / "completed.json", dict(time_utc=now(), target_hash=digest(targets),
               stats_hash=file_sha(folder / "calibration_stats.npz"),
               targets_csv_hash=file_sha(folder / "intervention_targets.csv"),
               sample_hash=digest(examples), control_selection_uses_output_effects=False,
               random_pool="uniform full SAE dictionary, excluding Top-20 identities and earlier controls",
               matching="same submodule/layer/position; clean activation mean/frequency and paired activation delta",
               unmatched_ranks=[r["candidate_rank"] for r in targets if r["group"] == "matched" and not r["match_within_tolerance"]]))
    return targets


def load_targets(output):
    import pandas as pd
    manifest = read_json(output / "design/completed.json")
    path = output / "design/intervention_targets.csv"
    if file_sha(path) != manifest["targets_csv_hash"]:
        raise ValueError("Control identities or baseline means changed")
    return pd.read_csv(path).to_dict("records")


def intervene(model, submodule, direction, position, delta, batch, device, full_logits=False):
    import torch
    delta = torch.as_tensor(delta, dtype=torch.float32, device=device)
    with torch.no_grad(), model.trace([e["clean_prefix"] for e in batch]):
        x = submodule.get_activation()
        edited = x.clone()
        edited[:, position, :] = x[:, position, :] + delta[:, None] * direction[None, :]
        submodule.set_activation(edited)
        out = (model.output.logits if full_logits else metric(model, batch, device)).save()
    result = out.value.detach().cpu().double().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite intervened model output")
    return result


def noop_and_reference(output, config, candidates, model, by_name, dictionaries):
    import torch
    from activation_utils import SparseAct
    from ablation import run_with_ablations
    folder = output / "noop"
    folder.mkdir(exist_ok=False)
    batch = examples_for(output, "smoke")[:8]
    with torch.no_grad(), model.trace([e["clean_prefix"] for e in batch]):
        original = model.output.logits.save()
    original = original.value.detach().cpu()
    idx = torch.arange(len(batch))
    clean_ids = torch.tensor([e["clean_answer_id"] for e in batch])
    patch_ids = torch.tensor([e["patch_answer_id"] for e in batch])
    original_margin = original[idx, -1, clean_ids] - original[idx, -1, patch_ids]
    numerical = config["numerical"]
    rows = []
    groups = sorted({(r["submodule"], int(r["token_position"])) for r in candidates})
    for name, position in groups:
        s, d = by_name[name], dictionaries[by_name[name]]
        with torch.no_grad(), model.trace([e["clean_prefix"] for e in batch]):
            x = s.get_activation()
            features = d.encode(x)
            residual = x - d.decode(features)
            activation = x.save()
            original_features = features.save()
            s.set_activation(d.decode(features.clone()) + residual)
            reinserted = model.output.logits.save()
        torch.testing.assert_close(reinserted.value.detach().cpu(), original,
                                   atol=numerical["logit_atol"], rtol=numerical["logit_rtol"])
        direct = intervene(model, s, d.decoder.weight[:, 0].detach(), position,
                           np.zeros(len(batch)), batch, config["device"], full_logits=True)
        np.testing.assert_allclose(direct, original.double().numpy(),
                                   atol=numerical["logit_atol"], rtol=numerical["logit_rtol"])
        # On real activations, verify residual-preserving SAE reconstruction is
        # algebraically equivalent to editing just one decoder column/token.
        for candidate in [r for r in candidates if r["submodule"] == name][:1]:
            fid = int(candidate["feature_id"])
            f = original_features.value.detach()
            raw = activation.value.detach()
            altered = f.clone()
            altered[:, position, fid] = 0
            reconstructed = d.decode(altered) + (raw - d.decode(f))
            expected = raw.clone()
            expected[:, position] -= f[:, position, fid, None] * d.decoder.weight[:, fid][None, :]
            torch.testing.assert_close(reconstructed, expected, atol=1e-4, rtol=2e-5)
            mask = torch.ones_like(f, dtype=torch.bool)
            mask[:, position, fid] = False
            if not torch.equal(altered[mask], f[mask]):
                raise AssertionError("A non-target SAE coordinate was edited")
        rows.append(dict(submodule=name, token_position=position,
                         reconstruction_noop_max_logit_error=float((reinserted.value.cpu() - original).abs().max()),
                         reconstruction_noop_max_margin_error=float((reinserted.value.cpu()[idx, -1, clean_ids]
                             - reinserted.value.cpu()[idx, -1, patch_ids] - original_margin).abs().max()),
                         decoder_delta_noop_max_logit_error=float(np.max(abs(direct - original.double().numpy()))),
                         residual_preserving_identity_pass=True))
        journal(output, "noop_hook_pass", **rows[-1])
    targets = load_targets(output)
    checks = []
    for candidate in [r for r in targets if r["group"] == "sfc"][:config["smoke_candidates"]]:
        name, pos, fid = candidate["submodule"], int(candidate["token_position"]), int(candidate["feature_id"])
        s, d = by_name[name], dictionaries[by_name[name]]
        baseline, clean = capture(model, by_name, dictionaries, [(name, pos)], batch, "clean_prefix", config["device"])
        _, patch = capture(model, by_name, dictionaries, [(name, pos)], batch, "patch_prefix", config["device"])
        for method in config["methods"]:
            replacement = (np.full(len(batch), candidate["mean_replacement"]) if method == "mean"
                           else patch[name, pos][:, fid].numpy())
            delta = replacement - clean[name, pos][:, fid].numpy()
            direct = intervene(model, s, d.decoder.weight[:, fid].detach(), pos, delta, batch, config["device"])
            keep = torch.ones((config["circuit_length"], d.dict_size), device=config["device"], dtype=torch.bool)
            keep[pos, fid] = False
            masks = {s: SparseAct(act=keep, resc=torch.ones((config["circuit_length"], 1),
                                                         device=config["device"], dtype=torch.bool))}
            if method == "mean":
                replacement_mean = float(candidate["mean_replacement"])
                def ablation_fn(state):
                    return SparseAct(act=torch.full_like(state.act, replacement_mean), res=state.res)
            else:
                def ablation_fn(state):
                    return state
            reference = run_with_ablations([e["clean_prefix"] for e in batch],
                [e["patch_prefix"] for e in batch], model, [s], dictionaries, masks,
                metric_fn=lambda m: metric(m, batch, config["device"]),
                ablation_fn=ablation_fn, handle_errors="keep").detach().cpu().double().numpy()
            np.testing.assert_allclose(direct, reference,
                atol=numerical["original_function_margin_atol"], rtol=numerical["margin_rtol"])
            checks.append(dict(node_id=candidate["node_id"], method=method,
                               max_margin_error=float(np.max(abs(direct - reference)))))
    write_csv(folder / "hook_checks.csv", rows)
    write_csv(folder / "original_ablation_reference_checks.csv", checks)
    write_json(folder / "completed.json", dict(status="PASS", time_utc=now(),
               full_logit_noop_hooks=len(rows), original_function_comparisons=len(checks),
               max_noop_logit_error=max(r["reconstruction_noop_max_logit_error"] for r in rows),
               max_reference_margin_error=max(r["max_margin_error"] for r in checks),
               tolerances=numerical))


def run_trials(output, config, model, by_name, dictionaries, targets, split, folder):
    import torch
    import pandas as pd
    examples = examples_for(output, split)
    # Baselines must be identical across all nodes, methods and control groups.
    baselines = {}
    records_written = 0
    for group in ("sfc", "random", "matched"):
        selected = [r for r in targets if r["group"] == group]
        if not selected:
            continue
        path = folder / f"{group}_per_sample.csv"
        with path.open("x", encoding="utf-8", newline="") as handle:
            first = True
            groups = sorted({(r["submodule"], int(r["token_position"])) for r in selected})
            for begin in range(0, len(examples), config["batch_size"]):
                batch = examples[begin:begin + config["batch_size"]]
                baseline, clean = capture(model, by_name, dictionaries, groups, batch,
                                          "clean_prefix", config["device"])
                _, patch = capture(model, by_name, dictionaries, groups, batch,
                                   "patch_prefix", config["device"])
                for e, value in zip(batch, baseline):
                    if e["sample_id"] in baselines and abs(baselines[e["sample_id"]] - value) > 1e-6:
                        raise AssertionError("Baseline changed across control groups")
                    baselines[e["sample_id"]] = float(value)
                records = []
                for target in selected:
                    name, pos, fid = target["submodule"], int(target["token_position"]), int(target["feature_id"])
                    s = by_name[name]
                    direction = dictionaries[s].decoder.weight[:, fid].detach()
                    direction_norm = float(direction.norm().item())
                    clean_feature = clean[name, pos][:, fid].numpy()
                    patch_feature = patch[name, pos][:, fid].numpy()
                    for method in config["methods"]:
                        replacement = (np.full(len(batch), target["mean_replacement"])
                                       if method == "mean" else patch_feature)
                        feature_delta = replacement - clean_feature
                        ablated = intervene(model, s, direction, pos, feature_delta,
                                            batch, config["device"])
                        effect = baseline - ablated
                        for i, e in enumerate(batch):
                            records.append(dict(split=split, sample_id=e["sample_id"],
                                cluster_id=e["cluster_id"], lemma=e["lemma"], case=e["case"],
                                verb_pair=e["verb_pair"], clean_prefix=e["clean_prefix"],
                                patch_prefix=e["patch_prefix"], clean_answer=e["clean_answer"],
                                patch_answer=e["patch_answer"], group=group, method=method,
                                candidate_rank=int(target["candidate_rank"]),
                                node_id=target["node_id"], target_node_id=target["target_node_id"],
                                submodule=name, layer=int(target["layer"]), token_position=pos,
                                feature_id=fid, sfc_ie_score=float(target["sfc_ie_score"]),
                                target_sfc_ie_score=float(target["target_sfc_ie_score"]),
                                original_margin=float(baseline[i]), ablated_margin=float(ablated[i]),
                                delta_margin=float(effect[i]), abs_delta_margin=float(abs(effect[i])),
                                clean_feature_activation=float(clean_feature[i]),
                                replacement_feature_activation=float(replacement[i]),
                                feature_delta=float(feature_delta[i]),
                                intervention_l2=float(abs(feature_delta[i]) * direction_norm),
                                clean_margin_positive=bool(baseline[i] > 0),
                                ablated_margin_positive=bool(ablated[i] > 0)))
                pd.DataFrame(records).to_csv(handle, index=False, header=first, float_format="%.12g")
                handle.flush()
                first = False
                records_written += len(records)
                journal(output, "intervention_batch", split=split, group=group,
                        completed=min(begin + len(batch), len(examples)), total=len(examples),
                        nodes=len(selected), rows=len(records))
        check = pd.read_csv(path)
        keys = ["node_id", "method", "sample_id"]
        expected = len(selected) * len(config["methods"]) * len(examples)
        if len(check) != expected or check.duplicated(keys).any():
            raise AssertionError("Missing or duplicated intervention rows")
        np.testing.assert_allclose(check.delta_margin, check.original_margin - check.ablated_margin,
                                   atol=2e-9, rtol=2e-9)
        if not np.isfinite(check[["original_margin", "ablated_margin", "delta_margin"]]).all().all():
            raise AssertionError("Nonfinite saved effects")
    write_json(folder / "completed.json", dict(status="PASS", split=split, time_utc=now(),
               samples=len(examples), subject_pairs=len({e["cluster_id"] for e in examples}),
               intervention_rows=records_written, script_hashes=script_hashes(),
               csv_hashes={p.name: file_sha(p) for p in folder.glob("*_per_sample.csv")},
               peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
               checks=["common baseline", "unique sample/node/method", "delta arithmetic", "finite outputs"]))


def smoke(output):
    output, config, candidates = context(output)
    if (output / "smoke").exists() or (output / "design").exists():
        raise FileExistsError("Smoke outputs already exist; inspect failures before starting a new run")
    model, by_name, dictionaries = runtime(config)
    targets = calibration(output, config, candidates, model, by_name, dictionaries)
    # Full-output noop and original SFC reference equivalence must pass first.
    noop_and_reference(output, config, candidates, model, by_name, dictionaries)
    folder = output / "smoke"
    folder.mkdir(exist_ok=False)
    tiny = [r for r in targets if r["candidate_rank"] <= config["smoke_candidates"]]
    run_trials(output, config, model, by_name, dictionaries, tiny, "smoke", folder)
    journal(output, "smoke_pass", sfc_features=config["smoke_candidates"],
            samples=len(examples_for(output, "smoke")), methods=config["methods"],
            includes_small_controls=True)


def evaluate(output, split):
    output, config, _ = context(output)
    if read_json(output / "smoke/completed.json")["status"] != "PASS":
        raise RuntimeError("Small GPU experiment has not passed")
    if split == "confirmation":
        frozen = read_json(output / "development/decisions.json")
        if frozen["protocol_sha256"] != file_sha(output / "protocol.json"):
            raise ValueError("Protocol changed after development selection")
        for name, sha in frozen["development_data_sha256"].items():
            if file_sha(output / "evaluation" / name) != sha:
                raise ValueError("Development effects changed after decisions were frozen")
    folder = output / split
    if folder.exists():
        raise FileExistsError(f"Refusing to overwrite {folder}")
    model, by_name, dictionaries = runtime(config)
    targets = load_targets(output)
    folder.mkdir(exist_ok=False)
    run_trials(output, config, model, by_name, dictionaries, targets, split, folder)
    journal(output, f"{split}_pass", nodes=len(targets), methods=config["methods"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="CPU resource audit, export Top-20, freeze protocol and new stimuli")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--circuit", type=Path, default=REPO / "circuits/pythia-70m-deduped_simple_train_n100_aggnone_node0.2.pt")
    p.add_argument("--hf-home", type=Path, default=Path("/root/autodl-tmp/.cache/huggingface"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=20261017)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--bootstrap-repeats", type=int, default=5000)
    p.add_argument("--calibration-lemmas", type=int, default=24)
    p.add_argument("--smoke-lemmas", type=int, default=6)
    p.add_argument("--evaluation-lemmas", type=int, default=50)
    p.add_argument("--confirmation-lemmas", type=int, default=50)
    for name in ("smoke", "evaluate", "development", "confirm", "analyze"):
        p = sub.add_parser(name)
        p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare" and (args.batch_size < 1 or args.bootstrap_repeats < 1000):
        parser.error("Positive batch size and at least 1000 bootstrap repeats required")
    try:
        if args.command == "prepare":
            prepare(args)
        else:
            if not args.output.is_dir():
                raise FileNotFoundError("Run prepare first with this output directory")
            journal(args.output, "command_start", command=shlex.join([sys.executable, *sys.argv]),
                    script_hashes=script_hashes())
            if args.command == "smoke":
                smoke(args.output)
            elif args.command == "evaluate":
                evaluate(args.output, "evaluation")
            elif args.command == "confirm":
                evaluate(args.output, "confirmation")
            else:
                from analyze import development, final_analysis
                if args.command == "development":
                    development(args.output)
                else:
                    final_analysis(args.output)
    except Exception as exc:
        if args.output.is_dir():
            journal(args.output, "command_failed", command=args.command,
                    error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
