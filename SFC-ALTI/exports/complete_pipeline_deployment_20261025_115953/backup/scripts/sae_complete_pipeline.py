#!/usr/bin/env python3
"""Run the complete configured transfer evaluation after development screening.

This is a separate worker: installing it never edits the running screening code.
SAE loading, secant fitting, Captum quadrature, upstream perturbations and paired
bootstrap are reused. No checkpoint training, K rescan or test-based selection.
"""
import argparse
import contextlib
import copy
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import sae_concept_workflow as common

TERMINAL = {"complete", "failed", "blocked_numerical_gate", "blocked_upstream"}


def read(path, default=None):
    return common.read_json(path, default)


def configure(raw):
    config = copy.deepcopy(raw)
    config["experiment"] = common.normalize_config(config["experiment"])
    output = Path(config["experiment"]["output"])
    project = Path(config["experiment"]["project"])
    for key in ("screening_run", "notebook", "confirmation_samples", "confirmation_protocol"):
        config[key] = str(Path(config[key]).resolve())
    if output == Path(config["screening_run"]) or not Path(config["screening_run"]).is_relative_to(project / "results"):
        raise ValueError("Pipeline needs a separate output and a project screening run")
    if config.get("fallback_rule") != "highest_development_f_then_lowest_residual_then_layer":
        raise ValueError("Specify the development-only fallback rule before evaluation")
    if config.get("layer_combination") != "mean_signed_class_normalized_weights;unweighted_sum":
        raise ValueError("Freeze the multi-layer aggregation before evaluation")
    if config.get("architecture") != "relu_l1":
        raise ValueError("Only the existing ReLU-L1 architecture is verified")
    if not config.get("confirmation_sha256") or not config.get("confirmation_protocol_sha256"):
        raise ValueError("Pin the already frozen confirmation inputs")
    return config


def status(config):
    output = Path(config["experiment"]["output"])
    value = read(output / "status.json", {"state": "not_started"})
    upstream = Path(config["screening_run"])
    value["screening_status"] = read(upstream / "status.json", {})
    analysis = output / "sfc" / config["experiment"]["dataset"] / "analysis"
    value["existing_progress"] = read(analysis / ("progress_" + config["experiment"]["dataset"] + ".json"))
    value["independent_progress"] = read(analysis / ("progress_" + config["experiment"]["dataset"] + "_independent.json"))
    value["frozen_layers"] = read(output / "evaluation_layers.json")
    return value


def update(config, **values):
    target = Path(config["experiment"]["output"]) / "status.json"
    current = read(target, {})
    current.update(values, updated_unix=time.time(), sae_training_enabled=False)
    common.write_json(target, current)


def _alive(pid):
    try:
        args = Path(f"/proc/{int(pid)}/cmdline").read_bytes().split(b"\0")
        return b"--worker" in args and any(b"sae_complete_pipeline.py" in a for a in args)
    except (OSError, ValueError, TypeError):
        return False


def start(config):
    import fcntl
    output = Path(config["experiment"]["output"])
    output.mkdir(parents=True, exist_ok=True)
    with (output / "launch.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        saved = read(output / "pipeline_config.json")
        if saved is not None and saved != config:
            raise ValueError("Pipeline configuration changed; choose a fresh RUN_ID")
        value = status(config)
        if _alive(value.get("pid")):
            return dict(action="attached", **value)
        if value["state"] == "complete":
            return dict(action="reused_complete", **value)
        common.write_json(output / "pipeline_config.json", config)
        update(config, state="starting", stage="waiting_for_layer_screening")
        with (output / "workflow.log").open("a", buffering=1) as stream:
            process = subprocess.Popen([common.PYTHON, "-u", str(Path(__file__).resolve()),
                "--config", str(output / "pipeline_config.json"), "--worker"],
                cwd=config["experiment"]["project"], stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        update(config, pid=process.pid)
        return dict(action="started", **status(config))


def choose_layers(decision, rows):
    if not decision.get("complete"):
        raise ValueError("Cannot freeze evaluation layers before screening finishes")
    qualified = sorted(decision["selected_layers"])
    if qualified:
        return dict(qualified_layers=qualified, evaluation_layers=qualified,
                    exploratory_fallback=False, source="unchanged development Stage A gates")
    usable = [r for r in rows if r["method"] == "selected" and r["error_mode"] == "default"
              and r["group"] == "overall" and r["faithfulness"] not in (None, "")
              and r["completeness"] not in (None, "")
              and math.isfinite(float(r["faithfulness"])) and math.isfinite(float(r["completeness"]))]
    if not usable:
        raise ValueError("No numerically valid development measurement for exploratory evaluation")
    best = min(usable, key=lambda r: (-float(r["faithfulness"]), float(r["completeness"]), int(r["layer"])))
    return dict(qualified_layers=[], evaluation_layers=[int(best["layer"])], exploratory_fallback=True,
                source="highest development F; tie lower complement residual; tie lower layer index",
                warning="No layer passed. Exploratory attribution is not a passed circuit.")


def wait_for_screening(config):
    upstream = Path(config["screening_run"])
    update(config, stage="waiting_for_layer_screening")
    while True:
        s = read(upstream / "status.json", {})
        decision = read(upstream / "selected_layers.json", {})
        if s.get("state") == "failed":
            raise RuntimeError("Upstream layer screening failed: " + str(s.get("error")))
        done = s.get("state") in ("complete", "completed_with_failed_gates") and decision.get("complete")
        # Wait for its integrity check and process exit, not merely the decision
        # file, which is written before the joint intervention finishes.
        if done and not common.live_worker(s.get("pid")):
            integrity = read(upstream / "source_integrity_check.json", {})
            if not integrity.get("passed"):
                raise RuntimeError("Upstream source integrity check missing/failed")
            return decision
        update(config, upstream_layer=s.get("current_layer"),
               upstream_completed_layers=s.get("completed_layers"), upstream_expected_layers=s.get("expected_layers"))
        time.sleep(10)


def saved_layer_records(path, layer):
    """Input adaptation only; core secant estimator remains unchanged."""
    payload = read(path)
    for row in payload["node_effects"]:
        if int(row["layer"]) == layer and int(row["token_position"]) == 0:
            yield row


def fit_layer_weights(core, path, selected, causal_rows, bootstrap, layer):
    original = core.effect_records
    try:
        if layer != 11:
            core.effect_records = lambda p: saved_layer_records(p, layer)
        weights = core.fit_frozen_weights(path, selected, causal_rows, bootstrap)
    finally:
        core.effect_records = original
    weights["layer"] = layer
    weights["selection_sha256"] = common.sha256(path)
    return weights


def make_engine(ctx):
    import numpy as np
    import torch
    from sfc_alti import concept_integrated_gradients as core
    from sfc_alti.sae_hooks import output_hook
    class LayerIG(core.ConceptIG):
        def __init__(self, layer):
            super().__init__(ctx.model, ctx.tokenizer, ctx.saes[layer], ctx.sets["selected"][str(layer)],
                ctx.sets["activation_matched"][str(layer)], ctx.weights[str(layer)], ctx.numerics)
            self.module = ctx.model.bert.encoder.layer[layer].attention.output.LayerNorm
    components = {layer: LayerIG(layer) for layer in ctx.validation_layers}
    if len(components) == 1:
        return next(iter(components.values())), components
    # A scalar sum of actual layer-CLS feature values on the unchanged BERT
    # forward. Core Captum integration, adaptive tolerance and ranking are reused.
    class JoinedIG(core.ConceptIG):
        def __init__(self):
            layers = list(components)
            selected = [(l, f) for l in layers for f in ctx.sets["selected"][str(l)]]
            matched = [(l, f) for l in layers for f in ctx.sets["activation_matched"][str(l)]]
            self.nodes = selected + matched
            weights = dict(coefficients={str(t): [v / len(layers) for l in layers
                for v in ctx.weights[str(l)]["coefficients"][str(t)]] for t in (0, 1)})
            super().__init__(ctx.model, ctx.tokenizer, ctx.saes[layers[0]], list(range(len(selected))),
                list(range(len(selected), len(self.nodes))), weights, ctx.numerics)
        def concept_values(self, embedding, feature_ids):
            grouped = {}
            for i in feature_ids:
                layer, feature = self.nodes[i]
                grouped.setdefault(layer, []).append(feature)
            captured = {}
            with contextlib.ExitStack() as stack:
                for layer, features in grouped.items():
                    indices = torch.as_tensor(features, device=self.device)
                    def hook(hidden, layer=layer, indices=indices):
                        captured[layer] = ctx.saes[layer].encode(hidden[:, 0, :])[:, indices]
                        return hidden
                    stack.enter_context(output_hook(ctx.model.bert.encoder.layer[layer].attention.output.LayerNorm, hook))
                size, length = embedding.shape[:2]
                ctx.model(inputs_embeds=embedding,
                    attention_mask=torch.ones((size, length), device=self.device, dtype=torch.long),
                    token_type_ids=torch.zeros((size, length), device=self.device, dtype=torch.long),
                    position_ids=torch.arange(length, device=self.device)[None].expand(size, -1))
            columns = {layer:iter(range(len(features))) for layer,features in grouped.items()}
            return torch.stack([captured[self.nodes[i][0]][:, next(columns[self.nodes[i][0]])]
                                for i in feature_ids], dim=1)
    return JoinedIG(), components


def build_context(config, experiment, layer_plan):
    import bert_figure3_validation as figure3
    import sfc_concept_ig_workflow as node
    from sfc_alti.io_utils import canonical_hash
    from sfc_alti.model_loader import load_model
    upstream = Path(config["screening_run"])
    output = Path(config["experiment"]["output"])
    scope = output / "sfc" / config["experiment"]["dataset"]
    analysis = scope / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    layers = layer_plan["evaluation_layers"]
    source_identity = read(upstream / "identity.json")
    if source_identity["target_model"]["model_fingerprint"] != experiment.metadata["model_fingerprint"]:
        raise ValueError("Screening and attribution classifiers differ")
    if source_identity["source_sae_hashes"] != {str(l): c["checkpoint_sha256"] for l, c in experiment.completions.items()}:
        raise ValueError("Screening and attribution SAE checkpoints differ")
    if source_identity["source_partitions_sha256"] != common.sha256(config["experiment"]["partitions_path"]):
        raise ValueError("Screening and attribution data differ")
    saes = {l: experiment.load_sae(l) for l in layers}
    sets = {m: {} for m in ("selected", "random", "activation_matched", "all")}
    reference = {"layers": {}}
    source_files = [upstream / "identity.json", upstream / "selected_layers.json", upstream / "layer_faithfulness_completeness.csv"]
    for layer in layers:
        folder = upstream / "layers" / f"layer_{layer:02d}"
        selection = read(folder / "causal_selection.json")
        if selection["target_model_fingerprint"] != experiment.metadata["model_fingerprint"]:
            raise ValueError("Saved causal selection model differs")
        if selection["validation_sample_ids"] != [r["sample_id"] for r in experiment.parts["causal_validation"]]:
            raise ValueError("Causal calibration sample order changed")
        for method in sets:
            sets[method][str(layer)] = selection["feature_sets"][method][str(layer)]
        if any(len(sets[m][str(layer)]) != experiment.cfg["selected_features_per_layer"]
               for m in ("selected", "random", "activation_matched")):
            raise ValueError("Saved feature count changed")
        saved = experiment.torch.load(folder / "reference.pt", map_location="cpu", weights_only=True)
        reference["layers"][layer], reference["counts"] = saved["layers"][layer], saved["counts"]
        source_files += [folder / "causal_selection.json", folder / "reference.pt", folder / "analysis/stage_a_gate.json"]
    refpath = scope / "reference.pt"
    if not refpath.exists():
        temp = refpath.with_suffix(".pt.tmp");experiment.torch.save(reference, temp);temp.replace(refpath)
    profile = copy.deepcopy(experiment.profile)
    profile.update(layer=layers[0] if len(layers) == 1 else None, validation_layers=layers,
        node_gate_policy="record_only", layer_combination=config["layer_combination"], position=0)
    identity = {"pipeline_config": config, "evaluation_layers": layer_plan,
        "model": experiment.metadata["model_fingerprint"], "sae_hashes": source_identity["source_sae_hashes"],
        "selected": sets["selected"], "matched": sets["activation_matched"],
        "source_hashes": {str(p): common.sha256(p) for p in source_files},
        "code": {str(p): common.sha256(p) for p in [Path(__file__), ROOT / "sfc_alti/concept_integrated_gradients.py",
                  ROOT / "scripts/sae_concept_workflow.py", ROOT / "scripts/sfc_concept_ig_workflow.py",
                  ROOT / "scripts/mixed_sae_workflow.py", ROOT / "scripts/official_comp_suff.py"]}}
    previous = read(analysis / "identity.json")
    if previous is not None and previous != identity:
        raise ValueError("Frozen pipeline identity changed; choose a new run")
    common.write_json(analysis / "identity.json", identity)
    ctx = SimpleNamespace(parent=experiment, cfg=experiment.cfg, model=experiment.model,
        tokenizer=experiment.tokenizer, metadata=experiment.metadata, parts=experiment.parts,
        dev=experiment.parts["concept_development"], test=experiment.parts["test"],
        saes=saes, sets=sets, validation_layers=layers, validation_batch_size=4,
        scope=scope, out=analysis, config=profile, numerics=profile["numerics"],
        reference_path=refpath, identity=identity, key=canonical_hash(identity)[:16],
        evaluation_dataset=config["experiment"]["dataset"], official=figure3.official_functions(Path(experiment.cfg["sfc_root"])))
    def native_again():
        experiment.model, experiment.tokenizer, meta = load_model(experiment.cfg)
        if meta["model_fingerprint"] != ctx.metadata["model_fingerprint"]:raise ValueError("Classifier changed")
        ctx.model, ctx.tokenizer = experiment.model, experiment.tokenizer
    ctx.native_again = native_again
    ctx.validation_progress = lambda n, total: update(config, stage="joint_node_validation", completed_samples=n, expected_samples=total)
    # Reuse the unchanged single-layer measurements, including failed gates.
    if len(layers) == 1:
        source = upstream / "layers" / f"layer_{layers[0]:02d}" / "analysis"
    else:
        source = upstream / "retained_layers_joint/analysis"
    for name in ("stage_a_gate.json", "stage_a_records.json"):
        if (source / name).exists() and not (analysis / name).exists():
            common.shutil.copyfile(source / name, analysis / name)
    node.reuse_development_phase = lambda *args, **kwargs: False
    node.stage_a(ctx)
    return ctx


def weights_and_architecture(config, ctx):
    import numpy as np
    import torch
    from sfc_alti import concept_integrated_gradients as core
    from sfc_alti.io_utils import bootstrap_ci
    from sfc_alti.model_loader import encode
    from sfc_alti.sae_hooks import capture, output_hook, attention_module
    update(config, stage="causal_weights_and_architecture", completed_layers=0, expected_layers=len(ctx.validation_layers))
    weights = {}
    checks = []
    row = ctx.parts["causal_validation"][0]
    batch = encode(ctx.tokenizer, row["text"], ctx.cfg, ctx.cfg["device"])
    for index, layer in enumerate(ctx.validation_layers, 1):
        path = Path(config["screening_run"]) / "layers" / f"layer_{layer:02d}/causal_selection.json"
        weights[str(layer)] = fit_layer_weights(core, path, ctx.sets["selected"][str(layer)], ctx.parts["causal_validation"], bootstrap_ci, layer)
        with torch.no_grad():
            logits, hidden = capture(ctx.model, batch, layer)
            z = ctx.saes[layer].encode(hidden); decoded = ctx.saes[layer].decode(z)
        if decoded.shape != hidden.shape or hidden.shape[-1] != ctx.model.config.hidden_size:
            raise ValueError("SAE input/output shape mismatch")
        if z.shape[-1] != ctx.saes[layer].dict_size or not torch.isfinite(z).all() or bool((z < 0).any()):
            raise ValueError("Invalid ReLU-L1 activations")
        if not torch.isfinite(logits).all():raise ValueError("Nonfinite classifier logits")
        check = dict(layer=layer, passed=True, input_shape=list(hidden.shape), feature_shape=list(z.shape),
            checkpoint_architecture="recorded ReLU-L1", parameters_frozen=True,
            early_layer_non_CLS_isolation_assumed=False)
        if layer == ctx.model.config.num_hidden_layers - 1:
            def zero_non_cls(hidden):
                changed=hidden.clone();changed[:,1:]=0;return changed
            with torch.no_grad(), output_hook(attention_module(ctx.model, layer), zero_non_cls):
                changed = ctx.model(**batch).logits
            check["final_layer_non_CLS_max_logit_error"] = float((changed - logits).abs().max())
            if check["final_layer_non_CLS_max_logit_error"] > 2e-6:raise ArithmeticError("Final CLS architecture check failed")
        checks.append(check)
        update(config, completed_layers=index, current_layer=layer)
    if any(p.requires_grad for p in ctx.model.parameters()) or any(p.requires_grad for s in ctx.saes.values() for p in s.parameters()):
        raise ValueError("Model and all SAEs must be frozen")
    payload = dict(layers=weights, combination=config["layer_combination"], layer_count=len(weights),
                   calibration_ids=[r["sample_id"] for r in ctx.parts["causal_validation"]], test_data_used=False)
    path = ctx.out / "frozen_causal_weights.json"
    if path.exists() and read(path) != payload:raise ValueError("Frozen causal weights changed")
    common.write_json(path, payload)
    ctx.weights = weights
    ctx.engine = lambda: make_engine(ctx)[0]
    common.write_json(ctx.out / "architecture_checks.json", checks)
    common.write_json(ctx.out / "stage_b_gate.json", dict(passed=True, weights_sha256=common.sha256(path), checks=checks))


def preflight(config, ctx):
    import numpy as np
    import sfc_concept_ig_workflow as wf
    from sfc_alti.model_loader import encode
    from official_comp_suff import official_scores
    update(config, stage="ig_numerical_preflight", completed_samples=0, expected_samples=4)
    engine, components = make_engine(ctx)
    records = read(ctx.out / "stage_a_records.json")["selected_default"]
    chosen = []
    for target in (0, 1):chosen.extend([i for i, r in enumerate(records) if r["target_class"] == target][:2])
    if len(chosen) != 4:raise ValueError("Need two fixed development probes in each original-prediction class")
    checks = []
    for count, i in enumerate(chosen, 1):
        row, target = ctx.dev[i], records[i]["target_class"]
        ids = ctx.tokenizer(row["text"])["input_ids"]
        case = ctx.out / "preflight" / f"dev_{row['original_index']:05d}"
        case.mkdir(parents=True, exist_ok=True)
        values = {}
        for method in common.METHODS:
            path = case / (method + ".json")
            result = read(path) if path.exists() else engine.attribute(ids, target, method)
            common.write_json(path, result)
            if not result["completeness_pass"] or not np.isfinite(result["scores"]).all():raise ArithmeticError("IG numerical failure")
            values[method] = result
        if values[common.METHODS[0]]["all_zero_attribution"]:raise ArithmeticError("All-zero primary preflight attribution")
        matrix_checks = []
        if count in (1, 3):
            for layer, component in components.items():
                path = case / f"token_feature_ig_layer_{layer:02d}.npz"
                checkpath = case / f"linearity_layer_{layer:02d}.json"
                if not path.exists():
                    matrix, check = component.feature_matrix(ids, target, ctx.numerics["max_steps"])
                    wf.atomic_npz(path, ig=matrix, feature_ids=np.asarray(component.ids["selected"]),
                                  token_ids=np.asarray(ids), weights=np.asarray(component.weights["coefficients"][str(target)]))
                    check["matrix_sha256"] = common.sha256(path);common.write_json(checkpath, check)
                check = read(checkpath)
                if check["matrix_sha256"] != common.sha256(path) or not check["passed"]:raise ArithmeticError("Feature-matrix integrity/linearity failure")
                matrix_checks.append(dict(layer=layer, **check))
            if len(components) > 1:
                # Independent component Captum integrals on the SAME panels as
                # the composite objective verify linearity without an N*K VJP.
                result = values[common.METHODS[0]]
                panels = [tuple(p) for p in result["quadrature"]["intervals"]]
                scores = []
                for layer, component in components.items():
                    _, word, baseline = component.inputs(ids)
                    ids_l = component.ids["selected"]; coeff = component.weights["coefficients"][str(target)]
                    values_l = component.scalar_panels(lambda x, e=component, f=ids_l, w=coeff:e.target(x, f, w), word, baseline, panels)
                    scores.append(sum(v[0] for v in values_l.values()))
                expected = np.mean(scores, axis=0)
                error = float(np.max(np.abs(expected - result["scores"])))
                tolerance = ctx.numerics["linearity_atol"] + ctx.numerics["linearity_rtol"] * max(float(np.max(np.abs(expected))), 1e-8)
                if error > tolerance:raise ArithmeticError("Multi-layer scalar linearity failed")
                common.write_json(case / "cross_layer_linearity.json", dict(passed=True, error=error, tolerance=tolerance))
        batch = encode(ctx.tokenizer, row["text"], ctx.cfg, ctx.cfg["device"])
        alti, _ = official_scores(ctx.model, batch, ctx.cfg["alti_root"])
        values["original_alti"] = dict(scores=alti.tolist())
        official = wf.official_evaluate(ctx, row, values, case / "official")
        duplicate = wf.official_evaluate(ctx, row, {"original_alti":values["original_alti"], "protocol_copy":values["original_alti"]}, case / "protocol_regression")
        if duplicate["curves"]["original_alti"] != duplicate["curves"]["protocol_copy"] or duplicate["curves"]["original_alti"] != official["curves"]["original_alti"]:
            raise ArithmeticError("Official evaluator regression failed")
        common.write_json(case / "official_metrics.json", official)
        checks.append(dict(sample_id=row["sample_id"], target_class=target, matrices=matrix_checks, official_regression_passed=True))
        update(config, completed_samples=count)
        print("PIPELINE_PREFLIGHT", count, row["sample_id"], flush=True)
    common.write_json(ctx.out / "preflight_gate.json", dict(passed=True, checks=checks,
        numerical_tolerances_unchanged=True, node_validation_passed=read(ctx.out / "stage_a_gate.json")["passed"]))
    frozen = dict(config=ctx.config, input_identity=ctx.identity, weights=read(ctx.out / "frozen_causal_weights.json"),
                  development_probes=chosen, no_test_tuning=True)
    target = ctx.out / "method_frozen.json"
    if target.exists() and read(target) != frozen:raise ValueError("Frozen method changed")
    common.write_json(target, frozen)


def freeze_independent(config, experiment, ctx, consume=False, state="in_progress"):
    from sfc_alti.data_loader import validate_disjoint
    from sfc_alti.io_utils import file_lock
    output = Path(config["experiment"]["output"])
    if common.sha256(config["confirmation_samples"]) != config["confirmation_sha256"] or common.sha256(config["confirmation_protocol"]) != config["confirmation_protocol_sha256"]:
        raise ValueError("Frozen independent inputs changed")
    rows, protocol = read(config["confirmation_samples"]), read(config["confirmation_protocol"])
    validate_disjoint({**experiment.parts, "confirmation":rows})
    if [r["sample_id"] for r in rows] != protocol["sample_ids"] or protocol["samples_sha256"] != config["confirmation_sha256"]:
        raise ValueError("Independent sample identities/order changed")
    counts = {str(t):sum(r["label"] == t for r in rows) for t in (0, 1)}
    if counts != protocol["label_counts"] or counts != {"0":128, "1":128} or len(ctx.test) != 371:
        raise ValueError("Frozen evaluation population counts changed")
    common.write_json(output / "independent_validation_samples.json", rows)
    common.write_json(output / "independent_protocol.json", protocol)
    if consume:
        target = Path(config["experiment"]["project"]) / "exports/validation_usage" / (config["confirmation_sha256"] + ".json")
        identity = dict(owner_output=str(output), run_key=ctx.key, frozen_method_sha256=common.sha256(ctx.out / "method_frozen.json"),
            weight_sha256=common.sha256(ctx.out / "frozen_causal_weights.json"), samples_sha256=config["confirmation_sha256"],
            sample_ids=[r["sample_id"] for r in rows], purpose="token_attribution_validation; no longer unused node confirmation")
        with file_lock(target.with_suffix(".lock")):
            existing = read(target)
            if existing is not None and existing["identity"] != identity:raise ValueError("Independent set already consumed/reserved by a different method/run")
            value = existing or dict(identity=identity, consumed_unix=time.time(), no_parameter_selection_from_this_set=True)
            value.update(state=state, updated_unix=time.time())
            common.write_json(target, value);common.write_json(output / "independent_validation_usage.json", value)
    return rows


def report(config):
    output = Path(config["experiment"]["output"])
    layer_plan = read(output / "evaluation_layers.json", {})
    summaries = [read(p) for p in sorted((output / "transfer_validation").glob("*/summary.json"))]
    text = ["# BERT-IMDB complete mixed-SAE transfer evaluation", "", "State: " + status(config)["state"],
        "", "Qualified layers: " + str(layer_plan.get("qualified_layers")),
        "Evaluation layers: " + str(layer_plan.get("evaluation_layers")),
        "Exploratory fallback: " + str(layer_plan.get("exploratory_fallback")),
        "", "SAEs are frozen, checkpoint-verified ReLU-L1 models. No training or K rescan.",
        "Layer choice uses development data only. Failed gates and empty qualified-layer lists remain unchanged.",
        "Cross-layer weighted objective: mean of per-layer signed class-normalized objectives; unweighted controls sum the selected/matched features.",
        "Early-layer CLS features are attribution objectives; final-layer non-CLS isolation is not assumed at early layers.",
        "Comp is higher-better; Suff is lower-better. Upstream curves use five nonzero drops /6.",
        "Paired bootstrap: seed42, 1000 repetitions; intervals are descriptive without multiplicity correction.",
        "Existing 371 negative-class short texts and independent balanced 256 short texts are reported separately."]
    for summary in summaries:
        text += ["", "## " + summary["population"], "", "| Method | n | Comp | Suff |", "|---|---:|---:|---:|"]
        for r in summary["methods"]:
            if r["group"] == "overall":text.append(f"| {r['method']} | {r['n']} | {r['comp']:.9f} | {r['suff']:.9f} |")
        text += ["", "| Comparison | Metric | Paired difference | 95% CI |", "|---|---|---:|---|"]
        for r in summary["paired_differences"]:
            if r["group"] == "overall":
                text.append(f"| {r['left']} - {r['right']} | {r['metric']} | {r['mean']:.9f} | [{r['ci_low']:.9f}, {r['ci_high']:.9f}] |")
        import numpy as np
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figures = output / "figures"
        figures.mkdir(exist_ok=True)
        overall = [r for r in summary["methods"] if r["group"] == "overall"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
        for ax, metric in zip(axes, ("comp", "suff")):
            y = np.asarray([r[metric] for r in overall])
            errors = np.maximum(0, [[r[metric]-r[metric+"_ci_low"] for r in overall],
                                     [r[metric+"_ci_high"]-r[metric] for r in overall]])
            ax.bar(range(4), y, yerr=errors, capsize=4, color=["#536b7a", "#28756d", "#ba762d", "#86729a"])
            ax.set(xticks=range(4), xticklabels=["ALTI", "Weighted", "Unweighted", "Matched"],
                   ylabel=metric.upper(), title=metric.upper() + (" (higher better)" if metric == "comp" else " (lower better)"))
            ax.grid(axis="y", alpha=.2)
        fig.suptitle(summary["population"] + " | n=" + str(summary["n"]) + " | 95% bootstrap CI", fontsize=10)
        path = figures / (summary["split"] + "_comp_suff.png")
        fig.savefig(path, dpi=180);plt.close(fig)
        text += ["", "![Comp and Suff](figures/" + path.name + ")"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
        for ax, metric in zip(axes, ("comp", "suff")):
            for name, label in zip(["original_alti", *common.METHODS], ["ALTI", "Weighted", "Unweighted", "Matched"]):
                curves = summary["mean_curves"][name]
                ax.plot([0,.01,.05,.1,.2,.5], [curves["comp"][0]-p for p in curves[metric]], marker="o", label=label)
            ax.set(xlabel="Content-token fraction", ylabel="Original-class probability drop", title=metric.upper())
            ax.grid(alpha=.2);ax.legend(fontsize=9)
        fig.suptitle(summary["population"], fontsize=10)
        path = figures / (summary["split"] + "_curves.png")
        fig.savefig(path, dpi=180);plt.close(fig)
        text += ["", "![Probability-drop curves](figures/" + path.name + ")"]
    text += ["", "A CI containing zero does not establish a difference. Token attribution performance does not establish a high-faithfulness circuit.",
        "Independent validation is consumed once and must not be reused to choose layers, K, weights or numeric settings."]
    (output / "COMPLETE_PIPELINE_REPORT.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def progress_store(config, experiment, domain, count):
    class ProgressBaselines(common.Baselines):
        def __init__(self):
            super().__init__(experiment, namespace=domain)
            self.seen = set()
        def load(self, context, current_domain, row):
            if row["sample_id"] not in self.seen:
                self.seen.add(row["sample_id"])
                update(config, completed_samples=len(self.seen)-1, expected_samples=count,
                       current_sample_id=row["sample_id"])
            return super().load(context, current_domain, row)
    return ProgressBaselines()


def render(config):
    import nbformat
    from nbclient import NotebookClient
    from nbconvert import HTMLExporter
    output = Path(config["experiment"]["output"])
    target = output / "notebook_snapshots" / "13_BERT_IMDB_Complete_Pipeline.executed.ipynb"
    target.parent.mkdir(parents=True, exist_ok=True)
    os.environ["SFC_COMPLETE_PIPELINE_CONFIG"] = str(output / "pipeline_config.json")
    os.environ["SFC_WORKFLOW_REPORT_ONLY"] = "1"
    notebook = nbformat.read(config["notebook"], 4)
    def save(**kwargs):
        temp = target.with_suffix(".ipynb.tmp");nbformat.write(notebook, temp);temp.replace(target)
    client = NotebookClient(notebook, timeout=600, kernel_name="feature-circuits-uv",
        resources={"metadata":{"path":config["experiment"]["project"]}})
    client.on_cell_executed = save
    try:client.execute()
    finally:save()
    html, _ = HTMLExporter().from_notebook_node(notebook)
    target.with_suffix(".html").write_text(html, encoding="utf-8")
    print("NOTEBOOK_RENDERED", str(target), flush=True)


def worker(config):
    import fcntl
    output = Path(config["experiment"]["output"])
    with (output / "worker.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        update(config, state="running", pid=os.getpid(), started_unix=time.time())
        experiment = ctx = None
        try:
            decision = wait_for_screening(config)
            with (Path(config["screening_run"]) / "layer_faithfulness_completeness.csv").open() as stream:
                layer_plan = choose_layers(decision, list(csv.DictReader(stream)))
            layer_plan.update(screening_decision_sha256=common.sha256(Path(config["screening_run"]) / "selected_layers.json"),
                              fallback_rule=config["fallback_rule"], frozen_before_test=True)
            previous = read(output / "evaluation_layers.json")
            if previous is not None and previous != layer_plan:raise ValueError("Evaluation layers changed after freezing")
            common.write_json(output / "evaluation_layers.json", layer_plan)
            update(config, stage="waiting_for_gpu", evaluation_layers=layer_plan["evaluation_layers"],
                   qualified_layers=layer_plan["qualified_layers"], exploratory_fallback=layer_plan["exploratory_fallback"])
            while subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip():
                time.sleep(10)
            common.configure(config["experiment"])
            update(config, stage="load_verified_model_and_saes")
            experiment = common.Experiment()
            if any(not (experiment.reuse / "sae_transfer_quality" / f"layer_{l:02d}.json").exists() for l in range(12)):
                raise FileNotFoundError("Completed SAE quality checks are required; do not repeat them")
            if not experiment.quality()["passed"]:raise ArithmeticError("SAE transfer quality gate failed")
            ctx = build_context(config, experiment, layer_plan)
            independent_rows = freeze_independent(config, experiment, ctx)
            weights_and_architecture(config, ctx)
            preflight(config, ctx)
            from mixed_sae_workflow import evaluate_formal
            domain = config["experiment"]["dataset"]
            existing_store = progress_store(config, experiment, domain, len(ctx.test))
            update(config, stage="existing_comp_suff", completed_samples=0, expected_samples=len(ctx.test))
            evaluate_formal(ctx, domain, ctx.test, existing_store, ctx.out / "preflight_gate.json", references=["original_alti"])
            update(config, completed_samples=len(ctx.test))
            common.transfer_split_report(ctx, domain, ctx.test, existing_store, "existing_371",
                                         "IMDB existing exploratory negative-class short-text subset")
            report(config)
            freeze_independent(config, experiment, ctx, consume=True)
            independent_store = progress_store(config, experiment, domain + "_independent", len(independent_rows))
            update(config, stage="independent_comp_suff", completed_samples=0, expected_samples=len(independent_rows))
            evaluate_formal(ctx, domain + "_independent", independent_rows, independent_store,
                            ctx.out / "preflight_gate.json", references=["original_alti"])
            update(config, completed_samples=len(independent_rows))
            common.transfer_split_report(ctx, domain + "_independent", independent_rows, independent_store,
                "independent_256", "IMDB one-time independent balanced short-text validation")
            freeze_independent(config, experiment, ctx, consume=True, state="complete")
            for path, digest in ctx.identity["source_hashes"].items():
                if common.sha256(path) != digest:raise ValueError("Frozen screening input changed")
            for path, digest in ctx.identity["code"].items():
                if common.sha256(path) != digest:raise ValueError("Frozen numerical code changed")
            experiment.verify_source_unchanged()
            update(config, state="complete", stage="complete", completed_samples=len(independent_rows),
                   expected_samples=len(independent_rows), complete_populations=["existing_371", "independent_256"],
                   node_validation_passed=read(ctx.out / "stage_a_gate.json")["passed"])
        except BaseException as exc:
            update(config, state="blocked_numerical_gate" if isinstance(exc, ArithmeticError) else "failed",
                   error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
            traceback.print_exc()
        finally:
            update(config, finished_unix=time.time())
            if experiment is not None:
                try:experiment.verify_source_unchanged()
                except BaseException:update(config, state="failed", integrity_error=traceback.format_exc())
            try:report(config)
            except BaseException:update(config, report_error=traceback.format_exc())
            with (output / "notebook_render.log").open("a") as stream:
                subprocess.Popen([common.JUPYTER_PYTHON, "-u", str(Path(__file__).resolve()), "--config",
                    str(output / "pipeline_config.json"), "--render"], cwd=config["experiment"]["project"],
                    stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("start", "worker", "status", "render"):mode.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    config = configure(read(args.config))
    if args.start:print(json.dumps(start(config), ensure_ascii=False, indent=2))
    elif args.status:print(json.dumps(status(config), ensure_ascii=False, indent=2))
    elif args.render:render(config)
    else:worker(config)


if __name__ == "__main__":main()
