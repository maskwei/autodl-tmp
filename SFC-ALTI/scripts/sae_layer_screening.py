"""Development-only layer screening; calls the existing SAE/SFC interventions.

No training, test attribution, K scan, IG fitting or confirmation-set access.
All inputs and selection rules are frozen before the first model intervention.
"""
import copy
import csv
import gc
import json
from pathlib import Path
from types import SimpleNamespace

import sae_concept_workflow as shared


class LayerEligibilityFailure(RuntimeError):
    pass


def pareto_layers(rows):
    usable = [r for r in rows if r.get("faithfulness") is not None and r.get("completeness") is not None]
    return sorted(r["layer"] for r in usable if not any(
        s["faithfulness"] >= r["faithfulness"] and s["completeness"] <= r["completeness"]
        and (s["faithfulness"] > r["faithfulness"] or s["completeness"] < r["completeness"])
        for s in usable))


def _context(experiment, layers, scopes, output):
    import bert_figure3_validation as figure3
    from sfc_alti.model_loader import load_model
    saes = {l: experiment.load_sae(l) for l in layers}
    values = {"layers": {}}
    sets = {m: {} for m in ("selected", "random", "activation_matched", "all")}
    for layer in layers:
        reference = experiment.torch.load(scopes[layer] / "reference.pt", map_location="cpu", weights_only=True)
        values["layers"][layer] = reference["layers"][layer]
        values["counts"] = reference["counts"]
        saved = shared.read_json(scopes[layer] / "causal_selection.json")["feature_sets"]
        for method in sets:
            sets[method][str(layer)] = saved[method][str(layer)]
    reference_path = output / "reference.pt"
    output.mkdir(parents=True, exist_ok=True)
    if not reference_path.exists():
        temporary = reference_path.with_suffix(".pt.tmp")
        experiment.torch.save(values, temporary)
        temporary.replace(reference_path)
    config = copy.deepcopy(experiment.profile)
    config.update(node_gate_policy="record_only", layer=layers[0] if len(layers) == 1 else None,
                  validation_layers=layers, stage="development_layer_screening")
    ctx = SimpleNamespace(model=experiment.model, tokenizer=experiment.tokenizer, cfg=experiment.cfg,
        saes=saes, validation_layers=layers, validation_batch_size=4, reference_path=reference_path,
        dev=experiment.parts["concept_development"], sets=sets, out=output, config=config,
        official=figure3.official_functions(Path(experiment.cfg["sfc_root"])))
    def native_again():
        experiment.model, experiment.tokenizer, metadata = load_model(experiment.cfg)
        if metadata["model_fingerprint"] != experiment.metadata["model_fingerprint"]:
            raise ValueError("Classifier changed during layer screening")
        ctx.model, ctx.tokenizer = experiment.model, experiment.tokenizer
    ctx.native_again = native_again
    ctx.validation_progress = lambda n, total: shared.status_update(
        stage="layer_node_validation" if len(layers) == 1 else "retained_layers_joint_validation",
        current_layer=layers[0] if len(layers) == 1 else None, current_layers=layers,
        completed_samples=n, expected_samples=total)
    return ctx


def _prepare(experiment, layer, scope):
    """Reuse Layer11 verbatim; new layers use the same discovery/CLS causal rules."""
    import bert_figure3_validation as figure3
    from sfc_alti import causal_feature_selection as selection
    scope.mkdir(parents=True, exist_ok=True)
    selected_path = scope / "causal_selection.json"
    if selected_path.exists() and (scope / "reference.pt").exists():
        return
    old = shared.CONFIG["layer_screening"]["reuse_selection"].get(str(layer))
    if old:
        old = Path(old)
        identity = shared.read_json(old / "analysis/identity.json")
        saved = shared.read_json(old / "causal_selection.json")
        if identity["model"] != experiment.metadata["model_fingerprint"]:
            raise ValueError("Cached selection target classifier differs")
        if identity["sae_hashes"][str(layer)] != experiment.completions[layer]["checkpoint_sha256"]:
            raise ValueError("Cached selection SAE differs")
        if identity["dev_hashes"] != [r["text_hash"] for r in experiment.parts["concept_development"]]:
            raise ValueError("Cached selection development data differ")
        if saved["validation_sample_ids"] != [r["sample_id"] for r in experiment.parts["causal_validation"]]:
            raise ValueError("Cached selection causal data differ")
        if len(saved["feature_sets"]["all"][str(layer)]) != experiment.cfg["candidate_universe_size"]:
            raise ValueError("Cached candidate pool size differs")
        for method in ("selected", "random", "activation_matched"):
            if len(saved["feature_sets"][method][str(layer)]) != experiment.cfg["selected_features_per_layer"]:
                raise ValueError("Cached feature count differs")
        shared.shutil.copyfile(old / "causal_selection.json", selected_path)
        ref = experiment.reuse / "sfc" / shared.DATASET / "reference.pt"
        if shared.sha256(ref) != identity["reference_sha256"]:
            raise ValueError("Cached fixed reference differs")
        shared.shutil.copyfile(ref, scope / "reference.pt")
        # Original Stage A (including failure) is copied only for identical
        # scientific inputs/rules. No test/IG artifacts are read or copied.
        if identity["config"]["stageA_gate"] != experiment.profile["stageA_gate"]:
            raise ValueError("Cached layer gate rules differ")
        analysis = scope / "analysis"
        analysis.mkdir(exist_ok=True)
        for name in ("stage_a_gate.json", "stage_a_records.json", "layer11_validation.csv",
                     "layer11_paired_controls.csv", "layer11_fixed_folds.csv"):
            shared.shutil.copyfile(old / "analysis" / name, analysis / name)
        shared.write_json(scope / "reuse.json", {"source": str(old), "selection_sha256": shared.sha256(selected_path),
                          "scope": "identical model/SAE/data/K/candidate pool/reference/gate rules; development records only"})
        return
    sae = experiment.load_sae(layer)
    discovery_path = scope / "candidate_discovery.json"
    def progress(phase):
        return lambda l, n, total: shared.status_update(stage=phase, current_layer=l,
                                    completed_samples=n, expected_samples=total)
    if not discovery_path.exists():
        shared.status_update(stage="layer_feature_discovery", current_layer=layer,
                             completed_samples=0, expected_samples=len(experiment.parts["discovery"]))
        discovery = selection.discover_features(experiment.model, experiment.tokenizer, {layer: sae},
            experiment.parts["discovery"], experiment.cfg, record_nodes=False, progress=progress("layer_feature_discovery"))
        shared.write_json(discovery_path, discovery)
    discovery = shared.read_json(discovery_path)
    if not selected_path.exists():
        original = selection.active_nodes
        selection.active_nodes = lambda features, universe, cfg, mean_reference=None: [
            n for n in original(features, universe, cfg, mean_reference) if n[0] == 0]
        try:
            result = selection.validate_candidates(experiment.model, experiment.tokenizer, {layer: sae},
                experiment.parts["causal_validation"], discovery, experiment.cfg,
                progress=progress("layer_causal_selection"), cache_dir=scope / "causal_batches")
        finally:
            selection.active_nodes = original
        for method in ("selected", "random", "activation_matched"):
            if len(result["feature_sets"][method][str(layer)]) != experiment.cfg["selected_features_per_layer"]:
                raise LayerEligibilityFailure(f"Layer {layer}: insufficient eligible features for the frozen K; do not reduce K")
        result.update(target_model_fingerprint=experiment.metadata["model_fingerprint"],
            source_sae_checkpoint_sha256=experiment.completions[layer]["checkpoint_sha256"],
            intervention_position_scope=f"Layer{layer}/CLS single-node selection")
        shared.write_json(selected_path, result)
    if not (scope / "reference.pt").exists():
        reference = figure3.make_reference(experiment.model, experiment.tokenizer, {layer: sae},
                                           experiment.parts["reference"], experiment.cfg, 4)
        temporary = scope / "reference.pt.tmp"
        experiment.torch.save(reference, temporary)
        temporary.replace(scope / "reference.pt")
    del sae
    experiment.torch.cuda.empty_cache()


def _summarize(experiment, scopes, complete=False):
    rows, gates = [], {}
    for layer, scope in scopes.items():
        gate = shared.read_json(scope / "analysis/stage_a_gate.json")
        tag = "layer11" if layer == 11 else f"layer{layer:02d}"
        table = scope / "analysis" / (tag + "_validation.csv")
        if not gate:
            continue
        gates[str(layer)] = gate
        if not table.exists():
            continue
        with table.open() as stream:
            for r in csv.DictReader(stream):
                rows.append({"layer": layer, "gate_passed": gate["passed"], **r})
    shared.csv_write(shared.OUT / "layer_faithfulness_completeness.csv", rows)
    primary = [{"layer": r["layer"], "faithfulness": float(r["faithfulness"]) if r["faithfulness"] else None,
                "completeness": float(r["completeness"]) if r["completeness"] else None}
               for r in rows if r["method"] == "selected" and r["error_mode"] == "default" and r["group"] == "overall"]
    selected = sorted(int(l) for l, g in gates.items() if g["passed"]) if complete else []
    decision = {"complete": complete, "selected_layers": selected, "screened_layers": sorted(map(int, gates)),
        "requested_layers": shared.CONFIG["layer_screening"]["layers"], "exploratory_pareto_layers": pareto_layers(primary),
        "selection_rule": "retain every layer passing unchanged Stage A overall/class/fold/retention and both paired completeness-control gates",
        "rules": experiment.profile["stageA_gate"], "gates": gates, "selection_population": "concept_development only; n=256",
        "faithfulness": "(mean m(C)-mean m(empty))/(mean m(M)-mean m(empty)); higher is better",
        "completeness": "(mean m(M\\C)-mean m(empty))/(mean m(M)-mean m(empty)); lower is better",
        "intervention_scope": "same upstream aggregate feature masks on all valid tokens; features ranked by CLS single-node effects",
        "test_attribution_used_for_selection": False, "independent_confirmation_used": False,
        "claim": "development screening, not independent validation or a verified cross-layer circuit"}
    shared.write_json(shared.OUT / "selected_layers.json", decision)
    return decision


def screen_layers(experiment, workflow=None):
    global shared
    if workflow is not None:
        shared = workflow
    import sfc_concept_ig_workflow as wf
    settings = shared.CONFIG["layer_screening"]
    layers = settings["layers"]
    scopes = {l: shared.OUT / "layers" / f"layer_{l:02d}" for l in layers}
    shared.write_json(shared.OUT / "layer_screening_plan.json", {
        "layers": layers, "top_k_per_layer": experiment.cfg["selected_features_per_layer"],
        "candidate_pool_per_layer": experiment.cfg["candidate_universe_size"], "rules": experiment.profile["stageA_gate"],
        "data_roles": ["reference", "discovery", "causal_validation", "concept_development"],
        "dev_sample_ids": [r["sample_id"] for r in experiment.parts["concept_development"]],
        "formal_test_and_independent_confirmation": "not evaluated and not used for selection",
        "selection_rule": "all unchanged Stage A gates pass; no best-layer fallback; freeze before independent validation",
        "joint_rule": "jointly intervene on all retained layers with the same upstream masks and frozen per-layer feature sets"})
    wf.reuse_development_phase = lambda *args, **kwargs: False
    # Check the known cached layer first, then screen the other layers in order.
    order = [l for l in layers if str(l) in settings["reuse_selection"]] + [l for l in layers if str(l) not in settings["reuse_selection"]]
    completed = []
    for layer in order:
        shared.status_update(stage="layer_prepare", current_layer=layer, current_layers=[layer],
            completed_layers=len(completed), expected_layers=len(layers), completed_layer_ids=completed,
            completed_samples=0, expected_samples=len(experiment.parts["discovery"]))
        try:
            _prepare(experiment, layer, scopes[layer])
        except LayerEligibilityFailure as exc:
            shared.write_json(scopes[layer] / "analysis/stage_a_gate.json", {
                "passed": False, "reasons": [str(exc)], "samples": 0,
                "rules": experiment.profile["stageA_gate"], "eligible_feature_budget_failed": True})
            completed.append(layer)
            _summarize(experiment, scopes)
            shared.status_update(completed_layers=len(completed), completed_layer_ids=completed)
            print(str(exc), flush=True)
            continue
        ctx = _context(experiment, [layer], scopes, scopes[layer] / "analysis")
        wf.stage_a(ctx)
        del ctx
        gc.collect()
        experiment.torch.cuda.empty_cache()
        completed.append(layer)
        _summarize(experiment, scopes)
        shared.status_update(completed_layers=len(completed), completed_layer_ids=completed)
    decision = _summarize(experiment, scopes, complete=True)
    if decision["selected_layers"]:
        ctx = _context(experiment, decision["selected_layers"], scopes, shared.OUT / "retained_layers_joint/analysis")
        wf.stage_a(ctx)
        decision["joint_gate"] = shared.read_json(ctx.out / "stage_a_gate.json")
        shared.write_json(shared.OUT / "selected_layers.json", decision)
        del ctx
    shared.status_update(state="complete" if decision["selected_layers"] else "completed_with_failed_gates",
        stage="layer_screening_complete", current_layer=None, current_layers=[],
        selected_layers=decision["selected_layers"], completed_layers=len(layers),
        completed_samples=len(experiment.parts["concept_development"]),
        expected_samples=len(experiment.parts["concept_development"]),
        selection_file=str(shared.OUT / "selected_layers.json"),
        joint_gate_passed=decision.get("joint_gate", {}).get("passed"),
        next_stage="Freeze the layer configuration before any independent Comp/Suff evaluation")
    print("LAYER_SCREENING_COMPLETE " + json.dumps({k: decision[k] for k in ("selected_layers", "exploratory_pareto_layers")}), flush=True)
