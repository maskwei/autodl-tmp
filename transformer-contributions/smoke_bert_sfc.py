"""CPU-only ALTI/SFC deployment check. No model downloads or experiment runs."""
import argparse
import hashlib
import importlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import sys

PYTHON = "/root/autodl-tmp/envs/feature-circuits/bin/python"
ALTI_ROOT = Path(__file__).resolve().parent
SFC_ROOT = Path("/root/autodl-tmp/feature-circuits")


def run_minimal_bert():
    """Check ALTI normalization/rollout and Captum on an untrained tiny BERT."""
    import torch
    from transformers import BertConfig, BertForSequenceClassification
    from captum.attr import Saliency
    from src.contributions import ModelWrapper, ClassificationModelWrapperCaptum
    from src.utils_contributions import normalize_contributions, compute_joint_attention

    torch.set_num_threads(2)
    torch.manual_seed(42)
    config = BertConfig(
        vocab_size=32, hidden_size=32, num_hidden_layers=2,
        num_attention_heads=4, intermediate_size=64,
        max_position_embeddings=32, num_labels=2,
        hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
    )
    config._attn_implementation = "eager"
    model = BertForSequenceClassification(config).cpu().eval()
    tokens = ["[CLS]", "the", "cat", "sat", "on", "the", "mat", "[SEP]"]
    ids = torch.tensor([[2, 5, 6, 7, 8, 5, 9, 3]], dtype=torch.long)
    batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    wrapper = ModelWrapper(model)
    logits, hidden_states, attentions, data = wrapper(batch)
    assert tuple(logits.shape) == (1, 2)
    assert len(hidden_states) == 3 and len(attentions) == 2
    assert tuple(data["contributions"].shape) == (2, 8, 8)
    for name, value in data.items():
        assert torch.isfinite(value).all(), f"Nonfinite output: {name}"
    for attention in attentions:
        assert tuple(attention.shape) == (1, 4, 8, 8)
        torch.testing.assert_close(attention.sum(-1), torch.ones(1, 4, 8))
    assert not any(module._forward_hooks for module in model.modules())
    with torch.no_grad():
        direct_logits = model(**batch).logits
    torch.testing.assert_close(logits, direct_logits)
    resultant_norm = torch.linalg.vector_norm(data["resultants"], ord=1, dim=-1)
    normalized = normalize_contributions(
        data["contributions"], scaling="min_sum", resultant_norm=resultant_norm
    )
    rollout = compute_joint_attention(normalized)
    for value in [normalized, rollout]:
        assert torch.isfinite(value).all()
        assert value.min().item() >= -1e-7
        torch.testing.assert_close(value.sum(-1), torch.ones(2, 8), atol=1e-5, rtol=1e-5)
    embedding = model.bert.embeddings.word_embeddings(ids).detach().requires_grad_(True)
    target = int(logits.argmax(-1).item())
    saliency = Saliency(ClassificationModelWrapperCaptum(model)).attribute(
        embedding, target=target
    )
    assert tuple(saliency.shape) == (1, 8, 32)
    assert torch.isfinite(saliency).all() and saliency.abs().sum().item() > 0
    return {
        "passed": True, "device": "cpu", "model": "randomly initialized tiny BERT",
        "pretrained_weights_tested": False,
        "parameters": sum(p.numel() for p in model.parameters()),
        "contributions_shape": list(data["contributions"].shape),
        "rollout_shape": list(rollout.shape),
        "rollout_row_sum_max_error": (rollout.sum(-1) - 1).abs().max().item(),
        "captum_saliency_shape": list(saliency.shape),
        "logits_match_direct_model": True, "forward_hooks_removed": True,
        "tokens": tokens, "cls_attribution": rollout[-1, 0].tolist(),
    }


def verify_environment(audit_dir):
    assert sys.executable == PYTHON, (sys.executable, PYTHON)
    os.chdir(ALTI_ROOT)
    sys.path.insert(0, str(ALTI_ROOT))
    sys.path.insert(1, str(SFC_ROOT))
    modules = [
        "torch", "transformers", "datasets", "nnsight", "dictionary_learning",
        "numpy", "pandas", "captum", "pyaml_env", "dotenv", "scipy", "sklearn",
        "seaborn", "ipywidgets", "activation_utils", "attribution", "ablation",
        "circuit", "coo_utils", "loading_utils", "dictionary_loading_utils",
        "circuit_plotting", "data_loading_utils", "src.contributions",
        "src.utils_contributions",
    ]
    imports = {}
    for name in modules:
        module = importlib.import_module(name)
        imports[name] = getattr(module, "__file__", None)
    before = json.loads((audit_dir / "before.packages.json").read_text())
    current = {}
    for dist in md.distributions():
        name = dist.metadata.get("Name")
        if name:
            key = name.lower().replace("_", "-").replace(".", "-")
            current[key] = {"name": name, "version": dist.version}
    changed = {k: [v, current.get(k)] for k, v in before.items() if current.get(k) != v}
    assert not changed, f"Existing package changes: {changed}"
    additions = {k: v["version"] for k, v in current.items() if k not in before}
    expected = {
        "captum": "0.9.0", "ipywidgets": "8.1.9", "jupyterlab-widgets": "3.0.17",
        "pyaml-env": "1.2.2", "python-dotenv": "1.2.4", "seaborn": "0.13.2",
        "widgetsnbextension": "4.0.16",
    }
    assert additions == expected, (additions, expected)
    hashes = json.loads((audit_dir / "sfc.before.sha256.json").read_text())
    changed_files = [p for p, digest in hashes.items()
                     if not (SFC_ROOT / p).is_file()
                     or hashlib.sha256((SFC_ROOT / p).read_bytes()).hexdigest() != digest]
    assert not changed_files, f"SFC tracked files changed: {changed_files}"
    from jupyter_client.kernelspec import KernelSpecManager
    kernel = KernelSpecManager().get_kernel_spec("feature-circuits-uv")
    assert kernel.argv[0] == PYTHON
    assert kernel.display_name == "Python (feature-circuits uv)"
    return {
        "passed": True, "python": sys.version.split()[0], "executable": sys.executable,
        "imports_passed": len(imports), "module_paths": imports,
        "original_package_count": len(before), "final_package_count": len(current),
        "existing_packages_changed": changed, "new_packages": additions,
        "sfc_tracked_files_verified": len(hashes), "sfc_files_changed": changed_files,
        "jupyter_kernel": kernel.display_name, "bert": run_minimal_bert(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path,
                        default=Path("/root/autodl-tmp/alti-deploy-20261019-NTtK7k"))
    args = parser.parse_args()
    result = verify_environment(args.audit_dir)
    (args.audit_dir / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
