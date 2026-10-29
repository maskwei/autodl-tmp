"""Check layer selection isolation, no fallback, and honest live progress."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).parent))
import sae_concept_workflow as wf
from sae_layer_screening import pareto_layers
from test_sae_concept_workflow import ConfiguredWorkflowTests


class LayerConfigurationTests(ConfiguredWorkflowTests):
    def screening(self):
        raw = copy.deepcopy(self.config)
        raw.update(stage="layer_screening", reuse_run=str(self.source),
            layer_screening=dict(layers=list(range(12)),sae_architecture="relu_l1",selection_position="cls",reuse_selection={}))
        return raw

    def test_all_layers_configured_without_layer11_restriction(self):
        config = wf.normalize_config(self.screening())
        self.assertEqual(config["layer_screening"]["layers"], list(range(12)))
        self.assertEqual(config["node_gate_policy"], "record_only")
        self.assertNotIn("transfer_validation", config)

    def test_screening_cannot_use_formal_continuation_or_confirmation(self):
        for key, value in (("transfer_validation", {"eval_split":"both"}),
                           ("continue_from", str(self.source)), ("search", {"k_values":[256]})):
            raw = self.screening()
            raw[key] = value
            with self.assertRaisesRegex(ValueError, "development-only"):
                wf.normalize_config(raw)

    def test_reconstruction_count_does_not_replace_layer_screening_progress(self):
        config = self.screening()
        for layer in range(12):
            wf.write_json(self.output/f"sae_transfer_quality/layer_{layer:02d}.json", {"layer":layer})
        wf.write_json(self.output/"status.json", {"state":"running","completed_layers":2,"current_layer":1})
        status = wf.read_status(config)
        self.assertEqual(status["completed_layers"], 2)
        self.assertEqual(status["sae_quality_completed_layers"], 12)


class LayerDecisionTests(unittest.TestCase):
    def test_pareto_keeps_both_metrics_without_forcing_layer11(self):
        rows = [dict(layer=11,faithfulness=.62,completeness=.9),
                dict(layer=3,faithfulness=.85,completeness=.4),
                dict(layer=7,faithfulness=.9,completeness=.5)]
        self.assertEqual(pareto_layers(rows), [3,7])

    def test_missing_or_empty_measurements_do_not_become_selected_layers(self):
        self.assertEqual(pareto_layers([]), [])
        self.assertEqual(pareto_layers([dict(layer=11,faithfulness=None,completeness=.3)]), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
