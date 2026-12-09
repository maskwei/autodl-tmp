
def _bert_paths():
    """Load the shared relocation helper without requiring a package install."""
    import importlib
    import sys
    from pathlib import Path
    project = next(p for p in Path(__file__).resolve().parents if (p / 'sfc_alti').is_dir())
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    return importlib.import_module('sfc_alti.result_paths')

from pathlib import Path
import copy,json,sys
root=Path("/root/autodl-tmp/SFC-ALTI");sys.path.insert(0,str(root))
from scripts.official_compare_all import compact_write,load_node_effects
from scripts.summarize_official_comparison import summarize
path=root/"logs/official_storage_regression/attributions/sample_00000.json"
if path.exists():raise FileExistsError("Regression evidence exists")
record={"sample_id":"fixture","methods":{"original_alti":{"scores":[-0.0,1e-40,.1234567890123456]}},
 "node_effects":[{"layer":i%12,"feature_id":i,"delta_margin":(-1)**i*(i+1)*1e-30} for i in range(50)]}
original=copy.deepcopy(record);compact_write(path,record)
saved=_bert_paths().loads_result_json(path.read_text())
assert saved["methods"]==original["methods"] and record["methods"]==original["methods"]
assert load_node_effects(saved)==original["node_effects"]
assert "node_effects" not in record
summary=summarize(root/"results/bert/bert_sst2/official_protocol/first_1000_test/original_alti")
row=summary["table"][0]
assert row["delta Comp"]==0 and row["delta Suff"]==0 and row["n"]==1000
report={"lossless_node_effect_roundtrip":"PASS","score_vectors_unchanged":"PASS",
 "node_effects_not_accumulated_in_ram":"PASS","official_point_estimates_unchanged":"PASS",
 "baseline_paired_deltas_zero":"PASS","bootstrap_repetitions":summary["statistics"]["repetitions"],
 "bootstrap_seed":summary["statistics"]["seed"],"baseline_row":row}
(root/"logs/official_storage_regression/report.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
