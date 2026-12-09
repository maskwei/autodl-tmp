import ast
import contextlib
import importlib.util
import io
import json
from pathlib import Path

workspace = Path('/root/autodl-tmp')
project = workspace / 'SFC-ALTI'
spec = importlib.util.spec_from_file_location('module_runner', project/'scripts/run_module_circuit.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
ws = runner.Workspace(workspace)
assert ws.base == project/'results/bert_sst2'
assert ws.circuit_base == project/'results/circuit/bert_sst2'
for name in ('manifest.json','sae_quality.json','causal_selection.json','data_partitions.json'):
    assert (ws.base/name).is_file(), name
for kind in ('module_aware_circuit','concept_specific_circuit'):
    assert (ws.circuit_base/kind).is_dir()
    assert not (ws.base/kind).exists()
assert (ws.circuit_base/'module_aware_circuit/mean_ref_v1/source_manifest.json').is_file()
assert (ws.circuit_base/'concept_specific_circuit/concept_dev_v1/frozen_config.json').is_file()
checks = []
for p in sorted((project/'notebooks/bert_sst2_circuit').glob('*.ipynb')):
    nb = json.loads(p.read_text())
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            ast.parse(''.join(cell['source']))
    setup = next(c for c in nb['cells'] if 'WORKSPACE = find_workspace()' in ''.join(c['source']))
    namespace = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(''.join(setup['source']), str(p), 'exec'), namespace)
    assert namespace['RESULTS'].parent == ws.circuit_base
    if 'SOURCE' in namespace:
        assert namespace['SOURCE'] == ws.circuit_base/'module_aware_circuit'
        assert (namespace['SOURCE']/namespace['SOURCE_RUN']).is_dir()
    assert "log_dir = RESULTS / '_notebook_logs'" in ''.join(nb['cells'][3]['source'])
    checks.append({'notebook': p.name, 'results': str(namespace['RESULTS']), 'path_check': 'passed'})
report = {'runner_paths': 'passed', 'input_files': 'passed', 'source_and_frozen_config': 'passed',
          'old_circuit_directories_absent': True, 'notebooks': checks,
          'validation_scope': 'configuration cells and file existence only; no tests or experiments run'}
(project/'exports/circuit_layout_20261029/path-validation.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
