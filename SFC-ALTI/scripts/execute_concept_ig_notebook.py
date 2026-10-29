"""Execute the authored notebook on AutoDL, checkpointing outputs after each cell."""
import argparse
import hashlib
import json
import os
import re
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['all', 'preflight', 'report'], default='all')
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    source = project/'notebooks/06_BERT_SFC_Concept_IG.ipynb'
    target = source.with_name('06_BERT_SFC_Concept_IG.executed.ipynb')
    status_path = target.with_suffix('.status.json')
    notebook = nbformat.read(source, as_version=4)
    nbformat.validate(notebook)
    kernel_name = 'feature-circuits-uv'
    expected_python = '/root/autodl-tmp/envs/feature-circuits/bin/python'
    if KernelSpecManager().get_kernel_spec(kernel_name).argv[0] != expected_python:
        raise RuntimeError('Registered notebook kernel differs from the fixed experiment Python')
    os.environ['SFC_CONCEPT_IG_NOTEBOOK_STAGE'] = args.stage
    status = dict(state='running', pid=os.getpid(), stage=args.stage,
                  source=str(source), executed_notebook=str(target),
                  source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  started_utc=datetime.now(timezone.utc).isoformat(),
                  completed_code_cells=0, expected_code_cells=sum(c.cell_type=='code' for c in notebook.cells))
    began = time.perf_counter()

    def save():
        temporary = target.with_suffix('.ipynb.tmp')
        nbformat.write(notebook, temporary)
        temporary.replace(target)
        temporary = status_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(status, indent=2), encoding='utf-8')
        temporary.replace(status_path)

    def started(cell, cell_index, **kwargs):
        status['current_cell_index'] = cell_index
        save()
        print(f'NOTEBOOK_CELL_START {cell_index}', flush=True)

    def executed(cell, cell_index, **kwargs):
        status['completed_code_cells'] += 1
        status['last_executed_cell_index'] = cell_index
        status['elapsed_seconds'] = time.perf_counter()-began
        save()
        print(f'NOTEBOOK_CELL_EXECUTED {cell_index}', flush=True)

    save()
    try:
        client = NotebookClient(notebook, timeout=None, kernel_name=kernel_name,
                                resources={'metadata': {'path': str(project)}},
                                on_cell_start=started, on_cell_executed=executed)
        client.execute()
        streams = ''.join(o.get('text', '') for c in notebook.cells if c.cell_type=='code'
                          for o in c.get('outputs', []) if o.output_type=='stream')
        outputs = re.findall(r'^OUTPUT=(.+)$', streams, re.MULTILINE)
        if not outputs:
            raise RuntimeError('Notebook did not report its experiment output directory')
        result_dir = Path(outputs[-1].strip())
        run_status = json.loads((result_dir/'execution_status.json').read_text())
        status['experiment_output'] = str(result_dir)
        if run_status['exit_code'] != 0 or run_status['old_files_changed']:
            raise RuntimeError('Notebook workflow failed; inspect failure.json and saved cell outputs')
        if args.stage in ['all', 'preflight']:
            if not json.loads((result_dir/'preflight_gate.json').read_text())['passed']:
                raise RuntimeError('Numerical/method preflight did not pass')
        if args.stage == 'all':
            formal = json.loads((result_dir/'formal_summary.json').read_text())
            if not formal['complete'] or formal['N'] != formal['expected_N']:
                raise RuntimeError('Full notebook did not complete its aligned official evaluation')
            status['formal_samples'] = formal['N']
        nbformat.validate(notebook)
        errors = [i for i,c in enumerate(notebook.cells) if c.cell_type=='code'
                  and any(o.output_type=='error' for o in c.get('outputs', []))]
        if errors or status['completed_code_cells'] != status['expected_code_cells']:
            raise RuntimeError('Notebook contains an error or an unexecuted code cell')
        status['state'] = 'complete'
    except BaseException:
        status['state'] = 'failed'
        status['traceback'] = traceback.format_exc()
        raise
    finally:
        status['elapsed_seconds'] = time.perf_counter()-began
        status['finished_utc'] = datetime.now(timezone.utc).isoformat()
        save()
        print('NOTEBOOK_STATUS='+json.dumps(status), flush=True)


if __name__ == '__main__':
    main()
