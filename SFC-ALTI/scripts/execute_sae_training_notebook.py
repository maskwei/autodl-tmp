"""Execute the SAE training companion using the existing fixed experiment kernel."""
import argparse
import json
import os
import traceback
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--view-only', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source = root / 'notebooks/bert_sst2_mixdata/08_BERT_Mixed_SAE_Training.ipynb'
    target = source.with_name('08_BERT_Mixed_SAE_Training.executed.ipynb')
    status_path = target.with_suffix('.status.json')
    kernel = 'feature-circuits-uv'
    expected = '/root/autodl-tmp/envs/feature-circuits/bin/python'
    if KernelSpecManager().get_kernel_spec(kernel).argv[0] != expected:
        raise RuntimeError('Experiment kernel mismatch')
    notebook = nbformat.read(source, as_version=4)
    nbformat.validate(notebook)
    os.environ['SFC_SAE_TRAIN_VIEW_ONLY'] = '1' if args.view_only else '0'
    status = dict(state='running', pid=os.getpid(), view_only=args.view_only,
                  executed_code_cells=0, notebook=str(target))

    def save():
        temporary = target.with_suffix('.ipynb.tmp')
        nbformat.write(notebook, temporary)
        temporary.replace(target)
        temporary = status_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(status, indent=2))
        temporary.replace(status_path)

    def done(cell, cell_index, **kwargs):
        status['executed_code_cells'] += 1
        save()

    save()
    try:
        NotebookClient(notebook, timeout=180, kernel_name=kernel,
                       resources={'metadata': {'path': str(root)}},
                       on_cell_executed=done).execute()
        nbformat.validate(notebook)
        status['state'] = 'complete'
    except BaseException:
        status['state'] = 'failed'
        status['traceback'] = traceback.format_exc()
        raise
    finally:
        save()
        print(json.dumps(status), flush=True)


if __name__ == '__main__':
    main()
