"""Execute the IMDB reuse notebook in its fixed experiment kernel and retain outputs."""
import argparse
import json
import os
from pathlib import Path
import traceback

import nbformat
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source = root / 'notebooks/bert_imdb/09_BERT_IMDB_Reuse_Mixed_SAE.ipynb'
    if os.environ.get('SFC_IMDB_NOTEBOOK_OUTPUT'):
        output_dir = Path(os.environ['SFC_IMDB_NOTEBOOK_OUTPUT']).resolve()
        if not output_dir.is_relative_to((root / 'results').resolve()):
            raise ValueError('Configured notebook snapshot must stay under project results')
        output_dir.mkdir(parents=True, exist_ok=True)
        target = output_dir / (source.stem + '.executed.ipynb')
    else:
        target = source.with_name(source.stem + '.executed.ipynb')
    status_path = target.with_suffix('.status.json')
    kernel = 'feature-circuits-uv'
    if KernelSpecManager().get_kernel_spec(kernel).argv[0] != '/root/autodl-tmp/envs/feature-circuits/bin/python':
        raise RuntimeError('Experiment kernel mismatch')
    notebook = nbformat.read(source, as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            cell.outputs = []
            cell.execution_count = None
    state = dict(state='running', pid=os.getpid(), report_only=args.report_only,
                 executed_code_cells=0, notebook=str(target))

    def save(**kwargs):
        if 'cell_index' in kwargs:
            state['executed_code_cells'] += 1
        temporary = target.with_name(target.name + f'.{os.getpid()}.tmp')
        nbformat.write(notebook, temporary)
        temporary.replace(target)
        temporary = status_path.with_name(status_path.name + f'.{os.getpid()}.tmp')
        temporary.write_text(json.dumps(state, indent=2))
        temporary.replace(status_path)

    try:
        environment = dict(os.environ, SFC_IMDB_REPORT_ONLY='1' if args.report_only else '0')
        NotebookClient(notebook, timeout=600, startup_timeout=120, kernel_name=kernel,
                       resources={'metadata': {'path': str(root)}}, on_cell_executed=save).execute(env=environment)
        state['state'] = 'complete'
    except BaseException:
        state.update(state='failed', traceback=traceback.format_exc())
        raise
    finally:
        save()
        print(json.dumps(state), flush=True)


if __name__ == '__main__':
    main()
