"""Execute an existing parameter notebook, saving output after every cell.

This dispatcher contains no training, attribution, or evaluation logic.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--notebook', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--kernel', default='feature-circuits-uv')
    parser.add_argument('--cwd', type=Path, required=True)
    parser.add_argument('--env', action='append', default=[], help='Explicit NAME=VALUE notebook parameters')
    args = parser.parse_args()
    for item in args.env:
        name, value = item.split('=', 1)
        if not name.startswith('SFC_'):
            parser.error('Only SFC_ notebook parameter environment variables are accepted')
        os.environ[name] = value
    import nbformat
    from nbclient import NotebookClient
    source = args.notebook.resolve()
    target = args.output.resolve()
    if target == source or not target.is_relative_to(args.cwd.resolve()):
        parser.error('Executed notebook needs a separate output inside cwd')
    target.parent.mkdir(parents=True, exist_ok=True)
    notebook = nbformat.read(source, as_version=4)
    nbformat.validate(notebook)
    state_path = target.with_suffix('.status.json')
    def save(**state):
        tmp = target.with_suffix('.ipynb.tmp')
        nbformat.write(notebook, tmp)
        tmp.replace(target)
        state_path.write_text(json.dumps(state, indent=2)+'\n')
    def cell_done(cell_index, **kwargs):
        save(state='running', completed_cell=cell_index+1, pid=os.getpid())
    client = NotebookClient(notebook, timeout=None, kernel_name=args.kernel,
        resources={'metadata': {'path': str(args.cwd.resolve())}}, on_cell_executed=cell_done)
    save(state='starting', pid=os.getpid())
    try:
        client.execute()
    except BaseException:
        save(state='failed', pid=os.getpid(), error=traceback.format_exc())
        raise
    save(state='notebook_executed', pid=os.getpid(),
         note='Notebook execution state; consult experiment status for scientific gates')

if __name__ == '__main__':
    main()
