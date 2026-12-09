#!/usr/bin/env python3
"""Plan/apply the guarded results/bert_* -> results/bert/bert_* migration.

Only source/configuration files and notebook sources are edited. Saved results,
binary checkpoints, historical exports and notebook outputs are not rewritten.
Each edited file is backed up, each directory uses a same-filesystem rename,
and inventories are verified. This script never starts an experiment.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time


HELPER = '''
def _bert_paths():
    """Load the shared relocation helper without requiring a package install."""
    import importlib
    import sys
    from pathlib import Path
    project = next(p for p in Path(__file__).resolve().parents if (p / 'sfc_alti').is_dir())
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    return importlib.import_module('sfc_alti.result_paths')

'''


def path_literals(text):
    text = re.sub(r'(?<![A-Za-z0-9_])results/(?=bert_)', 'results/bert/', text)
    # Path('results') / 'bert_sst2', including f'bert_{dataset}' constructions.
    text = re.sub(r'''(['"]results['"])(\s*/\s*)(?=[fFrR]*['"]bert_)''',
                  r"\1 / 'bert' / ", text)
    return text


def rewrite_python(text, compatibility=True):
    text = path_literals(text)
    # Routes dynamically named runs too, while keeping synthetic/non-BERT tests
    # and other model families in their previous locations.
    names = r'(?:EXPERIMENT_ID|EXPERIMENT|NAME|handoff\.NAME|args\.experiment|experiment_name\(config\))'
    text = re.sub(r'''(['"]results['"])(\s*/\s*)(''' + names + r''')\b''',
                  lambda m: m[1] + m[2] + "('bert' if str(" + m[3] + ").startswith('bert_') else '.') / " + m[3], text)
    # experiment_name(config) ends in ')', so it needs a non-word boundary.
    text = re.sub(r'''(['"]results['"])\s*/\s*experiment_name\(config\)''',
                  lambda m: m[1] + " / ('bert' if experiment_name(config).startswith('bert_') else '.') / experiment_name(config)", text)
    text = text.replace('"results/" + NAME', '"results/bert/" + NAME')
    text = text.replace('project / "results" / (run.name +', 'project / "results" / "bert" / (run.name +')
    text = text.replace('output.parent != project / "results"',
                        'output.parent not in (project / "results", project / "results" / "bert")')
    text = text.replace('output.parent.resolve() != (project / "results").resolve()',
                        'output.parent.resolve() not in ((project / "results").resolve(), (project / "results" / "bert").resolve())')
    text = text.replace("out.parent != root / 'results'",
                        "out.parent not in (root / 'results', root / 'results' / 'bert')")
    text = text.replace('separate direct child of project/results"', 'separate direct child of project/results or project/results/bert"')
    text = text.replace('fresh separate child of project/results"', 'fresh separate child of project/results or project/results/bert"')
    text = text.replace('glob("*/data_partitions.json")', 'glob("**/data_partitions.json")')

    tree = ast.parse(text)
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    lines = text.splitlines(keepends=True)
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))

    def span(node):
        # AST column offsets are UTF-8 byte offsets, not Unicode characters.
        start = starts[node.lineno-1] + len(lines[node.lineno-1].encode()[:node.col_offset].decode())
        end = starts[node.end_lineno-1] + len(lines[node.end_lineno-1].encode()[:node.end_col_offset].decode())
        return start, end

    replacements = []
    for node in ast.walk(tree):
        if compatibility and isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (isinstance(node.func.value, ast.Name) and node.func.value.id == 'json'
                    and node.func.attr == 'loads' and node.args
                    and any(isinstance(n, ast.Attribute) and n.attr == 'read_text' for n in ast.walk(node.args[0]))):
                a,b = span(node.func)
                replacements.append((a,b,'_bert_paths().loads_result_json'))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            # Some callers consume plain dictionaries, not the shared JSON reader.
            parent = parents.get(node)
            already_resolved = (isinstance(parent, ast.Call) and isinstance(parent.func, ast.Attribute)
                                and parent.func.attr == 'result_path')
            if not already_resolved and any(isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant)
                   and n.slice.value == 'best_checkpoint' for n in ast.walk(node.right)):
                a,b = span(node)
                replacements.append((a,b,'_bert_paths().result_path(' + text[a:b] + ')'))
    # Do not nest/overlap source replacements.
    chosen = []
    for item in sorted(replacements, key=lambda x: (x[0], -x[1])):
        if not chosen or item[0] >= chosen[-1][1]:
            chosen.append(item)
    for a,b,new in reversed(chosen):
        text = text[:a] + new + text[b:]
    if chosen and 'def _bert_paths():' not in text:
        tree = ast.parse(text)
        first = 0
        for node in tree.body:
            if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)) or (
                    isinstance(node, ast.ImportFrom) and node.module == '__future__'):
                first = node.end_lineno
            else:
                break
        chunks = text.splitlines(keepends=True)
        text = ''.join(chunks[:first]) + HELPER + ''.join(chunks[first:])
    ast.parse(text)
    return text


def transform(path, data):
    text = data.decode('utf-8-sig')
    if path.suffix == '.ipynb':
        nb = json.loads(text)
        changed = False
        for cell in nb['cells']:
            old = ''.join(cell['source'])
            # Notebook cells have no __file__; only their literal/dynamic paths
            # are rewritten, while shared scripts handle saved JSON path values.
            new = path_literals(old)
            new = re.sub(r'''(['"]results['"])\s*/\s*(EXPERIMENT_ID|EXPERIMENT)\b''',
                         lambda m: m[1] + " / 'bert' / " + m[2], new)
            if new != old:
                cell['source'] = new.splitlines(keepends=True)
                changed = True
            if cell['cell_type'] == 'code' and not new.lstrip().startswith(('%','!')):
                ast.parse(new)
        return (json.dumps(nb, ensure_ascii=False, indent=1)+'\n').encode() if changed else data
    if path.suffix == '.py':
        compatibility = (path_literals(text) != text or 'best_checkpoint' in text
                         or path.name in ('io_utils.py', 'sae_concept_workflow.py',
                                          'configured_comp_suff.py', 'full_workflow_notebook.py',
                                          'notebook_training.py', 'notebook_worker.py', 'full_workflow_worker.py'))
        return rewrite_python(text, compatibility).encode()
    return path_literals(text).encode()


def inventory(directory):
    result = {}
    for p in directory.rglob('*'):
        assert not p.is_symlink(), f'Unexpected symlink: {p}'
        if p.is_file():
            st = p.stat()
            result[p.relative_to(directory).as_posix()] = [st.st_ino, st.st_size, st.st_mtime_ns]
    return result


def active_writers(project, directories):
    if os.name == 'nt':
        return []
    found = []
    sources = tuple(str(p) for p in directories)
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            args = (proc/'cmdline').read_bytes().decode(errors='replace').split('\0')
            if any(a.endswith(('.py','ipykernel_launcher')) and not a.endswith('migrate_bert_results.py') for a in args):
                # Exact open writable files are more reliable than stale status.json.
                for fd in (proc/'fd').iterdir():
                    try:
                        target = os.readlink(fd)
                        flags = next(line for line in (proc/'fdinfo'/fd.name).read_text().splitlines() if line.startswith('flags:'))
                        if target.startswith(sources) and int(flags.split()[1],8) & 3:
                            found.append({'pid': proc.name, 'file': target})
                    except (OSError, StopIteration):
                        pass
                if any(a.startswith(str(project/'scripts')) and any(x in a for x in ('worker','workflow','run_module_circuit','run_concept_circuit')) for a in args):
                    found.append({'pid': proc.name, 'command': args})
        except OSError:
            pass
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--apply', action='store_true')
    options = parser.parse_args()
    project = options.project.resolve()
    assert (project/'sfc_alti').is_dir()
    results = project/'results'
    directories = sorted(p for p in results.glob('bert_*') if p.is_dir())
    changes = []
    candidates = []
    for folder in ('scripts','sfc_alti','configs','notebooks','tests','docs'):
        candidates += list((project/folder).rglob('*'))
    candidates += list(project.glob('*.md'))
    candidates += [project/'results/circuit/README.md']
    for directory in directories:
        candidates += list(directory.glob('*.py'))
    for p in sorted(set(candidates)):
        if not p.is_file() or any(part in ('.ipynb_checkpoints','__pycache__') for part in p.parts):
            continue
        # train_sae.py participates in the frozen SAE-key hash. Its consumers
        # resolve completion paths; changing this file would change SAE identity.
        if p.name in ('migrate_bert_results.py','result_paths.py','test_result_paths.py','train_sae.py') or p.suffix not in ('.py','.ipynb','.json','.yaml','.yml','.md','.sh'):
            continue
        old = p.read_bytes()
        new = transform(p, old)
        if new != old:
            changes.append((p,old,new))
    plan = {'project':str(project), 'directories':[p.name for p in directories],
            'edits':[str(p.relative_to(project)) for p,_,_ in changes],
            'active_writers': active_writers(project,directories), 'apply':options.apply}
    print(json.dumps(plan,ensure_ascii=False,indent=2),flush=True)
    if not options.apply:
        return
    assert not plan['active_writers'], 'Active writers found; nothing moved or edited'
    for directory in directories:
        assert directory.resolve().parent == results.resolve() and not directory.is_symlink()
        assert not (results/'bert'/directory.name).exists(), 'Refusing to merge existing directories'
    stamp = time.strftime('%Y%m%d_%H%M%S')
    backup = project/'exports'/('bert_layout_'+stamp)
    backup.mkdir(parents=True,exist_ok=False)
    (backup/'plan.json').write_text(json.dumps(plan,indent=2))
    for p,old,new in changes:
        saved=backup/'before'/p.relative_to(project)
        saved.parent.mkdir(parents=True,exist_ok=True)
        saved.write_bytes(old)
        assert p.read_bytes()==old, f'File changed during review: {p}'
    snapshots = {p.name:inventory(p) for p in directories}
    assert not active_writers(project,directories), 'Writer started during preflight'
    for p,old,new in changes:
        assert p.read_bytes()==old, f'File changed during backup: {p}'
        temp=p.with_name(p.name+'.bert-layout-tmp')
        temp.write_bytes(new)
        shutil.copymode(p,temp)
        os.replace(temp,p)
        for directory in directories:
            if p.is_relative_to(directory):
                st = p.stat()
                snapshots[directory.name][p.relative_to(directory).as_posix()] = [st.st_ino, st.st_size, st.st_mtime_ns]
    target=results/'bert'
    target.mkdir(exist_ok=True)
    moved=[]
    for directory in directories:
        destination=target/directory.name
        assert inventory(directory)==snapshots[directory.name]
        assert directory.stat().st_dev==target.stat().st_dev
        os.rename(directory,destination)
        assert inventory(destination)==snapshots[directory.name]
        moved.append({'source':str(directory),'destination':str(destination),'files':len(snapshots[directory.name])})
    report={'moved':moved,'edited_files':len(changes),'backup':str(backup),
            'inventory_verified':True,'experiments_started':False}
    (backup/'result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
