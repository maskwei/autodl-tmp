import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile

stage = Path(__file__).resolve().parent
root = Path('/root/autodl-tmp/SFC-ALTI').resolve()
with tarfile.open(stage / 'payload.tar.gz') as archive:
    manifest = json.load(archive.extractfile('deployment-manifest.json'))
    assert manifest['target'] == str(root)
    entries = manifest['files']
    assert len(entries) == 3
    payload = {}
    previous = {}
    for item in entries:
        name = item['path']
        target = root / name
        assert target.resolve().is_relative_to(root)
        assert not target.is_symlink()
        data = archive.extractfile(name).read()
        assert hashlib.sha256(data).hexdigest() == item['sha256'], name
        if name.endswith('.py'):
            ast.parse(data, filename=name)
        if name.endswith('.ipynb'):
            for i, cell in enumerate(json.loads(data)['cells']):
                if cell['cell_type'] == 'code':
                    ast.parse(''.join(cell['source']), filename=f'{name}:cell{i}')
        payload[name] = data
        previous[name] = hashlib.sha256(target.read_bytes()).hexdigest() if target.exists() else None
        if 'expected_remote_sha256' in item:
            assert previous[name] == item['expected_remote_sha256'], f'Remote file changed since review: {name}'

backup = root / 'exports' / manifest['deployment_id']
backup.mkdir(exist_ok=False, parents=True)
for name, digest in previous.items():
    if digest is not None:
        saved = backup / 'before' / name
        saved.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / name, saved)
        assert hashlib.sha256(saved.read_bytes()).hexdigest() == digest
(backup / 'manifest.json').write_text(json.dumps(manifest, indent=2))
(backup / 'previous.json').write_text(json.dumps(previous, indent=2))

# Check all preconditions before the first replacement.
for name, digest in previous.items():
    target = root / name
    current = hashlib.sha256(target.read_bytes()).hexdigest() if target.exists() else None
    assert current == digest, f'Remote file changed during backup: {name}'

results = []
for item in entries:
    name = item['path']
    target = root / name
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + '.' + manifest['deployment_id'] + '.tmp')
    with temporary.open('xb') as handle:
        handle.write(payload[name])
    if previous[name] is not None:
        shutil.copymode(target, temporary)
    os.replace(temporary, target)
    actual = hashlib.sha256(target.read_bytes()).hexdigest()
    assert actual == item['sha256'], name
    results.append(dict(item, previous_sha256=previous[name], verified=True,
                        action='created' if previous[name] is None else 'updated' if previous[name] != actual else 'unchanged'))

report = {'deployment_id': manifest['deployment_id'], 'target': str(root),
          'backup': str(backup), 'files': results, 'all_hashes_match': True,
          'python_ast': 'passed', 'notebook_code_ast': 'passed',
          'unit_tests': 'not_run', 'experiments': 'not_run'}
(backup / 'deployment-result.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
