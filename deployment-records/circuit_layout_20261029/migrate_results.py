"""Move the two allowlisted circuit namespaces; never change saved results."""
import hashlib
import json
import os
from pathlib import Path
import time

root = Path('/root/autodl-tmp/SFC-ALTI').resolve()
results = root / 'results'
destination = results / 'circuit' / 'bert_sst2'
names = ('module_aware_circuit', 'concept_specific_circuit')

def no_active_runner():
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            args = (proc / 'cmdline').read_bytes().decode(errors='replace').split('\0')
        except (OSError, ProcessLookupError):
            continue
        assert not any(Path(a).name in ('run_module_circuit.py', 'run_concept_circuit.py') for a in args), f'Active circuit runner: PID {proc.name}'

def inventory(directory):
    records = {}
    for p in sorted(directory.rglob('*')):
        assert not p.is_symlink(), f'Unexpected symlink: {p}'
        if p.is_file():
            s = p.stat()
            records[p.relative_to(directory).as_posix()] = [s.st_ino, s.st_size, s.st_mtime_ns]
    return records

no_active_runner()
inputs = ['manifest.json', 'sae_quality.json', 'data_partitions.json', 'causal_selection.json']
# Stat identities preserve the large source inputs without loading them.
input_before = {n: [(results/'bert_sst2'/n).stat().st_ino, (results/'bert_sst2'/n).stat().st_size,
                   (results/'bert_sst2'/n).stat().st_mtime_ns] for n in inputs}
planned = []
for name in names:
    src = results / 'bert_sst2' / name
    dst = destination / name
    assert src.resolve().is_relative_to(results.resolve())
    assert dst.resolve().is_relative_to(results.resolve())
    assert src.is_dir() and not src.is_symlink(), src
    assert not dst.exists(), f'Destination exists; refusing to merge: {dst}'
    for status in src.glob('*/status.json'):
        assert json.loads(status.read_text()).get('status') not in ('running', 'pending'), status
    planned.append((src, dst, inventory(src)))

record_dir = root / 'exports' / 'circuit_layout_20261029'
record_dir.mkdir(parents=True, exist_ok=True)
plan = {'target_root': str(destination), 'time_unix': time.time(),
        'moves': [{'source': str(s), 'destination': str(d), 'files': len(i),
                   'bytes': sum(v[1] for v in i.values()), 'inventory': i} for s,d,i in planned],
        'original_inputs': input_before}
(record_dir / 'migration-plan.json').write_text(json.dumps(plan, indent=2))
destination.mkdir(parents=True, exist_ok=True)
no_active_runner()
for src, dst, before in planned:
    assert inventory(src) == before, f'Files changed before move: {src}'
    assert src.stat().st_dev == destination.stat().st_dev, 'Move must be a same-filesystem rename'
    os.rename(src, dst)
    assert not src.exists()
    assert inventory(dst) == before, f'Post-move inventory mismatch: {dst}'
for name, before in input_before.items():
    s = (results / 'bert_sst2' / name).stat()
    assert [s.st_ino, s.st_size, s.st_mtime_ns] == before, name
report = {'target_root': str(destination), 'moves': [
    {'source': str(s), 'destination': str(d), 'files': len(i), 'bytes': sum(v[1] for v in i.values()),
     'verified_same_inodes_sizes_mtimes': True} for s,d,i in planned],
    'original_inputs_unchanged': True, 'experiments_started': False}
(record_dir / 'migration-result.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
