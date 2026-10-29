#!/usr/bin/env python3
import hashlib
import importlib.metadata as md
from pathlib import Path
import subprocess
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sfc_alti.io_utils import ROOT,read_json,write_json

def main():
    before=read_json(ROOT/'logs/protected_before.json')
    current={d.metadata['Name']:d.version for d in md.distributions() if d.metadata.get('Name')}
    changes={k:[before['packages'].get(k),current.get(k)] for k in set(before['packages'])|set(current)
             if before['packages'].get(k)!=current.get(k)}
    repositories={}
    for name in ['feature-circuits','transformer-contributions']:
        root=ROOT.parent/name
        now={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*')
             if p.is_file() and '.git' not in p.relative_to(root).parts and '__pycache__' not in p.parts}
        changed={k:[before[name]['files'].get(k),now.get(k)] for k in set(before[name]['files'])|set(now)
                 if before[name]['files'].get(k)!=now.get(k)}
        status=subprocess.check_output(['git','--no-optional-locks','-C',str(root),'status','--porcelain=v1']).decode()
        repositories[name]={'existing_files':len(before[name]['files']),'current_files':len(now),'changed_files':changed,
                            'git_status_unchanged':status==before[name]['status']}
    result={'passed':not changes and all(not r['changed_files'] and r['git_status_unchanged'] for r in repositories.values()),
            'package_version_changes':changes,'package_count':len(current),'repositories':repositories}
    write_json(ROOT/'logs/protected_after.json',result)
    print(result)
    if not result['passed']:sys.exit(1)
if __name__=='__main__':main()
