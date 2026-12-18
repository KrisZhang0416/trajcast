#!/usr/bin/env python3
"""Freeze this study separately from the completed 20k-step experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['print','predict','submit'],default='print')
    args=p.parse_args();project=Path(__file__).resolve().parents[1]
    plan=json.loads((project/'validation/quartz_paper_plan.json').read_text());root=Path(plan['root'])
    checked=json.loads((root/'cpu_checks/checks_passed.json').read_text())
    if not checked['passed']:raise ValueError('CPU checks failed')
    if plan['early_stopping_enabled'] or plan['max_epochs']!=1500:raise ValueError('Incorrect user budget')
    snapshot=root/'source'
    if not snapshot.exists():
        snapshot.mkdir()
        for name in ['trajcast','scripts','configs']:
            shutil.copytree(project/name,snapshot/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        for name in ['pyproject.toml','README.md']:shutil.copy2(project/name,snapshot/name)
        shutil.copy2(plan['reference'],snapshot/'configs/quartz_paper_references.json')
        plan.update(reference=str(snapshot/'configs/quartz_paper_references.json'),snapshot=str(snapshot))
        (snapshot/'configs/quartz_paper_study.json').write_text(json.dumps(plan,indent=2)+'\n')
        hashes={str(f.relative_to(snapshot)):hashlib.sha256(f.read_bytes()).hexdigest() for f in snapshot.rglob('*') if f.is_file()}
        (root/'source_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    else:
        plan=json.loads((snapshot/'configs/quartz_paper_study.json').read_text())
        for name,digest in json.loads((root/'source_hashes.json').read_text()).items():
            if hashlib.sha256((snapshot/name).read_bytes()).hexdigest()!=digest:raise ValueError('Source changed '+name)
    jobs=[];stamp=root.name.removeprefix('paper-protocol-').replace('-','')
    for seed in plan['seeds']:
        output=root/f'seed{seed}';name=f'trajcast-quartz1500-s{seed}-{stamp}'
        command=[sys.executable,str(snapshot/'scripts/submit_gpu_pretraining.py'),'--name',name,'--seed',str(seed),
            '--project',str(snapshot),'--output',str(output),'--worker-script','gpu_quartz_paper_worker.py','--epochs','1500']
        if args.mode=='submit':subprocess.run(command+['--mode','predict'],check=True)
        subprocess.run(command+['--mode',args.mode],check=True)
        allocation=output/'allocation.json';jobs.append(json.loads(allocation.read_text()) if allocation.exists() else {'seed':seed,'name':name,'output':str(output)})
    record={'study_root':str(root),'source':str(snapshot),'epochs_per_case':1500,'early_stopping':False,
            'cases':plan['cases'],'jobs':jobs,'mode':args.mode}
    (project/'validation/quartz_paper_gpu_current.json').write_text(json.dumps(record,indent=2)+'\n')
    (root/'study.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':main()
