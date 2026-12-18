#!/usr/bin/env python3
"""Submit a single GPU job for four differential-rate quartz fine-tuning runs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['print','predict','submit'],default='print');args=p.parse_args()
    project=Path(__file__).resolve().parents[1];plan=json.loads((project/'validation/quartz_low_lr_plan.json').read_text())
    root=Path(plan['root']);snapshot=root/'source'
    if not json.loads((root/'cpu_checks/checks_passed.json').read_text())['passed']:raise ValueError('CPU checks not passed')
    if not snapshot.exists():
        snapshot.mkdir()
        for name in ['trajcast','configs','scripts']:
            shutil.copytree(project/name,snapshot/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        for name in ['README.md','pyproject.toml']:shutil.copy2(project/name,snapshot/name)
        shutil.copy2(plan['reference'],snapshot/'configs/quartz_low_lr_references.json')
        plan.update(reference=str(snapshot/'configs/quartz_low_lr_references.json'),snapshot=str(snapshot))
        (snapshot/'configs/quartz_low_lr_study.json').write_text(json.dumps(plan,indent=2)+'\n')
        hashes={str(path.relative_to(snapshot)):hashlib.sha256(path.read_bytes()).hexdigest() for path in snapshot.rglob('*') if path.is_file()}
        (root/'source_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    else:
        plan=json.loads((snapshot/'configs/quartz_low_lr_study.json').read_text())
        for name,digest in json.loads((root/'source_hashes.json').read_text()).items():
            if hashlib.sha256((snapshot/name).read_bytes()).hexdigest()!=digest:raise ValueError('Frozen source changed '+name)
    name='trajcast-quartz-lowlr-'+root.name.removeprefix('low-lr-').replace('-','')
    output=root/'gpu_job'
    command=[sys.executable,str(snapshot/'scripts/submit_gpu_pretraining.py'),'--name',name,'--seed','43',
             '--project',str(snapshot),'--output',str(output),'--worker-script','gpu_quartz_low_lr_worker.py','--epochs','1500']
    if args.mode=='submit':subprocess.run(command+['--mode','predict'],check=True)
    subprocess.run(command+['--mode',args.mode],check=True)
    allocation=output/'allocation.json'
    record={'mode':args.mode,'study_root':str(root),'source':str(snapshot),'gpu_jobs':1,'training_order':plan['training_order'],
            'job':json.loads(allocation.read_text()) if allocation.exists() else {'name':name,'output':str(output)}}
    (project/'validation/quartz_low_lr_gpu_current.json').write_text(json.dumps(record,indent=2)+'\n')
    (root/'study.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':main()
