"""Predict or submit the separate three-time experiment after official ssh-init."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

p=argparse.ArgumentParser()
p.add_argument('--plan',type=Path,required=True)
p.add_argument('--mode',choices=['print','predict','submit'],default='print')
a=p.parse_args();plan=json.loads(a.plan.read_text())
for run in plan['runs']:
    command=[sys.executable,str(Path(plan['project'])/'scripts/submit_gpu_pretraining.py'),
             '--mode',a.mode,'--name',run['name'],'--seed',str(run['seed']),
             '--project',plan['project'],'--output',run['output']]
    if plan.get('initialization_mode')=='random':
        command += ['--worker-script','gpu_temporal_scratch_worker.py']
    else:
        command += ['--worker-script','gpu_temporal_worker.py','--wait-for-checkpoint','--resume',run['initialize']]
    command += ['--epochs','1000','--save-epochs','250','500','750','1000']
    subprocess.run(command,check=True)
if a.mode=='submit':
    plan['jobs']=[json.loads((Path(r['output'])/'allocation.json').read_text()) for r in plan['runs']]
    (a.plan.parent/'temporal_gpu_current.json').write_text(json.dumps(plan,indent=2)+'\n')
    print(json.dumps({'job_ids':[j['job_id'] for j in plan['jobs']]},indent=2))
