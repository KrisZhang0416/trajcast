"""Launch the recorded pair of 1000-epoch continuations after ssh-init."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

p = argparse.ArgumentParser()
p.add_argument('--plan', type=Path, required=True)
p.add_argument('--mode', choices=['predict','submit'], required=True)
a = p.parse_args()
d = json.loads(a.plan.read_text())
for run in d['runs']:
    subprocess.run([sys.executable, str(Path(d['project'])/'scripts/submit_gpu_pretraining.py'),
                    '--mode', a.mode, '--name', run['name'], '--seed', str(run['seed']),
                    '--project', d['project'], '--output', run['output'],
                    '--resume', run['resume'], '--resume-sha256', run['resume_sha256'],
                    '--epochs', '1000', '--save-epochs', '500', '1000'], check=True)
if a.mode == 'submit':
    d['jobs'] = [json.loads((Path(run['output'])/'allocation.json').read_text()) for run in d['runs']]
    current = a.plan.parent/'gpu_run_current.json'
    if current.exists():
        (a.plan.parent/'gpu_run_previous_10ep.json').write_bytes(current.read_bytes())
    current.write_text(json.dumps(d,indent=2)+'\n')
    print(json.dumps({'job_ids':[j['job_id'] for j in d['jobs']]},indent=2))
