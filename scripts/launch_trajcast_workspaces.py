#!/usr/bin/env python3
"""Launch four audited workers using the maintained GPU workspace implementation."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess

PROJECT = Path(__file__).resolve().parents[1]
MAINTAINED = Path('/mnt/shared-storage-user/zhangyusu/AAA-Basic-Operation-Instruction/gpu-workspace')
ARCHIVE = Path('/mnt/shared-storage-gpfs2/ailab-omnimat-shared/zhangyusu/TrajCast-MD/gpu_workspaces')
REGISTRY = PROJECT/'validation/gpu_workspaces_current.json'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare', 'print', 'predict', 'submit'])
    args = p.parse_args()
    if args.mode == 'prepare':
        if REGISTRY.exists():
            raise SystemExit('Registry exists: inspect existing allocations before preparing another pool')
        now = dt.datetime.now(dt.timezone.utc)
        stamp = now.strftime('%Y%m%d-%H%M%S')
        root = ARCHIVE/stamp
        root.mkdir(parents=True, exist_ok=False)
        record = {'created_at':now.isoformat(), 'route_new_jobs_until':(now+dt.timedelta(days=7)).isoformat(),
                  'namespace':'ailab-ai4chem', 'charged_group':'ai4chem_gpu_pool',
                  'project':str(PROJECT), 'root':str(root), 'worker_hours':'forever',
                  'worker_implementation':str(MAINTAINED/'gpu_workspace.py'),
                  'notes':'Reuse these four queues for new GPU work for seven days. Existing rjobs are not migrated.',
                  'resources_per_worker':{'gpu':1, 'cpu':8, 'memory_mib':64000, 'priority':9},
                  'workspaces':[]}
        for i in range(1, 5):
            name=f'trajcast-ws{i}-{stamp}'
            record['workspaces'].append({'slot':i, 'display_name':name, 'session':str(root/name)})
        REGISTRY.write_text(json.dumps(record,indent=2)+'\n')
        print(REGISTRY)
        return
    record=json.loads(REGISTRY.read_text())
    for entry in record['workspaces']:
        root=Path(entry['session'])
        if (root/'submission-attempted').exists() and args.mode == 'submit':
            print(f"Existing attempt for slot{entry['slot']}; not resubmitting",flush=True)
            continue
        env={**os.environ, 'RJOB_NAMESPACE':record['namespace'], 'RJOB_GROUP':record['charged_group'],
             'JOB_NAME':entry['display_name'], 'SESSION_DIR':entry['session'],
             'WORKER_PYTHON':str(PROJECT/'.venv-gpu/bin/python'), 'RJOB_CPU':'8', 'RJOB_MEMORY':'64000',
             'BACKGROUND':'benchmark', 'ALLOW_IDLE':'false'}
        subprocess.run(['bash',str(MAINTAINED/'launch-forever.sh'),'--'+args.mode],env=env,check=True)
        allocation=root/'allocation.json'
        if allocation.exists():
            entry['allocation']=json.loads(allocation.read_text())
            REGISTRY.write_text(json.dumps(record,indent=2)+'\n')


if __name__ == '__main__':
    main()
