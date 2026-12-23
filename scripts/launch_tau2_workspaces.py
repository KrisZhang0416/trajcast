#!/usr/bin/env python3
"""Print,predict,submit the four explicitly authorized additional allocations."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

PROJECT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['print','predict','submit']);args=p.parse_args()
    path=PROJECT/'validation/gpu_workspaces_tau2_current.json';record=json.loads(path.read_text())
    if args.mode=='submit':
        study=json.loads(Path(record['study']).read_text())
        if not Path(study['tau0_adopted_batch']).exists():raise RuntimeError('First finish tau0 batch selection and training submission')
    for entry in record['workspaces']:
        session=Path(entry['session'])
        if args.mode=='submit' and (session/'allocation.json').exists():continue
        cmd=[sys.executable,str(Path(record['source'])/'scripts/submit_gpu_pretraining.py'),'--mode',args.mode,
             '--name',entry['display_name'],'--seed','42','--project',record['source'],'--output',entry['session'],
             '--worker-script','gpu_tau2_workspace_worker.py','--epochs','1000']
        subprocess.run(cmd,check=True)
        if (session/'allocation.json').exists():
            entry['allocation']=json.loads((session/'allocation.json').read_text());path.write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':main()
