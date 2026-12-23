#!/usr/bin/env python3
"""Numerical/update smoke before publishing measured batch defaults for new work."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import yaml

PROJECT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pool-root',type=Path,required=True)
    args=p.parse_args();root=args.pool_root/'benchmarks'
    recommendation=json.loads((root/'recommendation.json').read_text())
    if recommendation['status']!='selected':raise RuntimeError('No measured common batch')
    configs=root/'selected_configs';output=root/'selected_batch_smoke'
    output.mkdir(exist_ok=True)
    results=[]
    cases=[('quartz_paper','scratch','full'),('quartz_paper','finetune','full'),
           ('quartz_paper','scratch','half'),('quartz_paper','finetune','half'),
           ('quartz_low_lr','finetune','full'),('quartz_low_lr','finetune','half')]
    for config,mode,fraction in cases:
        folder=output/f'{config}_{mode}_{fraction}'
        command=[sys.executable,'-u','-m','trajcast.finetuning.train_paper',
                 '--plan',str(PROJECT/'configs/benchmark_quartz_plan.json'),'--config',str(configs/f'{config}.yaml'),
                 '--output',str(folder),'--seed','43','--mode',mode,'--fraction',fraction,
                 '--device','cuda','--epochs','2','--max-train-batches','25','--max-validation-batches','8']
        subprocess.run(command,cwd=PROJECT,check=True)
        complete=json.loads((folder/'training_complete.json').read_text())
        if complete['completed_epochs']!=2:raise RuntimeError('Smoke epochs incomplete')
        results.append({'case':folder.name,'complete':str(folder/'training_complete.json')})
    record={'passed':True,'cases':results,'selection':recommendation['selection'],
            'recommendation_sha256':hashlib.sha256((root/'recommendation.json').read_bytes()).hexdigest(),
            'validation_scope':'Finite loss and gradients, real optimizer updates, both fractions and optimizer modes. Not proof of convergence equivalence to batch2.'}
    (root/'selected_batch_smoke_passed.json').write_text(json.dumps(record,indent=2)+'\n')
    # Future scripts read this pointer. Historical configurations remain untouched.
    pointer={'status':'ready','study_root':str(args.pool_root),'batch_protocol':'measured-throughput-v1',
             'selection':record['selection'],'configs':{name:str(configs/f'{name}.yaml') for name in ('quartz_paper','quartz_low_lr')},
             'evidence':str(root/'selected_batch_smoke_passed.json')}
    registry=json.loads((PROJECT/'validation/gpu_workspaces_current.json').read_text())
    destination=Path(registry['project'])/'validation/quartz_batch_default.json'
    temporary=destination.with_suffix('.tmp')
    temporary.write_text(json.dumps(pointer,indent=2)+'\n');temporary.replace(destination)
    print(json.dumps(pointer),flush=True)


if __name__=='__main__':main()
