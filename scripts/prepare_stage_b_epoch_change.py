#!/usr/bin/env python3
"""Prepare an immutable epoch-limit change; never terminates active allocations."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil
import yaml

PROJECT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--epochs',type=int,default=1000)
    args=p.parse_args();record=json.loads((PROJECT/'validation/quartz_stage_b_current.json').read_text())
    root=Path(record['root']);stamp=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d-%H%M%S')
    source=root/f'source-epochs{args.epochs}-{stamp}'
    shutil.copytree(record['source'],source,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(PROJECT/'scripts/gpu_quartz_stage_b_worker.py',source/'scripts/gpu_quartz_stage_b_worker.py')
    for mode in ('scratch','finetune'):
        config=source/f'configs/stage_b_{mode}.yaml';options=yaml.safe_load(config.read_text())
        options['max_epochs']=args.epochs;config.write_text(yaml.safe_dump(options,sort_keys=False))
    plan_path=source/'configs/stage_b_plan.json';plan=json.loads(plan_path.read_text())
    hash_path=root/f'source_hashes_epochs{args.epochs}_{stamp}.json'
    plan.update(snapshot=str(source),max_epochs=args.epochs,source_hashes=str(hash_path),
                reference=str(source/'configs/stage_b_references.json'),
                checkpoint_policy='best, latest, epoch250/500/750/1000, final')
    plan_path.write_text(json.dumps(plan,indent=2)+'\n')
    hashes={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in source.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    hash_path.write_text(json.dumps(hashes,indent=2)+'\n')
    pending={'prepared_at':dt.datetime.now(dt.timezone.utc).isoformat(),'requested_epochs':args.epochs,
             'previous_epochs':1500,'status':'prepared_not_applied_to_live_tasks',
             'root':str(root),'source':str(source),'source_hashes':str(hash_path),
             'preserve_checkpoints_and_optimizer':True,'jobs':record['jobs'],
             'blocker':'Worker has no active-task cancellation API; container-control access denied by cluster RBAC. Reallocation needs user decision.'}
    (PROJECT/'validation/quartz_epoch_change_pending.json').write_text(json.dumps(pending,indent=2)+'\n')
    print(json.dumps({k:v for k,v in pending.items() if k!='jobs'},indent=2))


if __name__=='__main__':main()
