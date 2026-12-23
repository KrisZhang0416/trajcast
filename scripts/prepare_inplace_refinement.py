#!/usr/bin/env python3
"""Freeze four same-allocation controllers; stage source1000 and all8 MD cases."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil
import yaml

PROJECT=Path(__file__).resolve().parents[1]


def main():
    pointer=PROJECT/'validation/quartz_refinement_current.json'
    if pointer.exists():raise SystemExit('Refinement already prepared; inspect it before duplicating')
    if not json.loads((PROJECT/'validation/inplace_gpu_handoff_checks.json').read_text())['passed']:
        raise ValueError('Handoff preservation checks missing')
    pool=json.loads((PROJECT/'validation/gpu_workspaces_current.json').read_text())
    old=json.loads((PROJECT/'validation/quartz_stage_b_current.json').read_text())
    base=json.loads((PROJECT/'validation/quartz_paper_plan.json').read_text())
    stamp=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d-%H%M%S')
    root=Path(old['root']).parent/f'x100-tau0-pre1000-speedrefine-{stamp}'
    source=root/'code_source';source.mkdir(parents=True,exist_ok=False)
    shutil.copytree(pool['benchmark_source'],source,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in ['scripts/gpu_refine_and_train.py','scripts/refined_batch_policy.py',
                 'scripts/benchmark_quartz_batches.py','trajcast/finetuning/train.py','trajcast/finetuning/train_paper.py']:
        shutil.copy2(PROJECT/name,source/name)
    defaults=json.loads((PROJECT/'validation/quartz_batch_default.json').read_text())
    for mode,key in [('scratch','quartz_paper'),('finetune','quartz_low_lr')]:
        options=yaml.safe_load(Path(defaults['configs'][key]).read_text());options['max_epochs']=1000
        (source/f'configs/stage_b_{mode}.yaml').write_text(yaml.safe_dump(options,sort_keys=False))
    refs=json.loads(Path(base['reference']).read_text());refs['source_epoch']=1000;refs['source_tau']=0
    refs['seeds']={'42':refs['seeds']['42']}
    for seed,entry in refs['seeds'].items():
        checkpoint=Path(entry['checkpoint']).with_name('epoch1000.pt')
        if not checkpoint.exists():raise FileNotFoundError(checkpoint)
        entry.update(checkpoint=str(checkpoint),sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),epoch=1000,tau=0)
    (source/'configs/pretraining_references.json').write_text(json.dumps(refs,indent=2)+'\n')
    plan={**base,'root':str(root),'snapshot':str(source),'reference':str(source/'configs/pretraining_references.json'),
          'max_epochs':1000,'source_epoch':1000,'source_tau':0,'seeds':[42],
          'deviations':base['deviations']+['User2026-12-21: transfer tau0 epoch1000; refine physical batch without replacingGPUallocations.']}
    for name in ('stage_b_plan.json','benchmark_quartz_plan.json'):
        (source/f'configs/{name}').write_text(json.dumps(plan,indent=2)+'\n')
    jobs=[]
    for prior in old['jobs']:
        allocation=next(e for e in pool['workspaces'] if e['slot']==prior['slot'])
        background=json.loads((Path(allocation['session'])/'background.json').read_text())
        fraction='full' if prior['slot'] in (1,2) else 'half'
        jobs.append({'slot':prior['slot'],'seed':42,'mode':prior['mode'],
                     'old_output':prior['output'],'old_task':prior['task'],
                     'session':allocation['session'],'job_id':allocation['allocation']['job_id'],
                     'expected_gpu_uuid':background['device_uuid'],
                     'output':str(root/'seed42'/f"{prior['mode']}_{fraction}"),
                     'fractions':[fraction],'epochs_per_case':1000})
    study={'root':str(root),'project':str(PROJECT),'source':str(source),'created_at':dt.datetime.now(dt.timezone.utc).isoformat(),
           'batch_candidates':[32,40,48,56,64,80,96],'repeats':2,'seconds_per_trial':20,
           'source_epoch':1000,'source_tau':0,'jobs':jobs,'cases':4,'seeds':[42],
           'policy':'Same four GPU allocations; checkpoint-write suspension, then repeated calibration and fresh fixed-batch1000ep conditions.'}
    (root/'study.json').write_text(json.dumps(study,indent=2)+'\n')
    (root/'source_hashes.json').write_text(json.dumps({str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in source.rglob('*') if p.is_file()},indent=2)+'\n')
    pointer.write_text(json.dumps(study,indent=2)+'\n');print(pointer);print(root)


if __name__=='__main__':main()
