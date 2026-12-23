#!/usr/bin/env python3
"""Prepare four authorized additional workspaces and their fair-subset tasks."""
import datetime as dt
import json
from pathlib import Path
import shutil

PROJECT=Path(__file__).resolve().parents[1]


def main():
    pointer=PROJECT/'validation/gpu_workspaces_tau2_current.json'
    if pointer.exists():raise SystemExit('Additional workspace pool already prepared')
    parent=json.loads((PROJECT/'validation/quartz_refinement_current.json').read_text())
    subsets=json.loads((PROJECT/'validation/fair_subsets_current.json').read_text())
    temporal=json.loads((PROJECT/'validation/temporal_gpu_current.json').read_text())
    run=next(r for r in temporal['runs'] if r['seed']==42)
    stamp=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d-%H%M%S')
    root=Path(parent['root']).parent/f'x100-tau2-pre1000-seed42-{stamp}'
    source=root/'code_source';shutil.copytree(parent['source'],source,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in ['scripts/gpu_tau2_finetune.py','scripts/gpu_tau2_workspace_worker.py','scripts/gpu_mp20_subset_worker.py',
                 'scripts/gpu_lower_y_worker.py','scripts/submit_gpu_pretraining.py','trajcast/pretraining/data.py',
                 'trajcast/pretraining/train.py','trajcast/finetuning/train_paper.py','trajcast/finetuning/train.py']:
        shutil.copy2(PROJECT/name,source/name)
    plan=json.loads((source/'configs/stage_b_plan.json').read_text())
    plan.update(root=str(root),reference=str(root/'references_tau2.json'),source_epoch=1000,source_tau=2,
                subset_manifest=str(Path(subsets['root'])/'manifest.json'),seeds=[42],max_epochs=1000)
    (root/'configs').mkdir();(root/'configs/plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    tau0={**plan,'reference':str(Path(parent['source'])/'configs/pretraining_references.json'),'source_tau':0}
    (root/'configs/plan_tau0.json').write_text(json.dumps(tau0,indent=2)+'\n')
    jobs=[];workspaces=[]
    for slot,role,fraction in [(1,'tau2_finetune','full'),(2,'tau2_finetune','half'),(3,'mp20_subsets',None),(4,'lower_y',None)]:
        name=f'trajcast-tau2-ws{slot}-{stamp}';session=root/'workspaces'/name;session.mkdir(parents=True)
        output=root/('mp20_subsets' if role=='mp20_subsets' else 'lower_y' if role=='lower_y' else f'ft_{fraction}')
        jobs.append({'slot':slot,'role':role,'fraction':fraction,'seed':42,'learning_rate_protocol':'low_lr','output':str(output)})
        workspaces.append({'slot':slot,'display_name':name,'session':str(session),'role':role})
        (session/'dispatch_spec.json').write_text(json.dumps({'study':str(root/'study.json'),'slot':slot},indent=2)+'\n')
    study={'root':str(root),'project':str(PROJECT),'source':str(source),'created_at':dt.datetime.now(dt.timezone.utc).isoformat(),
           'tau0_root':parent['root'],'tau0_adopted_batch':str(Path(parent['root'])/'adopted_batch.json'),
           'tau2_checkpoint':str(Path(run['output'])/'pretraining/epoch1000.pt'),
           'reference_template':str(Path(parent['source'])/'configs/pretraining_references.json'),
           'subset_manifest':str(Path(subsets['root'])/'manifest.json'),'jobs':jobs,'seed':42}
    (root/'study.json').write_text(json.dumps(study,indent=2)+'\n')
    registry={'root':str(root),'source':str(source),'study':str(root/'study.json'),'project':str(PROJECT),
              'namespace':'ailab-ai4chem','charged_group':'ai4chem_gpu_pool','workspaces':workspaces,
              'route_new_jobs_until':'2026-12-25T07:44:16+00:00','authorized_additional_gpus':4}
    pointer.write_text(json.dumps(registry,indent=2)+'\n');print(pointer);print(root)


if __name__=='__main__':main()
