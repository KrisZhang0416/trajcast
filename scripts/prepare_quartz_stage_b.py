#!/usr/bin/env python3
"""Freeze a four-worker, eight-case first block from measured batch defaults."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil
import yaml

PROJECT=Path(__file__).resolve().parents[1]


def main():
    pointer=PROJECT/'validation/quartz_stage_b_current.json'
    if pointer.exists():raise SystemExit('Existing stageB record: inspect it before preparing another')
    defaults=json.loads((PROJECT/'validation/quartz_batch_default.json').read_text())
    if defaults['status']!='ready' or defaults['selection']['batch_size']!=32:raise ValueError('Measured batch32 not ready')
    evidence=json.loads(Path(defaults['evidence']).read_text())
    if not evidence['passed']:raise ValueError('GPU numerical checks failed')
    reuse=json.loads((PROJECT/'validation/x100_tau0_reuse_audit.json').read_text())
    if not reuse['passed']:raise ValueError('Source pretraining reuse not audited')
    pool=json.loads((PROJECT/'validation/gpu_workspaces_current.json').read_text())
    old=json.loads((PROJECT/'validation/quartz_paper_plan.json').read_text())
    stamp=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d-%H%M%S')
    root=Path(old['root']).parent/f'x100-tau0-b32-{stamp}'
    source=root/'source';source.mkdir(parents=True,exist_ok=False)
    # Base implementation is exactly the GPU-tested batch benchmark snapshot.
    shutil.copytree(pool['benchmark_source'],source,dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(PROJECT/'scripts/gpu_quartz_stage_b_worker.py',source/'scripts/gpu_quartz_stage_b_worker.py')
    for mode,config in [('scratch','quartz_paper'),('finetune','quartz_low_lr')]:
        options=yaml.safe_load(Path(defaults['configs'][config]).read_text());options['max_epochs']=1000
        (source/f'configs/stage_b_{mode}.yaml').write_text(yaml.safe_dump(options,sort_keys=False))
    shutil.copy2(old['reference'],source/'configs/stage_b_references.json')
    plan={**old,'root':str(root),'snapshot':str(source),'reference':str(source/'configs/stage_b_references.json'),
          'x_percent':100,'tau':0,'y_percent':[50,100],'batch_size':32,
          'max_epochs':1000,'pretraining_reuse_audit':str(PROJECT/'validation/x100_tau0_reuse_audit.json'),
          'measured_batch_evidence':defaults['evidence'],'early_stopping_enabled':False,
          'deviations':old['deviations']+['New measured batch32 protocol (paper uses batch2).',
             'Primary finetune uses backbone1e-4/head1e-3; scratch0.01. Same-LR initialization-only control remains a separate planned test.']}
    (source/'configs/stage_b_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    hashes={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in source.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    (root/'source_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    jobs=[]
    for slot,seed,mode in [(1,42,'scratch'),(2,42,'finetune'),(3,43,'scratch'),(4,43,'finetune')]:
        jobs.append({'slot':slot,'seed':seed,'mode':mode,'output':str(root/f'seed{seed}'/mode),
                     'fractions':['full','half'],'epochs_per_case':1000,'batch_size':32})
    record={'created_at':dt.datetime.now(dt.timezone.utc).isoformat(),'root':str(root),'source':str(source),
            'stage':'B-first-block','cases':8,'pretrain_x_percent':100,'tau':0,'jobs':jobs,
            'matched_control_note':'Data, MD head initialization and sample order paired; LR differs in primary practical adaptation comparison.'}
    (root/'study.json').write_text(json.dumps(record,indent=2)+'\n')
    pointer.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2))


if __name__=='__main__':main()
