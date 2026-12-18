#!/usr/bin/env python3
"""Shared-file status for the single-GPU differential-rate study."""
import json
from pathlib import Path

project=Path(__file__).resolve().parents[1];plan=json.loads((project/'validation/quartz_low_lr_plan.json').read_text())
root=Path(plan['root']);value={'study':str(root),'gpu_jobs':1,'epochs_per_case':1500,'early_stopping':False}
for name in ['job-id.txt','status.json','pilot_passed.json']:
    path=root/'gpu_job'/name
    if path.exists():value[name]=json.loads(path.read_text()) if name.endswith('.json') else path.read_text().strip()
value['runs']=[]
for run in plan['training_order']:
    folder=root/f"seed{run['seed']}"/run['case'];info=dict(run)
    for filename in ['progress.json','training_complete.json']:
        if (folder/filename).exists():
            data=json.loads((folder/filename).read_text());info[filename]={key:data[key] for key in
                ['epoch','completed_epochs','step','steps','best_epoch','best_val_loss','learning_rates','epoch_seconds','stop_reason'] if key in data}
    value['runs'].append(info)
print(json.dumps(value,indent=2))
