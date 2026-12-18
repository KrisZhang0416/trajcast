#!/usr/bin/env python3
"""Read status and current epoch for the fixed1500epoch study."""
import json
from pathlib import Path

project=Path(__file__).resolve().parents[1]
plan=json.loads((project/'validation/quartz_paper_plan.json').read_text())
for seed in plan['seeds']:
    root=Path(plan['root'])/f'seed{seed}';value={'seed':seed,'output':str(root),'epochs_per_case':1500,'early_stopping':False}
    for name in ['job-id.txt','status.json','pilot_passed.json']:
        if (root/name).exists():value[name]=json.loads((root/name).read_text()) if name.endswith('.json') else (root/name).read_text().strip()
    value['cases']={}
    for case in plan['cases']:
        info={}
        for name in ['progress.json','training_complete.json']:
            if (root/case/name).exists():
                data=json.loads((root/case/name).read_text());info[name]={key:data[key] for key in
                    ['epoch','completed_epochs','step','steps','best_epoch','best_val_loss','learning_rate','epoch_seconds','elapsed_seconds','seconds','stop_reason'] if key in data}
        assessment=root/f'assessment_{case}'
        if (assessment/'test_errors.json').exists():
            test=json.loads((assessment/'test_errors.json').read_text());info['test']={key:test[key] for key in ['displacement_mae_A','velocity_mae_A_per_fs','partial_test']}
        if (assessment/'assessment_complete.json').exists():
            data=json.loads((assessment/'assessment_complete.json').read_text());info['rollouts']={'completed':data['completed'],'total':data['total']}
        value['cases'][case]=info
    print(json.dumps(value,indent=2))
