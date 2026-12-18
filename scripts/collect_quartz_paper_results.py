#!/usr/bin/env python3
"""Summarize fixed1500epoch results; incomplete forecasts remain explicit."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import statistics


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);args=p.parse_args()
    cases=['ft_full','scratch_full','ft_half','scratch_half'];rows=[]
    for seed in [42,43]:
        for case in cases:
            folder=args.root/f'seed{seed}';path=folder/f'assessment_{case}'/'assessment_complete.json'
            if not path.exists():continue
            assessment=json.loads(path.read_text());test=assessment['test_errors']
            if test['partial_test']:continue
            training=json.loads((folder/case/'training_complete.json').read_text())
            if training['completed_epochs']!=1500 or training['stop_reason']!='max_epochs':raise ValueError('Incorrect training budget')
            temperatures=[r['temperature'].get('mean_K') for r in assessment['rollouts'] if r['temperature'].get('mean_K') is not None]
            rows.append({'seed':seed,'case':case,'epochs':1500,'optimizer_steps':training['steps'],
                'selected_epoch':test['model']['selected_epoch'],'displacement_mae_A':test['displacement_mae_A'],
                'velocity_mae_A_per_fs':test['velocity_mae_A_per_fs'],'completed_15ns':assessment['completed'],
                'rollouts':assessment['total'],'mean_production_temperature_K':statistics.mean(temperatures) if temperatures else None})
    for row in rows:
        if row['case'].startswith('ft_'):
            match=next((r for r in rows if r['seed']==row['seed'] and r['case']=='scratch_'+row['case'].split('_')[1]),None)
            if match:
                for metric in ['displacement_mae_A','velocity_mae_A_per_fs']:
                    row[metric+'_improvement_pct']=100*(1-row[metric]/match[metric])
    result={'complete':len(rows)==8,'cases_available':len(rows),'expected_cases':8,'rows':rows,
            'reference_MD_available':False,'note':'15ns completion is separate from NVT temperature accuracy and reference-physics agreement.'}
    def atomic(name,value):
        path=args.root/name;temp=path.with_name(path.name+f'.{os.getpid()}.tmp');temp.write_text(value);temp.replace(path)
    atomic('comparison.json',json.dumps(result,indent=2)+'\n')
    if rows:
        stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader();writer.writerows(rows);atomic('comparison.csv',stream.getvalue())
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
