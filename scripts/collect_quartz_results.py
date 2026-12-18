#!/usr/bin/env python3
"""Collect completed test assessments; positive improvement means lower MAE."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import statistics


def collect(root):
    cases=['ft_full','scratch_full','ft_half','scratch_half'];rows=[]
    for seed in [42,43]:
        for case in cases:
            folder=root/f'seed{seed}'/f'assessment_{case}'
            path=folder/'test_errors.json'
            if not path.exists():continue
            test=json.loads(path.read_text())
            if test['partial_test']:continue
            row={'seed':seed,'case':case,'train_pairs':2500 if case.endswith('half') else 5000,
                 'selected_step':test['selected_step'],
                 **{key:test[key] for key in ['displacement_mae_A','velocity_mae_A_per_fs']}}
            full=folder/'assessment_complete.json'
            if full.exists():
                value=json.loads(full.read_text());row.update(rollouts_completed=value['completed'],
                    short_rollouts_passed=value['short_passed'],rollouts_total=value['total'])
            rows.append(row)
    for row in rows:
        if not row['case'].startswith('ft_'):continue
        matches=[r for r in rows if r['seed']==row['seed'] and r['case']=='scratch_'+row['case'].split('_')[1]]
        if not matches:continue
        for metric in ['displacement_mae_A','velocity_mae_A_per_fs']:
            row[metric+'_improvement_pct']=100*(1-row[metric]/matches[0][metric]) if matches[0][metric] else None
    aggregate={}
    for case in cases:
        subset=[row for row in rows if row['case']==case]
        if not subset:continue
        aggregate[case]={'seeds':len(subset)}
        for metric in ['displacement_mae_A','velocity_mae_A_per_fs']:
            values=[r[metric] for r in subset]
            aggregate[case][metric]={'mean':statistics.mean(values),'sample_std':statistics.stdev(values) if len(values)>1 else None}
    result={'complete':len(rows)==8 and all('rollouts_completed' in r for r in rows),
            'test_cases_available':len(rows),'expected_cases':8,'rows':rows,'aggregate':aggregate,
            'improvement_definition':'100 * (1 - finetune_MAE / same_seed_same_fraction_scratch_MAE)'}
    def atomic(path,text):
        temporary=path.with_name(path.name+f'.{os.getpid()}.tmp');temporary.write_text(text);temporary.replace(path)
    atomic(root/'comparison.json',json.dumps(result,indent=2)+'\n')
    if rows:
        columns=list(dict.fromkeys(key for row in rows for key in row))
        stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(rows)
        atomic(root/'comparison.csv',stream.getvalue())
    print(json.dumps(result,indent=2));return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);args=p.parse_args();collect(args.root)
