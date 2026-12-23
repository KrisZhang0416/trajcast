#!/usr/bin/env python3
"""Export seed42/pre1000 execution scope; explicitly defer the larger grid."""
import csv
import json
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[1]


def main():
    v=PROJECT/'validation';main=json.loads((v/'quartz_refinement_current.json').read_text())
    pool=json.loads((v/'gpu_workspaces_tau2_current.json').read_text());ext=json.loads(Path(pool['study']).read_text())
    subsets=json.loads((v/'fair_subsets_current.json').read_text());rows=[]
    def md_subset(y):return subsets['quartz']['fractions'][{10:'y010',25:'y025',50:'half',100:'full'}[y]]
    def original_case(mode,y):
        fraction='full' if y==100 else 'half'
        return next(j for j in main['jobs'] if j['mode']==mode and j['fractions']==[fraction])
    for x in [10,25,50,100]:
        for tau in [0,1,2]:
            protocol='geometry-static0.2-derivative0.8-v1' if tau==0 else ('legacy-L0-plus-mean-future-v1' if x==100 and tau==2 else 'balanced-current-future-v1')
            pre=f'pre_x{x:03d}_tau{tau}_seed42';current_pre=x in [10,25,50] and tau==0
            status='reused_epoch1000_verified' if x==100 and tau==0 else 'running_original_pretraining' if x==100 and tau==2 else 'scheduled_reserved_gpu' if current_pre else 'deferred_not_submitted'
            subset=subsets['mp20']['fractions'][str(x)];pre_output=str(Path(ext['root'])/f'mp20_subsets/x{x:03d}') if current_pre else ''
            rows.append(dict(experiment_id=pre,kind='pretrain',x_percent=x,y_percent='',tau=tau,times_fs=json.dumps([5*i for i in range(tau+1)]),seed=42,epochs=1000,pretrain_checkpoint_epoch='',depends_on='',priority='current' if current_pre or (x==100 and tau in [0,2]) else 'deferred',status=status,pretraining_protocol=protocol,subset_indices=subset['indices'],subset_sha256=subset['indices_sha256'],output=pre_output))
            for y in [10,25,50,100]:
                current=x==100 and tau in [0,2];status='deferred_not_submitted';output=''
                if current and y in [50,100] and tau==0:
                    job=original_case('finetune',y);output=str(Path(job['output'])/job['fractions'][0]);status='running'
                elif current and y in [50,100]:
                    job=next(j for j in ext['jobs'] if j['role']=='tau2_finetune' and j['fraction']==('full' if y==100 else 'half'))
                    output=str(Path(job['output'])/'training');status='scheduled_waiting_gpu_or_epoch1000'
                elif current:
                    output=str(Path(ext['root'])/'lower_y'/f'y{y:03d}'/f'tau{tau}_ft'/'training');status='scheduled_after_main_submissions'
                data=md_subset(y)
                rows.append(dict(experiment_id=f'md_x{x:03d}_y{y:03d}_tau{tau}_pre1000_seed42',kind='finetune',x_percent=x,y_percent=y,tau=tau,times_fs=json.dumps([5*i for i in range(tau+1)]),seed=42,epochs=1000,pretrain_checkpoint_epoch=1000,depends_on=pre,priority='current' if current else 'deferred',status=status,pretraining_protocol=protocol,subset_indices=data['indices'],subset_sha256=data['indices_sha256'],output=output))
    for y in [10,25,50,100]:
        data=md_subset(y)
        if y in [50,100]:
            job=original_case('scratch',y);output=str(Path(job['output'])/job['fractions'][0]);status='running'
        else:output=str(Path(ext['root'])/'lower_y'/f'y{y:03d}'/'scratch'/'training');status='scheduled_after_main_submissions'
        rows.append(dict(experiment_id=f'scratch_y{y:03d}_seed42',kind='scratch',x_percent=0,y_percent=y,tau='',times_fs='[]',seed=42,epochs=1000,pretrain_checkpoint_epoch='',depends_on='',priority='current',status=status,pretraining_protocol='none',subset_indices=data['indices'],subset_sha256=data['indices_sha256'],output=output))
    assert len(rows)==64 and len({r['experiment_id'] for r in rows})==64
    assert sum(r['priority']=='current' for r in rows)==17
    with (PROJECT/'experiment_design.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    summary=dict(seed=42,source_pretraining_epoch=1000,md_epochs=1000,physical_batch=56,
        currently_requested_new_training=dict(pretrain_tau0_x50_x25_x10=3,finetune_tau0_tau2_y100_y50_y25_y10=8,shared_scratch_baselines=4),
        existing_source_pretraining_runs=2,deferred_not_submitted_grid_entries=47,csv_entries_including_deferred=64,
        subset_manifest=str(Path(subsets['root'])/'manifest.json'),all_seed43_experiments_deferred=True)
    (PROJECT/'experiment_design_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
