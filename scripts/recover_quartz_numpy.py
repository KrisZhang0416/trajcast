#!/usr/bin/env python3
"""Replace terminal failed jobs using new immutable snapshots and output roots."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['prepare','print','submit'],default='prepare')
    args=parser.parse_args();project=Path(__file__).resolve().parents[1];validation=project/'validation'
    registry_path=validation/'quartz_numpy_recovery.json'
    if args.mode=='prepare':
        if registry_path.exists():raise FileExistsError('Recovery already prepared; inspect its job records')
        original=json.loads((validation/'all_training_latest.json').read_text())
        status=json.loads((validation/'all_training_scheduler_latest.json').read_text())
        scheduler={r['job_id']:r['status'] for r in status['jobs']}
        checkroot=Path(original['downstream'][1]['root'])/'recovery_checks'
        for kind in ['cpu','gpu_environment']:
            check=json.loads((checkroot/kind/'checks_passed.json').read_text())
            if not check['passed'] or len(check['real_control_data'])!=3:raise ValueError('Compatibility checks incomplete')
        stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S')
        recovery={'prepared_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  'reason':'NumPy2.4 removed np.trapz during official-control VDOS postprocessing',
                  'compatibility_checks':str(checkroot),'jobs':[],'studies':{}}
        new_paper_root=None
        for kind,plan_name,prefix,config_name,reference_name,worker in [
            ('paper1500','quartz_paper_plan.json','paper-protocol-repair-','quartz_paper_study.json','quartz_paper_references.json','gpu_quartz_paper_worker.py'),
            ('lowlr1500','quartz_low_lr_plan.json','low-lr-repair-','quartz_low_lr_study.json','quartz_low_lr_references.json','gpu_quartz_low_lr_worker.py')]:
            plan=json.loads((validation/plan_name).read_text());oldroot=Path(plan['root']);oldsource=oldroot/'source'
            study=next(s for s in original['downstream'] if s['kind']==kind)
            for job in study['jobs']:
                if '): Failed' not in scheduler.get(job['job-id.txt'],''):raise ValueError('Original job is not terminal Failed')
            hashes=json.loads((oldroot/'source_hashes.json').read_text())
            for name,digest in hashes.items():
                if hashlib.sha256((oldsource/name).read_bytes()).hexdigest()!=digest:raise ValueError('Old snapshot changed '+name)
            root=oldroot.parent/(prefix+stamp);root.mkdir();source=root/'source'
            shutil.copytree(oldsource,source,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
            module=source/'trajcast/finetuning/paper_assess.py';code=module.read_text()
            old="power=sum_power/max(windows,1);integral=np.trapz(power,frequency)"
            new="power=sum_power/max(windows,1);integral=np.sum(.5*(power[1:]+power[:-1])*np.diff(frequency))"
            if code.count(old)!=1:raise ValueError('Unexpected spectrum implementation')
            module.write_text(code.replace(old,new))
            old_plan=json.loads((oldsource/'configs'/config_name).read_text())
            new_plan={**old_plan,'root':str(root),'snapshot':str(source),
                      'reference':str(source/'configs'/reference_name),
                      'replaces_study':str(oldroot),'repair':'NumPy-compatible trapezoidal integration only'}
            if kind=='paper1500':new_paper_root=str(root)
            else:new_plan['baseline_reference_study']=new_paper_root
            (source/'configs'/config_name).write_text(json.dumps(new_plan,indent=2)+'\n')
            (root/'plan.json').write_text(json.dumps(new_plan,indent=2)+'\n')
            shutil.copytree(oldroot/'cpu_checks',root/'cpu_checks',ignore=shutil.ignore_patterns('*.pt','*.npy','*.npz'))
            shutil.copytree(checkroot,root/'numpy_compatibility_checks',ignore=shutil.ignore_patterns('*.npz'))
            source_hashes={str(path.relative_to(source)):hashlib.sha256(path.read_bytes()).hexdigest() for path in source.rglob('*') if path.is_file()}
            (root/'source_hashes.json').write_text(json.dumps(source_hashes,indent=2)+'\n')
            recovery['studies'][kind]={'old_root':str(oldroot),'new_root':str(root),'source':str(source),'plan_name':plan_name}
            for job in study['jobs']:
                seed=int(Path(job['dir']).name.removeprefix('seed')) if kind=='paper1500' else 43
                output=root/f'seed{seed}' if kind=='paper1500' else root/'gpu_job'
                name=(f'trajcast-quartz1500-r-s{seed}-' if kind=='paper1500' else 'trajcast-quartz-lowlr-r-')+stamp.replace('-','')
                recovery['jobs'].append({'kind':kind,'seed':seed,'name':name,'output':str(output),
                    'source':str(source),'worker':worker,'replaces_job_id':job['job-id.txt']})
        registry_path.write_text(json.dumps(recovery,indent=2)+'\n');print(json.dumps(recovery,indent=2));return
    recovery=json.loads(registry_path.read_text())
    for job in recovery['jobs']:
        command=[sys.executable,str(Path(job['source'])/'scripts/submit_gpu_pretraining.py'),
                 '--name',job['name'],'--seed',str(job['seed']),'--project',job['source'],
                 '--output',job['output'],'--worker-script',job['worker'],'--epochs','1500']
        allocation=Path(job['output'])/'allocation.json'
        if args.mode=='submit' and allocation.exists():
            job['allocation']=json.loads(allocation.read_text());continue
        if args.mode=='submit':subprocess.run(command+['--mode','predict'],check=True)
        subprocess.run(command+['--mode',args.mode],check=True)
        if allocation.exists():job['allocation']=json.loads(allocation.read_text())
        registry_path.write_text(json.dumps(recovery,indent=2)+'\n')
    if args.mode=='submit':
        for kind,study in recovery['studies'].items():
            oldplan=validation/study['plan_name'];shutil.copy2(oldplan,oldplan.with_name(oldplan.stem+'_before_numpy_repair.json'))
            root=Path(study['new_root']);plan=json.loads((root/'plan.json').read_text());oldplan.write_text(json.dumps(plan,indent=2)+'\n')
            jobs=[job['allocation'] for job in recovery['jobs'] if job['kind']==kind]
            if kind=='paper1500':
                current={'study_root':str(root),'source':study['source'],'epochs_per_case':1500,'early_stopping':False,
                    'cases':plan['cases'],'jobs':jobs,'mode':'submit','replaces_study':study['old_root']}
                filename='quartz_paper_gpu_current.json'
            else:
                current={'study_root':str(root),'source':study['source'],'gpu_jobs':1,'training_order':plan['training_order'],
                         'job':jobs[0],'mode':'submit','replaces_study':study['old_root']}
                filename='quartz_low_lr_gpu_current.json'
            (validation/filename).write_text(json.dumps(current,indent=2)+'\n');(root/'study.json').write_text(json.dumps(current,indent=2)+'\n')
        recovery['submitted_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        registry_path.write_text(json.dumps(recovery,indent=2)+'\n')
    print(json.dumps({k:[{'name':job['name'],'job_id':job.get('allocation',{}).get('job_id')} for job in recovery['jobs'] if job['kind']==k] for k in recovery['studies']},indent=2))


if __name__=='__main__':main()
