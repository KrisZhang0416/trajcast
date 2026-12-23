#!/usr/bin/env python3
"""Run a pinned seed42 fine-tune, with epoch-boundary deadline handoff."""
import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback


def atomic_json(path, value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc)


def enqueue_backup(study, study_file, case_id, assessment=False):
    module_path=Path('/mnt/shared-storage-user/zhangyusu/Trajcast-GeoPT/scripts/gpu_workspace_pool.py')
    spec=importlib.util.spec_from_file_location('maintained_workspace_pool',module_path)
    pool=importlib.util.module_from_spec(spec);spec.loader.exec_module(pool)
    registry=json.loads(Path(study['backup_registry']).read_text());entry=registry['workspaces'][0]
    command=[sys.executable,'-u',str(Path(__file__).resolve()),'--study',str(study_file),
             '--case',case_id,'--card','7']
    if assessment:command.append('--assessment-only')
    label=f"{study['study_id']}-{'assessment' if assessment else 'backup-training'}-{case_id}"
    for attempt in range(3):
        try:return pool.enqueue(registry,entry,command,Path(study['project']),label)
        except Exception:
            if attempt==2:raise
            time.sleep(10)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,required=True);p.add_argument('--case',required=True)
    p.add_argument('--card',type=int,required=True);p.add_argument('--assessment-only',action='store_true')
    a=p.parse_args();study=json.loads(a.study.read_text());case=study['cases'][a.case]
    out=Path(case['output']);out.mkdir(parents=True,exist_ok=True)
    with (out/'execution.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        def state(stage,**fields):
            value={'stage':stage,'case':a.case,'card':a.card,'seed':42,'tau':case['tau'],
                   'x_percent':case['x_percent'],'y_percent':case['y_percent'],
                   'updated_at':now().isoformat(),**fields}
            atomic_json(out/'status.json',value)
            with (out/'events.jsonl').open('a') as f:f.write(json.dumps(value)+'\n')
            print(json.dumps(value),flush=True)
        deadline=datetime.fromisoformat(study['primary_deadline'])
        policy=study['deadline_policy'];reserve=policy['reserve_hours']
        def defer(reason):
            state('forwarding_to_card7',reason=reason)
            receipt=enqueue_backup(study,a.study,a.case)
            atomic_json(out/'backup_training_receipt.json',receipt)
            state('queued_on_card7',reason=reason,receipt=receipt)
        def completed():
            f=out/'training/training_complete.json'
            d=json.loads(f.read_text()) if f.exists() else {}
            return d if d.get('completed_epochs')==1000 and d.get('stop_reason')=='max_epochs' else None
        try:
            state('validating_inputs')
            if sha(study['subset_manifest'])!=study['subset_manifest_sha256']:raise ValueError('Subset manifest changed')
            m=case['pretraining_subset'];y=case['quartz_subset']
            if sha(m['indices'])!=m['indices_sha256']:raise ValueError('MP20 subset changed')
            if sha(y['indices'])!=y['indices_sha256'] or sha(y['rms_file'])!=y['rms_sha256']:
                raise ValueError('Quartz subset or RMS changed')
            project=Path(study['project'])
            for rel,digest in json.loads(Path(study['source_manifest']).read_text()).items():
                if sha(project/rel)!=digest:raise ValueError('Frozen code changed: '+rel)
            progress=out/'training/progress.json'
            done_epochs=json.loads(progress.read_text()).get('epoch',0) if progress.exists() else 0
            remaining_hours=case['reference_training_hours']*(1000-done_epochs)/1000
            if not a.assessment_only and a.card<=4:
                budget=remaining_hours*policy['prestart_duration_factor']+reserve
                if now()+timedelta(hours=budget)>deadline:
                    defer('Insufficient time on primary card before Dec25 18:00');return
            checkpoint=Path(case['checkpoint'])
            while not checkpoint.exists():
                if a.assessment_only:raise FileNotFoundError(checkpoint)
                if a.card<=4 and now()+timedelta(hours=remaining_hours*policy['prestart_duration_factor']+reserve)>deadline:
                    defer('Pretraining checkpoint not ready within primary-card time budget');return
                state('waiting_for_pretraining_epoch1000',checkpoint=str(checkpoint))
                time.sleep(30)
            import torch
            digest=sha(checkpoint)
            if case.get('checkpoint_expected_sha256') and digest!=case['checkpoint_expected_sha256']:
                raise ValueError('Pinned pretrained checkpoint hash mismatch')
            ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
            epoch=ck.get('next_epoch',ck.get('stage_epoch_completed'))
            seed=ck.get('seed',ck.get('run_config',{}).get('training',{}).get('seed'))
            times=ck.get('temporal_config',{}).get('times_fs',[0.])
            if epoch!=1000 or seed!=42 or len(times)-1!=case['tau']:
                raise ValueError('Pretraining epoch/seed/tau mismatch')
            subsets=json.loads(Path(study['subset_manifest']).read_text())
            if ck.get('cache_manifest_sha256')!=subsets['mp20']['source_manifest_sha256']:
                raise ValueError('Pretraining used a different cache')
            if case['x_percent']!=100:
                if ck.get('training_subset_sha256',ck.get('train_indices_sha256'))!=m['indices_sha256']:
                    raise ValueError('Pretraining subset hash mismatch')
                if ck.get('training_structures',ck.get('train_structures'))!=m['count']:
                    raise ValueError('Pretraining subset count mismatch')
            reference=json.loads(Path(study['reference_template']).read_text())
            if {str(k):int(v) for k,v in ck['atom_type_mapper'].items()}!=reference['atom_type_mapper']:
                raise ValueError('Element mapping mismatch')
            if ck['model_config']!=reference['model_config']:raise ValueError('Backbone architecture mismatch')
            ref_file=out/'references.json'
            if ref_file.exists() and json.loads(ref_file.read_text())['seeds']['42']['sha256']!=digest:
                raise ValueError('Previously pinned checkpoint has changed')
            reference.update(source_tau=case['tau'],source_epoch=1000)
            reference['seeds']={'42':{'checkpoint':str(checkpoint),'sha256':digest,'epoch':1000,'tau':case['tau'],'times_fs':times}}
            atomic_json(ref_file,reference)
            atomic_json(out/'source_verified.json',{'checkpoint':str(checkpoint),'sha256':digest,'epoch':epoch,
                        'seed':seed,'tau':case['tau'],'x_percent':case['x_percent'],
                        'pretraining_subset_sha256':m['indices_sha256'],'verified_at':now().isoformat()})
            del ck
            if not a.assessment_only and not completed():
                control=Path(case['control']);atomic_json(control,{'max_epochs':1000,'pause_after_epoch':False})
                command=[sys.executable,'-u','-m','trajcast.finetuning.train_paper','--plan',case['plan'],
                         '--config',study['ft_config'],'--mode','finetune','--seed','42',
                         '--fraction',case['fraction'],'--device','cuda','--control-file',str(control),
                         '--output',str(out/'training')]
                latest=out/'training/latest.pt'
                if latest.exists():command+=['--resume',str(latest)]
                state('training',epochs=1000,backbone_lr=.01,md_head_lr=.01,resume=latest.exists())
                requested_pause=False
                with (out/'training.log').open('a') as stream:
                    proc=subprocess.Popen(command,cwd=project,stdout=stream,stderr=subprocess.STDOUT)
                    while True:
                        try:
                            code=proc.wait(timeout=30);break
                        except subprocess.TimeoutExpired:
                            if a.card>4 or requested_pause or not progress.exists():continue
                            d=json.loads(progress.read_text());epoch=d.get('epoch',0)
                            if epoch<5:continue
                            sec=max(d.get('epoch_seconds',0),case['reference_training_hours']*3.6)
                            hours=(1000-epoch)*sec/3600*policy['midrun_factor']+reserve
                            if now()+timedelta(hours=hours)>deadline:
                                atomic_json(control,{'max_epochs':1000,'pause_after_epoch':True})
                                requested_pause=True
                                state('pausing_at_epoch_boundary',completed_epoch=epoch,reason='Deadline forecast exceeded primary budget')
                    if code:raise subprocess.CalledProcessError(code,command)
                if not completed():
                    stop=json.loads((out/'training/training_complete.json').read_text())
                    if requested_pause and stop.get('stop_reason')=='user_requested_pause':
                        defer('Resume remaining epochs on card7 from latest checkpoint');return
                    raise ValueError('Training ended before all 1000 epochs: '+str(stop))
            if not completed():raise ValueError('Assessment requested before training finished')
            cfg=json.loads((out/'training/run_config.json').read_text())
            audit=cfg['audit']
            if audit.get('source_sha256')!=digest or audit.get('source_tau')!=case['tau'] or audit.get('source_epoch')!=1000:
                raise ValueError('Fine-tuning used the wrong pretrained weights')
            if cfg['indices']!=json.loads(Path(y['indices']).read_text()):raise ValueError('Fine-tuning subset mismatch')
            atomic_json(out/'training_verified.json',{'completed_epochs':1000,'source_sha256':digest,'seed':42,
                         'tau':case['tau'],'x_percent':case['x_percent'],'y_percent':case['y_percent'],'verified_at':now().isoformat()})
            if not a.assessment_only:
                receipt=enqueue_backup(study,a.study,a.case,assessment=True)
                atomic_json(out/'assessment_receipt.json',receipt)
                state('training_completed_assessment_queued',completed_epochs=1000,assessment_card=7,receipt=receipt)
                return
            if not (out/'assessment_100ps/assessment_complete.json').exists():
                state('assessment_100ps',replicas=3)
                command=[sys.executable,'-u','-m','trajcast.finetuning.paper_assess','--plan',case['plan'],
                         '--config',study['ft_config'],'--checkpoint',str(out/'training/best.pt'),
                         '--output',str(out/'assessment_100ps'),'--replicas','3','--equilibration-steps','100','--production-steps','3334']
                with (out/'assessment.log').open('a') as stream:
                    subprocess.run(command,cwd=project,stdout=stream,stderr=subprocess.STDOUT,check=True)
            state('completed',completed_epochs=1000,assessment_complete=True)
        except BaseException as exc:
            state('failed',error=repr(exc));traceback.print_exc();raise


if __name__=='__main__':main()
