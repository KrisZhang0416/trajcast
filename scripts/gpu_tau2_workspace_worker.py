#!/usr/bin/env python3
"""Maintained GPU queue worker plus a CPU-only checkpoint-ready dispatcher."""
import argparse
import datetime as dt
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import threading
import time
import uuid

MAINTAINED=Path('/mnt/shared-storage-user/zhangyusu/AAA-Basic-Operation-Instruction/gpu-workspace/gpu_workspace.py')


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def prepare_reference(study):
    root=Path(study['root']);checkpoint=Path(study['tau2_checkpoint'])
    if not checkpoint.exists():return False
    import torch
    data=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if data.get('stage_epoch_completed')!=1000 or data.get('seed')!=42:
        raise ValueError('Awaited checkpoint is not seed42epoch1000')
    times=data.get('temporal_config',{}).get('times_fs')
    if times!=[0.,5.,10.]:raise ValueError('Unexpected temporal supervision times')
    refs=json.loads(Path(study['reference_template']).read_text())
    refs.update(source_epoch=1000,source_tau=2,model_config=data['model_config'],atom_type_mapper=data['atom_type_mapper'])
    refs['seeds']={'42':{'checkpoint':str(checkpoint),'sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                         'epoch':1000,'tau':2,'times_fs':times}}
    # Serialize publication; multiple workspace dispatchers can become ready together.
    with (root/'reference.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);path=root/'references_tau2.json'
        if path.exists():
            if json.loads(path.read_text())['seeds']!=refs['seeds']:raise ValueError('Pinned checkpoint changed')
        else:save(path,refs)
    return True


def dispatch(args,stop):
    session=args.output;spec=json.loads((session/'dispatch_spec.json').read_text());study_path=Path(spec['study'])
    study=json.loads(study_path.read_text());slot=spec['slot'];state_path=session/'dispatcher.json'
    marker=session/'tau2_task_queued.json'
    try:
        while not stop.is_set() and not marker.exists():
            adopted=Path(study['tau0_adopted_batch'])
            if not adopted.exists():save(state_path,{'stage':'waiting_measured_batch','updated_at':time.time()});stop.wait(10);continue
            job=next(j for j in study['jobs'] if j['slot']==slot)
            if job['role']!='mp20_subsets' and not prepare_reference(study):
                save(state_path,{'stage':'waiting_tau2_epoch1000','checkpoint':study['tau2_checkpoint'],'updated_at':time.time()});stop.wait(10);continue
            status_path=session/'status.json'
            if not status_path.exists():stop.wait(1);continue
            worker=json.loads(status_path.read_text())
            if worker['state'] in ('stopped','failed'):return
            queue=session/'queue';queue.mkdir(exist_ok=True)
            task=f'{time.time_ns():020d}-{uuid.uuid4().hex[:8]}'
            script={'tau2_finetune':'gpu_tau2_finetune.py','mp20_subsets':'gpu_mp20_subset_worker.py','lower_y':'gpu_lower_y_worker.py'}[job['role']]
            command=[sys.executable,'-u',str(args.project/'scripts'/script),'--study',str(study_path),'--slot',str(slot)]
            save(queue/f'{task}.json',{'argv':command,'cwd':str(args.project),'submitted_at':time.time()})
            row={'task_id':task,'slot':slot,'argv':command,'result':str(session/'results'/f'{task}.json'),
                 'log':str(session/'logs'/f'{task}.log'),'source_epoch':1000,'source_tau':2,'seed':42,'role':job['role']}
            save(marker,row);save(state_path,{'stage':'queued_on_existing_allocation',**row,'updated_at':time.time()})
            return
    except BaseException as exc:
        save(state_path,{'stage':'failed','error':repr(exc),'updated_at':time.time()})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=42);p.add_argument('--epochs',type=int,default=1000)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if args.seed!=42 or args.epochs!=1000:raise ValueError('Only requested seed42/1000ep is supported')
    stop=threading.Event();thread=threading.Thread(target=dispatch,args=(args,stop),daemon=True);thread.start()
    spec=importlib.util.spec_from_file_location('maintained_gpu_workspace',MAINTAINED)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    worker_args=argparse.Namespace(root=args.output,hours=None,background='benchmark',background_script=None,matrix_size=4096)
    try:module.worker(worker_args)
    finally:stop.set();thread.join(timeout=2)


if __name__=='__main__':main()
