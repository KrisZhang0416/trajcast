#!/usr/bin/env python3
"""Measure real float64 TrajCast forward/backward/Adam throughput, on one worker GPU.

Each configuration runs in a fresh subprocess. Only timed training samples feed
the utilization summary; the workspace background process has already exited.
"""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from quartz_batch_policy import select_common


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def candidate(args):
    import torch
    import yaml
    from trajcast.finetuning.data import MDPairs
    from trajcast.finetuning.train import batches,construct_model
    from trajcast.finetuning.train_paper import make_optimizer
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.cuda.set_device(0)
    prop=torch.cuda.get_device_properties(0)
    uuid=str(prop.uuid).removeprefix('GPU-')
    plan=json.loads(args.plan.read_text());registry=json.loads(Path(plan['reference']).read_text())
    options=yaml.safe_load((PROJECT/'configs/quartz_paper.yaml').read_text())
    data=MDPairs(plan['cache'],'train')
    config=dict(registry['model_config']);config['precision']=64
    rms=torch.tensor(json.loads((Path(plan['cache'])/'rms_full.json').read_text()))
    seed=getattr(args,'seed',43)
    model,audit=construct_model(config,rms,seed,'finetune',registry['seeds'][str(seed)],registry['atom_type_mapper'])
    model=model.cuda().train();optimizer,_,_=make_optimizer(model,options,'finetune')
    loader,sampler=batches(data,args.batch_size,seed,args.workers,True)
    iterator=iter(loader);epoch=0;record={'batch_size':args.batch_size,'workers':args.workers}
    def step():
        nonlocal iterator,epoch
        try:item=next(iterator)
        except StopIteration:
            epoch+=1;sampler.set_epoch(epoch);iterator=iter(loader);item=next(iterator)
        item=item.cuda();target=torch.cat((item.displacements,item.update_velocities),-1)/model.rms_targets.repeat_interleave(3)
        optimizer.zero_grad(set_to_none=True)
        loss=(model(item).target-target).square().mean()
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
        optimizer.step()
        return len(item.frame_id),float(loss.detach()),float(norm)
    try:
        for _ in range(5):step()
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        samples=[];errors=[];stop=threading.Event()
        def monitor():
            while not stop.is_set():
                try:
                    output=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,utilization.gpu,memory.used',
                        '--format=csv,noheader,nounits'],text=True,timeout=5)
                    for line in output.splitlines():
                        identity,util,memory=[x.strip() for x in line.split(',')]
                        if identity.removeprefix('GPU-')==uuid:
                            samples.append({'timestamp':time.time(),'utilization_pct':float(util),'memory_mib':float(memory)})
                except Exception as exc:errors.append(str(exc))
                stop.wait(.5)
        monitor_thread=threading.Thread(target=monitor,daemon=True);monitor_thread.start()
        started=time.perf_counter();updates=total=0;losses=[]
        try:
            while time.perf_counter()-started<args.seconds or updates<10:
                n,loss,norm=step();total+=n;updates+=1;losses.append(loss)
            torch.cuda.synchronize();elapsed=time.perf_counter()-started
        finally:
            stop.set();monitor_thread.join(timeout=6)
        if not samples:raise RuntimeError('No matching GPU utilization samples; cannot qualify configuration: '+repr(errors[:2]))
        record.update(status='passed',updates=updates,samples=total,elapsed_seconds=elapsed,
                      samples_per_second=total/elapsed,seconds_per_update=elapsed/updates,
                      utilization_mean_pct=statistics.mean(s['utilization_pct'] for s in samples),
                      utilization_min_pct=min(s['utilization_pct'] for s in samples),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                      utilization_samples=samples,loss_first=losses[0],loss_last=losses[-1],
                      finite_gradients=True,source_checkpoint_sha256=audit['source_sha256'])
    except torch.OutOfMemoryError as exc:
        record.update(status='oom',error=str(exc)[:500])
    except FloatingPointError as exc:
        record.update(status='nonfinite',error=str(exc)[:500])
    save(args.output,record)


def aggregate(root):
    reports=[]
    for slot in range(1,5):
        path=root/f'benchmarks/slot{slot}/report.json'
        if path.exists():reports.append(json.loads(path.read_text()))
    result=select_common(reports)
    result['checked_at']=dt.datetime.now(dt.timezone.utc).isoformat()
    save(root/'benchmarks/recommendation.json',result)
    if result['status']=='selected':
        import yaml
        choice=result['selection'];out=root/'benchmarks/selected_configs'
        for name in ('quartz_paper','quartz_low_lr'):
            opts=yaml.safe_load((PROJECT/f'configs/{name}.yaml').read_text())
            opts.update(batch_size=choice['batch_size'],validation_batch_size=choice['batch_size'],
                        num_workers=choice['num_workers'],batch_protocol='measured-throughput-v1',
                        batch_measurement=str(root/'benchmarks/recommendation.json'))
            out.mkdir(exist_ok=True);(out/f'{name}.yaml').write_text(yaml.safe_dump(opts,sort_keys=False))
        # Queue the numerical smoke on slot1 using the maintained worker schema.
        # We already hold the pool's aggregation lock; do this exactly once.
        marker=root/'benchmarks/smoke_queued.json'
        if not marker.exists():
            import uuid
            registry=json.loads((PROJECT/'validation/gpu_workspaces_current.json').read_text())
            session=Path(registry['workspaces'][0]['session']);queue=session/'queue';queue.mkdir(exist_ok=True)
            task=f'{time.time_ns():020d}-{uuid.uuid4().hex[:8]}'
            command=[sys.executable,'-u',str(PROJECT/'scripts/check_selected_batch_gpu.py'),'--pool-root',str(root)]
            save(queue/f'{task}.json',{'argv':command,'cwd':str(PROJECT),'submitted_at':time.time()})
            save(marker,{'task_id':task,'slot':1,'result':str(session/'results'/f'{task}.json')})
    return result


def scan(args):
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    prop=torch.cuda.get_device_properties(0)
    args.output.mkdir(parents=True,exist_ok=True)
    report={'slot':args.slot,'complete':False,'device':{'name':prop.name,'uuid':str(prop.uuid),
            'total_memory':prop.total_memory,'torch':str(torch.__version__)},
            'precision':64,'optimizer':'Adam+AMSGrad','learning_rate':.01,'candidates':[],
            'timed_seconds_per_configuration':args.seconds,'plan_sha256':hashlib.sha256(args.plan.read_bytes()).hexdigest(),
            'source_sha256':{str(p.relative_to(PROJECT)):hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in [Path(__file__),PROJECT/'trajcast/finetuning/train_paper.py',PROJECT/'scripts/quartz_batch_policy.py']}}
    for workers in (2,4):
        for batch in (2,4,8,16,32,64,128,256,512):
            path=args.output/f'b{batch}_w{workers}.json'
            if not path.exists():
                command=[sys.executable,'-u',str(Path(__file__)),'candidate','--plan',str(args.plan),
                    '--batch-size',str(batch),'--workers',str(workers),'--seconds',str(args.seconds),'--output',str(path)]
                with path.with_suffix('.log').open('w') as log:
                    process=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=1800)
                if process.returncode or not path.exists():
                    save(path,{'batch_size':batch,'workers':workers,'status':'failed','exit_code':process.returncode,
                               'log':str(path.with_suffix('.log'))})
            row=json.loads(path.read_text());report['candidates'].append(row)
            save(args.output/'progress.json',report)
            print(json.dumps({k:v for k,v in row.items() if k!='utilization_samples'}),flush=True)
            if row['status']=='oom':break
            if row['status']=='failed':raise RuntimeError('Benchmark configuration failed: '+str(path))
    report['complete']=True;report['finished_at']=dt.datetime.now(dt.timezone.utc).isoformat()
    save(args.output/'report.json',report)
    # Serialize report selection/config publication across the four workers.
    import fcntl
    with (args.pool_root/'benchmarks/aggregation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        print(json.dumps(aggregate(args.pool_root)),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    for action in ('scan','candidate'):
        q=sub.add_parser(action);q.add_argument('--plan',type=Path,required=True)
        q.add_argument('--output',type=Path,required=True);q.add_argument('--seconds',type=float,default=30.)
        if action=='candidate':
            q.add_argument('--batch-size',type=int,required=True);q.add_argument('--workers',type=int,required=True)
            q.add_argument('--seed',type=int,default=43)
        else:
            q.add_argument('--slot',type=int,required=True);q.add_argument('--pool-root',type=Path,required=True)
    args=p.parse_args()
    if args.action=='candidate':candidate(args)
    else:scan(args)


if __name__=='__main__':
    main()
