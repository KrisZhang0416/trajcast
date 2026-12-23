#!/usr/bin/env python3
"""Keep one allocation: clean prior task barrier, refine batch, then run1000ep."""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'scripts'))
from refined_batch_policy import choose


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def wait_reports(paths,timeout=2400):
    deadline=time.monotonic()+timeout
    while not all(p.exists() for p in paths):
        if time.monotonic()>deadline:raise TimeoutError('Peer calibration did not finish: '+repr([str(p) for p in paths if not p.exists()]))
        time.sleep(2)
    return [json.loads(p.read_text()) for p in paths]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',type=Path,required=True);p.add_argument('--slot',type=int,required=True)
    args=p.parse_args();study=json.loads(args.study.read_text());root=Path(study['root']);slot=args.slot
    job=next(j for j in study['jobs'] if j['slot']==slot);output=Path(job['output']);output.mkdir(parents=True,exist_ok=True)
    def status(stage,**extra):save(output/'status.json',{'stage':stage,'slot':slot,'seed':job['seed'],'mode':job['mode'],
                         'updated_at':dt.datetime.now(dt.timezone.utc).isoformat(),**extra})
    try:
        # This process only starts after the maintained worker has reaped the old
        # process group. Remove only our own empty checkpoint-write barrier.
        status('checking_same_allocation_handoff')
        barrier=Path(job['old_output'])/'full/latest.pt.tmp'
        old_result=Path(job['old_task']['result'])
        if not old_result.exists():raise RuntimeError('Old queue task exit has not been recorded')
        if json.loads(old_result.read_text())['exit_code']==0:raise RuntimeError('Old task unexpectedly finished normally; review before rescheduling')
        if not barrier.is_dir():raise RuntimeError('Missing owned checkpoint-write barrier')
        barrier.rmdir()
        import torch
        import yaml
        torch.set_num_threads(1)
        previous=Path(job['old_output'])/'full/latest.pt'
        checkpoint=torch.load(previous,map_location='cpu',weights_only=True)
        prior={'checkpoint':str(previous),'completed_epochs':checkpoint['completed_epochs'],
               'steps':checkpoint['step'],'sha256':hashlib.sha256(previous.read_bytes()).hexdigest(),
               'old_task_result':json.loads(old_result.read_text())}
        save(output/'previous_training_preserved.json',prior);del checkpoint
        prop=torch.cuda.get_device_properties(0)
        if str(prop.uuid).removeprefix('GPU-')!=job['expected_gpu_uuid'].removeprefix('GPU-'):
            raise RuntimeError('GPU UUID changed; refusing to claim same allocation')
        status('refining_batch',gpu=prop.name,uuid=str(prop.uuid))
        candidates=[];cal=root/f'calibration/slot{slot}';cal.mkdir(parents=True,exist_ok=True)
        for batch in study['batch_candidates']:
            trials=[]
            for repeat in range(study['repeats']):
                result=cal/f'b{batch}_repeat{repeat}.json'
                cmd=[sys.executable,'-u',str(PROJECT/'scripts/benchmark_quartz_batches.py'),'candidate',
                     '--plan',str(PROJECT/'configs/benchmark_quartz_plan.json'),'--batch-size',str(batch),
                     '--workers','2','--seconds',str(study['seconds_per_trial']),'--output',str(result)]
                cmd+=['--seed',str(job['seed'])]
                with result.with_suffix('.log').open('w') as log:
                    process=subprocess.run(cmd,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT,timeout=900)
                if process.returncode or not result.exists():raise RuntimeError('Batch trial failed: '+str(result))
                trial=json.loads(result.read_text());trials.append(trial)
                if trial['status']!='passed':break
            if all(t['status']=='passed' for t in trials) and len(trials)==study['repeats']:
                peak=max(max(t['peak_reserved_bytes'],max(s['memory_mib']*1024**2 for s in t['utilization_samples'])) for t in trials)
                row={'batch_size':batch,'status':'passed','samples_per_second':statistics.median(t['samples_per_second'] for t in trials),
                     'utilization_mean_pct':statistics.mean(t['utilization_mean_pct'] for t in trials),
                     'peak_gpu_bytes':peak,'trial_samples_per_second':[t['samples_per_second'] for t in trials]}
            else:row={'batch_size':batch,'status':trials[-1]['status']}
            candidates.append(row);save(cal/'progress.json',{'candidates':candidates})
            print(json.dumps(row),flush=True)
            if row['status']=='oom':break
        save(cal/'report.json',{'slot':slot,'gpu':prop.name,'uuid':str(prop.uuid),'total_memory':prop.total_memory,'candidates':candidates})
        status('waiting_peer_calibration')
        reports=wait_reports([root/f'calibration/slot{i}/report.json' for i in range(1,5)])
        with (root/'selection.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            selected=root/'selection.json'
            if not selected.exists():save(selected,choose(reports))
        selection=json.loads(selected.read_text())
        if selection['status']!='selected':raise RuntimeError('No common safe measured batch')
        batch=selection['selection']['batch_size']
        def configuration(batch_size,label):
            options=yaml.safe_load((PROJECT/f'configs/stage_b_{job["mode"]}.yaml').read_text())
            options.update(max_epochs=1000,batch_size=batch_size,validation_batch_size=batch_size,num_workers=2,
                           batch_protocol='measured-throughput-v1',batch_measurement=str(selected))
            path=root/f'configs/{label}_{job["mode"]}.yaml'
            path.parent.mkdir(exist_ok=True)
            # Distinct slots of the same mode may publish identical bytes.
            content=yaml.safe_dump(options,sort_keys=False)
            if not path.exists():
                temp=path.with_name(path.name+f'.slot{slot}.tmp');temp.write_text(content);temp.replace(path)
            elif path.read_text()!=content:raise RuntimeError('Configuration disagrees across workers')
            return path
        def quality(batch_size,label):
            config=configuration(batch_size,label);records=[]
            for fraction in job['fractions']:
                folder=cal/f'{label}_{fraction}'
                status('full_epoch_quality_check',fraction=fraction,batch_size=batch_size)
                cmd=[sys.executable,'-u','-m','trajcast.finetuning.train_paper','--plan',str(PROJECT/'configs/stage_b_plan.json'),
                     '--config',str(config),'--seed',str(job['seed']),'--mode',job['mode'],'--fraction',fraction,
                     '--output',str(folder),'--device','cuda','--epochs','2']
                with (cal/f'{label}_{fraction}.log').open('w') as log:
                    process=subprocess.run(cmd,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT,timeout=1800)
                if process.returncode:return {'passed':False,'fraction':fraction,'exit_code':process.returncode}
                rows=[json.loads(line) for line in (folder/'metrics.jsonl').read_text().splitlines() if 'epoch_seconds' in line]
                if not math.isfinite(rows[-1]['val']['normalized_mse']):return {'passed':False,'fraction':fraction,'reason':'nonfinite_validation'}
                records.append({'fraction':fraction,'epoch_seconds':rows[-1]['epoch_seconds'],'val':rows[-1]['val']})
            return {'passed':True,'batch_size':batch_size,'records':records}
        first=quality(batch,'candidate');save(cal/'quality_candidate.json',first)
        all_quality=wait_reports([root/f'calibration/slot{i}/quality_candidate.json' for i in range(1,5)])
        if not all(q['passed'] for q in all_quality):
            batch=32;fallback=quality(batch,'fallback32');save(cal/'quality_fallback.json',fallback)
            all_quality=wait_reports([root/f'calibration/slot{i}/quality_fallback.json' for i in range(1,5)])
            if not all(q['passed'] for q in all_quality):raise RuntimeError('Fallback batch32 quality failed')
        config=configuration(batch,'formal')
        # Publish defaults only after all8 full/half real-epoch checks pass.
        with (root/'selection.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            adopted=root/'adopted_batch.json'
            if not adopted.exists():
                for mode in ('scratch','finetune'):
                    opts=yaml.safe_load((PROJECT/f'configs/stage_b_{mode}.yaml').read_text())
                    opts.update(max_epochs=1000,batch_size=batch,validation_batch_size=batch,num_workers=2,
                                batch_protocol='measured-throughput-v1',batch_measurement=str(selected))
                    (root/f'configs/formal_{mode}.yaml').write_text(yaml.safe_dump(opts,sort_keys=False))
                choice=next((c for c in selection['candidates'] if c['batch_size']==batch),
                            {'batch_size':batch,'num_workers':2,'fallback_quality_verified':True})
                value={'status':'ready','selection':choice,'batch_size':batch,'quality_passed_all_four_cards':True,
                       'calibration_weights_discarded':True,'source_pretraining_epoch':1000,'source_tau':0,
                       'root':str(root),'created_at':dt.datetime.now(dt.timezone.utc).isoformat()}
                save(adopted,value)
                save(Path(study['project'])/'validation/quartz_batch_default.json',{
                    'status':'ready','study_root':str(root),'batch_protocol':'measured-throughput-v1',
                    'selection':choice,'max_epochs':1000,'live_epoch_limit_change_applied':True,
                    'configs':{'quartz_paper':str(root/'configs/formal_scratch.yaml'),
                               'quartz_low_lr':str(root/'configs/formal_finetune.yaml')},'evidence':str(adopted)})
        save(output/'selected_configuration.json',{'batch_size':batch,'config':str(config),'epochs':1000,
             'fresh_initialization':True,'previous_checkpoint_preserved':prior,
             'reason':'All formal conditions use one fixed measured batch from epoch1; calibration weights are discarded.'})
        control=root/f'controls/slot{slot}.json';save(control,{'max_epochs':1000,'pause_after_epoch':False})
        train=[sys.executable,'-u','-m','trajcast.finetuning.train_paper','--plan',str(PROJECT/'configs/stage_b_plan.json'),
               '--config',str(config),'--seed',str(job['seed']),'--mode',job['mode'],'--device','cuda','--control-file',str(control)]
        for fraction in job['fractions']:
            status('training',fraction=fraction,batch_size=batch,epochs=1000,control_file=str(control))
            folder=output/fraction
            with (output/f'{fraction}.log').open('w') as log:
                subprocess.run(train+['--fraction',fraction,'--output',str(folder)],cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT,check=True)
            done=json.loads((folder/'training_complete.json').read_text())
            if done['stop_reason']=='user_requested_pause':status('paused_at_epoch_boundary',fraction=fraction,epoch=done['completed_epochs']);return
            cap=json.loads(control.read_text())['max_epochs']
            if done['completed_epochs']!=cap:raise RuntimeError('Requested epoch budget not completed')
        for fraction in job['fractions']:
            status('assessment_100ps',fraction=fraction,batch_size=batch)
            with (output/f'assessment_{fraction}.log').open('w') as log:
                subprocess.run([sys.executable,'-u','-m','trajcast.finetuning.paper_assess',
                  '--plan',str(PROJECT/'configs/stage_b_plan.json'),'--config',str(config),
                  '--checkpoint',str(output/fraction/'best.pt'),'--output',str(output/f'assessment_{fraction}_100ps'),
                  '--replicas','3','--equilibration-steps','100','--production-steps','3334'],cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT,check=True)
        status('completed_training_and_100ps_assessment',batch_size=batch)
    except BaseException as exc:
        status('failed',error=repr(exc));raise


if __name__=='__main__':main()
