#!/usr/bin/env python3
"""Send new GPU work to the four registered queues, including pre-start queues."""
import argparse
import datetime as dt
import fcntl
import json
from pathlib import Path
import re
import subprocess
import time
import uuid

PROJECT=Path(__file__).resolve().parents[1]
REGISTRY=PROJECT/'validation/gpu_workspaces_current.json'
MAINTAINED=Path('/mnt/shared-storage-user/zhangyusu/AAA-Basic-Operation-Instruction/gpu-workspace/gpu_workspace.py')


def load():
    return json.loads(REGISTRY.read_text())


def status(record):
    rows=[]
    for entry in record['workspaces']:
        root=Path(entry['session']);row={'slot':entry['slot'],'session':str(root),
              'job_id':entry.get('allocation',{}).get('job_id'),
              'queued_tasks':len(list((root/'queue').glob('*.json')))}
        if (root/'status.json').exists():
            worker=json.loads((root/'status.json').read_text());row.update(worker)
            row['heartbeat_age_seconds']=time.time()-worker['updated_at']
        else:row['state']='worker_not_started'
        rows.append(row)
    return rows


def scheduler_state(job_id, namespace):
    """Query the pinned allocation with supported clients in either container."""
    commands = [
        ['rjob', 'get', job_id, '--namespace='+namespace],
        ['rjob', 'list', '--namespace='+namespace],
        ['/kubebrain/brainctl', 'get', 'rjobs', job_id,
         '--namespace='+namespace, '-o', 'json'],
    ]
    errors = []
    for command in commands:
        try:
            check = subprocess.run(command, capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as exc:
            errors.append(str(exc)); continue
        output = check.stdout + check.stderr
        if check.returncode:
            if any(word in output.lower() for word in ('forbidden', 'unauthorized')):
                raise RuntimeError('Scheduler query permission denied: '+output[-1500:])
            errors.append(output[-1500:]); continue
        if command[0].endswith('brainctl'):
            try:
                value = json.loads(check.stdout)
            except json.JSONDecodeError:
                errors.append('Invalid brainctl JSON'); continue
            if value.get('metadata', {}).get('name') == job_id:
                phase = value.get('status', {}).get('phase')
                if phase:
                    return phase, command
        else:
            match = re.search(r'\brjob\s+'+re.escape(job_id)
                              +r'\s+\(showname=[^\n]*\):\s+([A-Za-z]+)', output)
            if match:
                return match.group(1), command
        errors.append('No exact allocation state in successful client response')
    raise RuntimeError('No scheduler state confirmed for '+job_id+': '+' | '.join(errors))


def enqueue(record,entry,command,cwd,label=None):
    if dt.datetime.now(dt.timezone.utc)>dt.datetime.fromisoformat(record['route_new_jobs_until']):
        raise RuntimeError('The one-week routing interval has ended; review allocations before sending new work')
    root=Path(entry['session']);allocation=json.loads((root/'allocation.json').read_text())
    phase,query=scheduler_state(allocation['job_id'],record['namespace'])
    if phase not in ('Running','Inqueue','Starting','Pending'):
        raise RuntimeError('Allocation is not queued/starting/running: '+phase)
    root.mkdir(parents=True,exist_ok=True)
    (root/'scheduler_check.json').write_text(json.dumps({
        'job_id':allocation['job_id'],'phase':phase,'command':query,
        'checked_at':dt.datetime.now(dt.timezone.utc).isoformat()},indent=2)+'\n')
    with (root/'enqueue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        journal=root/'tasks.jsonl'
        past=[json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
        if label and any(row.get('label')==label for row in past):
            return next(row for row in past if row.get('label')==label)
        current=root/'status.json'
        if current.exists():
            state=json.loads(current.read_text())
            if state['state'] in ('stopped','failed') or time.time()-state['updated_at']>30:
                raise RuntimeError('Worker heartbeat is stale or stopped; inspect it before enqueueing')
            result=subprocess.check_output(['python3',str(MAINTAINED),'run','--root',str(root),
                       '--cwd',str(cwd),'--',*command],text=True)
            task=result.splitlines()[0]
        else:
            # The maintained worker reads precisely this queue format after startup.
            # Its run CLI requires a live heartbeat, so pre-start requests use the
            # same atomic shared queue without inventing a running worker status.
            (root/'queue').mkdir(exist_ok=True)
            task=f'{time.time_ns():020d}-{uuid.uuid4().hex[:8]}'
            path=root/'queue'/f'{task}.json';temp=path.with_suffix('.tmp')
            temp.write_text(json.dumps({'argv':command,'cwd':str(cwd),'submitted_at':time.time()})+'\n');temp.replace(path)
        row={'task_id':task,'label':label,'slot':entry['slot'],'argv':command,'cwd':str(cwd),
             'submitted_at':dt.datetime.now(dt.timezone.utc).isoformat(),
             'log':str(root/'logs'/f'{task}.log'),'result':str(root/'results'/f'{task}.json')}
        with journal.open('a') as stream:stream.write(json.dumps(row)+'\n')
        return row


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    sub.add_parser('status')
    q=sub.add_parser('run');q.add_argument('--slot',type=int,choices=range(1,5))
    q.add_argument('--cwd',type=Path,default=PROJECT);q.add_argument('--label')
    q.add_argument('command',nargs=argparse.REMAINDER)
    q=sub.add_parser('queue-benchmarks');q.add_argument('--source',type=Path,required=True)
    args=p.parse_args();record=load()
    if args.action=='status':print(json.dumps(status(record),indent=2));return
    if args.action=='queue-benchmarks':
        root=Path(record['root'])
        for entry in record['workspaces']:
            slot=entry['slot']
            command=[str(PROJECT/'.venv-gpu/bin/python'),'-u',str(args.source/'scripts/benchmark_quartz_batches.py'),
                     'scan','--plan',str(args.source/'configs/benchmark_quartz_plan.json'),
                     '--slot',str(slot),'--pool-root',str(root),'--output',str(root/f'benchmarks/slot{slot}')]
            print(json.dumps(enqueue(record,entry,command,args.source,'quartz-batch-scan-v1')),flush=True)
    else:
        command=args.command[1:] if args.command[:1]==['--'] else args.command
        if not command:p.error('Provide an executable after --')
        rows=status(record)
        chosen=args.slot or min(rows,key=lambda r:r['queued_tasks']+(r['state']=='task'))['slot']
        entry=next(e for e in record['workspaces'] if e['slot']==chosen)
        print(json.dumps(enqueue(record,entry,command,args.cwd.resolve(),args.label)),flush=True)


if __name__=='__main__':main()
