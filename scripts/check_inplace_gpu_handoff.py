#!/usr/bin/env python3
"""Prove checkpoint-write suspension preserves files and the queue worker PID."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

PROJECT=Path(__file__).resolve().parents[1]
WORKER=Path('/mnt/shared-storage-user/zhangyusu/AAA-Basic-Operation-Instruction/gpu-workspace/gpu_workspace.py')


def main():
    import torch
    from trajcast.pretraining.train import atomic_save
    root=Path(tempfile.mkdtemp(prefix='trajcast-queue-handoff-',dir='/tmp'))
    latest=root/'latest.pt';atomic_save({'epoch':7,'optimizer':{'step':11}},latest)
    barrier=latest.with_suffix('.pt.tmp');barrier.mkdir()
    try:atomic_save({'epoch':8},latest)
    except (RuntimeError,OSError):pass
    else:raise AssertionError('Expected output write barrier to reject saving')
    assert torch.load(latest,weights_only=True)['epoch']==7
    barrier.rmdir();atomic_save({'epoch':8},latest)
    assert torch.load(latest,weights_only=True)['epoch']==8
    # Exercise the maintained queue service without allocating/using a GPU.
    session=root/'session';session.mkdir();(session/'queue').mkdir()
    producer=root/'producer.py'
    producer.write_text("from pathlib import Path\nimport time,sys\np=Path(sys.argv[1])\nfor i in range(200):\n t=p.with_suffix('.tmp');t.write_text(str(i));t.replace(p);time.sleep(.1)\n")
    output=root/'counter.txt'
    first='00000000000000000001-first';second='00000000000000000002-second'
    def queue(task,argv):
        (session/'queue'/f'{task}.json').write_text(json.dumps({'argv':argv,'cwd':str(root),'submitted_at':time.time()}))
    queue(first,[sys.executable,str(producer),str(output)])
    followup=root/'followup.py'
    followup.write_text("from pathlib import Path\nimport sys\np=Path(sys.argv[1]);assert p.exists();p.rmdir();Path(sys.argv[2]).write_text('continued')\n")
    queue(second,[sys.executable,str(followup),str(output.with_suffix('.tmp')),str(root/'continued')])
    log=(root/'worker.log').open('w')
    proc=subprocess.Popen([sys.executable,str(WORKER),'worker','--root',str(session),'--hours','.02','--background','none'],stdout=log,stderr=subprocess.STDOUT)
    try:
        deadline=time.monotonic()+25
        while not output.exists():
            if time.monotonic()>deadline:raise TimeoutError('Fixture producer did not start')
            time.sleep(.05)
        original_pid=json.loads((session/'status.json').read_text())['worker_pid']
        output.with_suffix('.tmp').mkdir()
        while not (session/'results'/f'{second}.json').exists():
            if time.monotonic()>deadline:raise TimeoutError('Queue did not hand off')
            time.sleep(.1)
        assert json.loads((session/'results'/f'{first}.json').read_text())['exit_code']!=0
        assert json.loads((session/'results'/f'{second}.json').read_text())['exit_code']==0
        assert (root/'continued').read_text()=='continued'
        assert proc.poll() is None
        assert json.loads((session/'status.json').read_text())['worker_pid']==original_pid
    finally:
        proc.send_signal(signal.SIGTERM);proc.wait(timeout=15);log.close()
    result={'passed':True,'original_checkpoint_preserved':True,'atomic_save_works_after_barrier_removed':True,
            'same_worker_pid_survives_task_exit_and_runs_next_command':True,'fixture_output':str(root)}
    (PROJECT/'validation/inplace_gpu_handoff_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
