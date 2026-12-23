#!/usr/bin/env python3
"""Explicit print/predict/submit wrapper. Run after official ssh-init."""

import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["print", "predict", "submit"], default="print")
    p.add_argument("--name", required=True)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--project", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--resume-sha256")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--save-epochs", type=int, nargs="+")
    p.add_argument("--worker-script", choices=['gpu_pretrain_worker.py','gpu_temporal_worker.py','gpu_temporal_scratch_worker.py','gpu_quartz_worker.py','gpu_quartz_paper_worker.py','gpu_quartz_low_lr_worker.py','gpu_tau2_workspace_worker.py'], default='gpu_pretrain_worker.py')
    p.add_argument("--wait-for-checkpoint", action='store_true')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    python = "/mnt/shared-storage-user/zhangyusu/Trajcast-GeoPT/.venv-gpu/bin/python"
    base = [
        "rjob",
        "submit",
        f"--name={a.name}",
        "--namespace=ailab-ai4chem",
        "--charged-group=ai4chem_gpu_pool",
        "--priority=9",
        "--replicas=1",
        "--gpu=1",
        "--cpu=8",
        "--memory=64000",
        "--private-machine=group",
        "--preemptible=no",
        "--image=registry.h.pjlab.org.cn/ailab-omnimat/chenshuizhou-workspace:20250917184047",
        "--mount=gpfs://gpfs1/zhangyusu:/mnt/shared-storage-user/zhangyusu",
        "--mount=gpfs://gpfs2/ailab-omnimat-shared:/mnt/shared-storage-gpfs2/ailab-omnimat-shared",
    ]
    worker = [
        python,
        "-u",
        str(a.project / "scripts" / a.worker_script),
        "--project",
        str(a.project),
        "--output",
        str(a.output),
        "--seed",
        str(a.seed),
        "--epochs",
        str(a.epochs),
    ]
    if a.resume:
        if a.resume.exists():
            digest = hashlib.sha256(a.resume.read_bytes()).hexdigest()
            if a.resume_sha256 is not None and digest != a.resume_sha256:
                raise ValueError("Checkpoint hash mismatch before submission")
            if a.wait_for_checkpoint and a.resume_sha256 is None:
                a.resume_sha256 = digest
            if not a.wait_for_checkpoint and a.resume_sha256 is None:
                raise ValueError('Checkpoint hash must be recorded before immediate initialization')
        elif not a.wait_for_checkpoint:
            raise FileNotFoundError(a.resume)
        worker += ["--resume", str(a.resume)]
        if a.resume_sha256:
            worker += ['--resume-sha256', a.resume_sha256]
    if a.save_epochs:
        worker += ["--save-epochs", *map(str, a.save_epochs)]
    command = f'exec {shlex.join(worker)} > >(tee -a {shlex.quote(str(a.output/"run.log"))}) 2>&1'
    actual = base + ["--", "bash", "-c", command]
    (a.output / "command.json").write_text(json.dumps(actual, indent=2) + "\n")
    if a.mode == "print":
        print(shlex.join(actual))
        return
    if a.mode == "predict":
        result = subprocess.run(
            base + ["--predict-only=True", "--", "bash", "-c", "true"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        (a.output / "prediction.log").write_text(result.stdout)
        print(result.stdout)
        result.check_returncode()
        return
    if (a.output / "submission-attempted").exists():
        raise RuntimeError(
            "Submission already attempted; inspect scheduler before retrying"
        )
    listing = subprocess.run(
        ["rjob", "list", "--namespace=ailab-ai4chem"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ).stdout
    (a.output / "jobs_before_submit.log").write_text(listing)
    if a.name in listing:
        raise RuntimeError("Matching job already exists")
    if not re.search(r"rjob [\w.-]+ \(showname=", listing):
        independent = subprocess.check_output(
            ["/kubebrain/brainctl", "get", "rjobs", "--namespace=ailab-ai4chem"],
            text=True,
            stderr=subprocess.STDOUT,
        )
        (a.output / "brainctl_before_submit.log").write_text(independent)
        if (
            not re.search(r"^NAME\s|No resources found", independent, re.M)
            or a.name in independent
        ):
            raise RuntimeError("Duplicate check inconclusive")
    (a.output / "submission-attempted").mkdir()
    result = subprocess.run(
        actual, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    (a.output / "submission.log").write_text(result.stdout)
    print(result.stdout, flush=True)
    result.check_returncode()
    ids = re.findall(r"created rjob_name:\s*([a-z0-9][a-z0-9.-]*)", result.stdout)
    if not ids:
        raise RuntimeError(
            "No confirmed metadata Job ID; query scheduler before retrying"
        )
    record = {
        "job_id": ids[-1],
        "display_name": a.name,
        "namespace": "ailab-ai4chem",
        "charged_group": "ai4chem_gpu_pool",
        "gpu": 1,
        "cpu": 8,
        "memory_mib": 64000,
        "priority": 9,
        "seed": a.seed,
        "submitted_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "output": str(a.output),
        "command": actual,
        "source_sha256": {
            str(f.relative_to(a.project)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in a.project.rglob("*.py")
        },
    }
    record.update(
        {
            "resume_checkpoint": str(a.resume) if a.resume else None,
            "resume_sha256": a.resume_sha256,
            "target_epochs": a.epochs,
            "save_epochs": a.save_epochs,
            "worker_script": a.worker_script,
            "wait_for_checkpoint": a.wait_for_checkpoint,
            "checkpoint_verification": ('not applicable: random initialization' if not a.resume else
                                        'pin hash and reverify on worker when available' if a.wait_for_checkpoint else 'verified before submission'),
            "initialization_mode": 'checkpoint' if a.resume else 'random',
        }
    )
    if a.worker_script == 'gpu_quartz_worker.py':
        plan = json.loads((a.project/'configs/quartz_study.json').read_text())
        registry = json.loads(Path(plan['reference']).read_text())
        record.pop('target_epochs')
        record.update({'optimizer_steps_per_case':a.epochs,
                       'cases':plan['four_cases'],
                       'initialization_mode':'paired_random_and_epoch500_backbone',
                       'checkpoint_verification':'SHA256 verified on worker and at every fine-tuning initialization',
                       'pretrained_reference':registry['seeds'][str(a.seed)],
                       'study':plan})
    if a.worker_script == 'gpu_quartz_paper_worker.py':
        plan=json.loads((a.project/'configs/quartz_paper_study.json').read_text())
        registry=json.loads(Path(plan['reference']).read_text())
        record.update({'epochs_per_case':a.epochs,'early_stopping':False,'cases':plan['cases'],
                       'initialization_mode':'paired_random_and_epoch500_backbone',
                       'checkpoint_verification':'SHA256 verified on worker and at each fine-tuning initialization',
                       'pretrained_reference':registry['seeds'][str(a.seed)],'study':plan})
    if a.worker_script == 'gpu_quartz_low_lr_worker.py':
        plan=json.loads((a.project/'configs/quartz_low_lr_study.json').read_text())
        registry=json.loads(Path(plan['reference']).read_text())
        record.update({'epochs_per_case':1500,'early_stopping':False,'seeds':plan['seeds'],
                       'cases':plan['training_order'],'initialization_mode':'epoch500_backbone_finetuning',
                       'learning_rates':plan['learning_rates'],'minimum_learning_rates':plan['minimum_learning_rates'],
                       'checkpoint_verification':'SHA256 verified before launch and per fine-tuning initialization',
                       'pretrained_references':registry['seeds'],'study':plan})
    if a.worker_script == 'gpu_tau2_workspace_worker.py':
        record.update(initialization_mode='persistent_workspace_then_pinned_tau2_epoch1000_transfer',
                      worker_implementation='maintained gpu_workspace.py plus CPU-only checkpoint dispatcher',
                      early_stopping=False,source_epoch=1000,source_tau=2)
    (a.output / "allocation.json").write_text(json.dumps(record, indent=2) + "\n")
    (a.output / "job-id.txt").write_text(ids[-1] + "\n")


if __name__ == "__main__":
    main()
