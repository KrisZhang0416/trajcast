#!/usr/bin/env python3
"""Run CUDA pilot then MP-20 pre-training, with shared logs and status."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--resume-sha256")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--save-epochs", type=int, nargs="+")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)

    def status(stage, **details):
        value = {
            "stage": stage,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **details,
        }
        temp = a.output / "status.tmp"
        temp.write_text(json.dumps(value, indent=2) + "\n")
        temp.replace(a.output / "status.json")
        print(json.dumps(value), flush=True)

    try:
        import torch
        import yaml

        if not torch.cuda.is_available():
            raise RuntimeError("Allocated worker has no usable CUDA device")
        status(
            "cuda_ready",
            torch=torch.__version__,
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(0),
            seed=a.seed,
        )
        subprocess.run(["nvidia-smi"], check=True)
        os.chdir(a.project)

        def train(config, output, extra=()):
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "trajcast.pretraining.train",
                    "--config",
                    str(config),
                    "--output",
                    str(output),
                    "--device",
                    "cuda",
                    *extra,
                ],
                check=True,
            )

        if a.resume:
            digest = hashlib.sha256(a.resume.read_bytes()).hexdigest()
            if digest != a.resume_sha256:
                raise ValueError(
                    "Resume checkpoint SHA-256 differs from submission record"
                )
            config = yaml.safe_load(
                (a.resume.parent / "resolved_config.yaml").read_text()
            )
            if config["training"]["seed"] != a.seed:
                raise ValueError("Resume seed mismatch")
            config["training"]["epochs"] = a.epochs
            path = a.output / "pretrain.yaml"
            path.write_text(yaml.safe_dump(config))
            extra = ["--resume", str(a.resume), "--epochs", str(a.epochs)]
            if a.save_epochs:
                extra += ["--save-epochs", *map(str, a.save_epochs)]
            status(
                "full_pretraining",
                resume=str(a.resume),
                resume_sha256=digest,
                target_epochs=a.epochs,
                save_epochs=a.save_epochs,
            )
            train(path, a.output / "pretraining", extra)
            status(
                "succeeded",
                checkpoint=str(a.output / f"pretraining/epoch{a.epochs:04d}.pt"),
            )
            return
        pilot = yaml.safe_load(
            (a.project / "configs/pretrain_mp20_smoke.yaml").read_text()
        )
        pilot["training"]["seed"] = a.seed
        pilot_path = a.output / "pilot.yaml"
        pilot_path.write_text(yaml.safe_dump(pilot))
        status("gpu_pilot")
        train(
            pilot_path,
            a.output / "pilot",
            [
                "--max-train-structures",
                "8",
                "--max-val-structures",
                "4",
                "--max-batches",
                "4",
            ],
        )
        config = yaml.safe_load((a.project / "configs/pretrain_mp20.yaml").read_text())
        config["training"]["seed"] = a.seed
        cache = Path(config["data"]["cache_dir"]) / "manifest.json"
        status("waiting_for_full_static_cache", cache=str(cache))
        deadline = time.monotonic() + 7200
        while True:
            try:
                meta = json.loads(cache.read_text())
                if "preprocessing_seconds" in meta and "val" in meta["splits"]:
                    break
            except (FileNotFoundError, json.JSONDecodeError):
                pass
            if time.monotonic() > deadline:
                raise TimeoutError("Full geometry cache not ready after two hours")
            time.sleep(15)
        path = a.output / "pretrain.yaml"
        path.write_text(yaml.safe_dump(config))
        status(
            "full_pretraining",
            train_structures=len(meta["splits"]["train"]["records"]),
            val_structures=len(meta["splits"]["val"]["records"]),
        )
        train(path, a.output / "pretraining")
        status("succeeded", checkpoint=str(a.output / "pretraining/best.pt"))
    except BaseException as exc:
        status("failed", error=repr(exc))
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
