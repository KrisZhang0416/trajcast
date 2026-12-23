"""Single-device geometry/JVP pre-training with online labels and exact epoch resume."""

import argparse
from copy import deepcopy
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import random
import subprocess
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import yaml

from .data import CachedGeometryDataset, EdgeBudgetBatchSampler, collate_geometry
from .geometry import GROUP_NAMES, GROUP_SLICES, LABEL_VERSION, _q_change_of_basis
from .model import GeometryPretrainingModel


def center_weights(data):
    counts = torch.bincount(data.center_index, minlength=data.num_nodes)
    degree = torch.bincount(data.edge_index[0], minlength=data.num_nodes)
    valid = degree > 0
    weight = valid[data.center_index].to(data.pos.dtype) / counts[
        data.center_index
    ].clamp_min(1)
    return weight, int(valid.sum())


class GeometryLoss(nn.Module):
    """Compare head outputs to RMS-normalized targets (one scale per irrep)."""

    def __init__(self, scales, static_weight=0.2):
        super().__init__()
        if not 0 <= static_weight <= 1:
            raise ValueError("static_weight must be in [0, 1]")
        self.register_buffer("scales", torch.as_tensor(scales).clone())
        self.static_weight = static_weight

    def forward(self, prediction, data):
        weight, count = center_weights(data)
        if count == 0:
            raise ValueError("Batch contains no center with neighbors")
        groups = torch.stack(
            [
                (
                    (prediction[:, block] - data.geometry_targets[:, block] / scale)
                    .square()
                    .mean(-1)
                    * weight
                ).sum()
                / count
                for block, scale in zip(GROUP_SLICES, self.scales)
            ]
        )
        loss = (
            self.static_weight * groups[:3].mean()
            + (1 - self.static_weight) * groups[3:].mean()
        )
        return loss, groups, count


@torch.no_grad()
def estimate_scales(dataset, n_structures=512, floor=1e-8):
    # Training-only, fixed speed draws; the validation/test sets never set scales.
    total = torch.zeros(6, dtype=torch.float64)
    n_centers, velocity_norms = 0, []
    derivative_nonzero, derivative_values = 0, 0
    selection = np.random.default_rng(dataset.seed).permutation(len(dataset.records))[
        :n_structures
    ]
    for index in selection:
        data = dataset[int(index) * dataset.draws]
        weight, count = center_weights(data)
        for k, block in enumerate(GROUP_SLICES):
            total[k] += (
                data.geometry_targets[:, block].double().square().mean(-1)
                * weight.double()
            ).sum()
        n_centers += count
        velocity_norms.append(data.velocities.norm(dim=-1))
        derivative_nonzero += int((data.geometry_targets[:, 9:].abs() > 1e-10).sum())
        derivative_values += data.geometry_targets[:, 9:].numel()
    if n_centers == 0:
        raise ValueError("No valid normalization centers")
    raw_rms = (total / n_centers).sqrt()
    scale = raw_rms.clamp_min(floor).to(torch.get_default_dtype())
    norms = torch.cat(velocity_norms)
    return scale, {
        "structures": len(selection),
        "valid_centers": n_centers,
        "raw_rms": dict(zip(GROUP_NAMES, raw_rms.tolist())),
        "scales": dict(zip(GROUP_NAMES, scale.tolist())),
        "velocity_norm_quantiles_A_per_fs": norms.quantile(
            norms.new_tensor([0.0, 0.5, 0.95, 0.99, 1.0])
        ).tolist(),
        "nonzero_derivative_component_fraction": derivative_nonzero
        / max(derivative_values, 1),
    }


def atomic_save(value, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def loader(dataset, options, shuffle, seed):
    sampler = EdgeBudgetBatchSampler(
        dataset,
        max_edges=options["max_edges"],
        max_nodes=options["max_nodes"],
        max_queries=options["max_queries"],
        shuffle=shuffle,
        seed=seed,
    )
    workers = options.get("num_workers", 0)
    worker_options = (
        {
            "multiprocessing_context": "spawn",
            "timeout": options.get("worker_timeout", 180),
        }
        if workers
        else {}
    )
    result = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate_geometry,
        num_workers=workers,
        persistent_workers=False,
        pin_memory=options.get("device", "cpu").startswith("cuda"),
        generator=torch.Generator().manual_seed(seed),
        **worker_options,
    )
    return result, sampler


def run_epoch(
    model,
    criterion,
    batches,
    device,
    optimizer=None,
    accumulation=1,
    clip_norm=1.0,
    max_batches=None,
    log_every=20,
):
    training = optimizer is not None
    model.train(training)
    started = last = time.perf_counter()
    totals = np.zeros(6)
    n_centers = nodes = edges = queries = graphs = n_batches = steps = 0
    data_seconds, accumulated_centers, accumulated_batches = 0.0, 0, 0
    if training:
        optimizer.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def step():
        nonlocal steps, accumulated_centers, accumulated_batches
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(accumulated_centers)
        nn.utils.clip_grad_norm_(model.parameters(), clip_norm, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        steps += 1
        accumulated_centers = accumulated_batches = 0

    with torch.set_grad_enabled(training):
        for batch_index, data in enumerate(batches):
            if max_batches is not None and batch_index >= max_batches:
                break
            data_seconds += time.perf_counter() - last
            data = data.to(device)
            prediction = model(data)
            loss, groups_loss, count = criterion(prediction, data)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite geometry loss")
            if training:
                (loss * count).backward()
                accumulated_centers += count
                accumulated_batches += 1
                if accumulated_batches == accumulation:
                    step()
            totals += groups_loss.detach().cpu().double().numpy() * count
            n_centers += count
            nodes += data.num_nodes
            edges += data.edge_index.shape[1]
            queries += len(data.center_index)
            graphs += data.num_graphs
            n_batches += 1
            if log_every and (batch_index + 1) % log_every == 0:
                print(
                    json.dumps(
                        {
                            "phase": "train" if training else "val",
                            "batch": batch_index + 1,
                            "loss": loss.detach().item(),
                        }
                    ),
                    flush=True,
                )
            last = time.perf_counter()
    if training and accumulated_batches:
        step()
    if not n_centers:
        raise ValueError("No batches processed")
    means = totals / n_centers
    elapsed = time.perf_counter() - started
    return {
        "loss": float(
            criterion.static_weight * means[:3].mean()
            + (1 - criterion.static_weight) * means[3:].mean()
        ),
        "groups": dict(zip(GROUP_NAMES, means.tolist())),
        "valid_centers": n_centers,
        "nodes": nodes,
        "edges": edges,
        "queries": queries,
        "structures_with_draws": graphs,
        "batches": n_batches,
        "optimizer_steps": steps,
        "seconds": elapsed,
        "data_wait_seconds": data_seconds,
        "structures_per_second": graphs / elapsed,
        "gpu_peak_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--max-train-structures", type=int)
    parser.add_argument("--max-val-structures", type=int)
    parser.add_argument(
        "--max-batches",
        type=int,
        help="Debug only: truncate both train/validation epochs",
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--save-epochs",
        nargs="+",
        type=int,
        help="Save only these completed epoch numbers, instead of best/latest",
    )
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    config = deepcopy(config)
    training = config["training"]
    if args.save_epochs is not None and any(epoch < 1 for epoch in args.save_epochs):
        parser.error("save-epochs must contain positive completed epoch numbers")
    for key, value in (
        ("device", args.device),
        ("epochs", args.epochs),
        ("max_train_structures", args.max_train_structures),
        ("max_val_structures", args.max_val_structures),
        ("max_batches", args.max_batches),
    ):
        if value is not None:
            training[key] = value
    if args.cache_dir:
        config["data"]["cache_dir"] = str(args.cache_dir)
    if args.output:
        training["output"] = str(args.output)
    if min(training["epochs"], training.get("gradient_accumulation", 1)) < 1:
        parser.error("epochs and gradient_accumulation must be positive")
    for key in ("max_train_structures", "max_val_structures", "max_batches"):
        if training.get(key) is not None and training[key] < 1:
            parser.error(f"{key} must be positive")
    device = torch.device(training["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable; use --device cpu for a small smoke test"
        )
    torch.set_num_threads(training.get("cpu_threads", 1))
    torch.set_default_dtype(
        torch.float32 if config["model"].get("precision", 32) == 32 else torch.float64
    )
    seed = training["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    output = Path(training["output"])
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError(
            f"Non-empty run directory {output}; use a fresh output or --resume"
        )
    output.mkdir(parents=True, exist_ok=True)
    (output / "checkpoint_policy.json").write_text(
        json.dumps(
            {"save_epochs": args.save_epochs, "best_latest": args.save_epochs is None},
            indent=2,
        )
        + "\n"
    )
    cache = Path(config["data"]["cache_dir"])
    manifest_bytes = (cache / "manifest.json").read_bytes()
    cache_hash = hashlib.sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes)
    if manifest["cutoff"] != config["model"]["edge_cutoff"]:
        raise ValueError("Cache/model cutoff mismatch")
    if manifest["units"] != {"length": "Angstrom", "time": "fs", "mass": "amu"}:
        raise ValueError("Unsupported cache units")
    mapper = {int(k): int(v) for k, v in manifest["atom_type_mapper"].items()}
    model_config = config["model"]
    model_config["num_chem_elements"] = len(mapper)
    # Fixed across pre-training and both downstream arms unless explicitly chosen
    # otherwise. Never overwrite downstream neighbor-statistic buffers on transfer.
    model_config.setdefault("avg_num_neighbors", 10.0)
    ds_options = dict(
        cache_dir=cache,
        seed=seed,
        temperature=config["data"]["temperature"],
        dtype=torch.get_default_dtype(),
    )
    train = CachedGeometryDataset(
        split="train",
        draws=config["data"]["draws_per_epoch"],
        max_structures=training.get("max_train_structures"),
        structure_indices=(json.loads(Path(config['data']['train_indices_file']).read_text())
                           if config['data'].get('train_indices_file') else None),
        **ds_options,
    )
    val = CachedGeometryDataset(
        split="val",
        draws=config["data"].get("validation_draws", 1),
        max_structures=training.get("max_val_structures"),
        **ds_options,
    )
    train_loader, sampler = loader(train, training, True, seed)
    val_loader, _ = loader(val, training, False, seed)
    model = GeometryPretrainingModel(
        model_config, config.get("head", {}).get("embedding_dim", 32)
    ).to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=training["learning_rate"],
        weight_decay=training.get("weight_decay", 1e-5),
    )
    start_epoch, best, global_step = 0, math.inf, 0
    resumed = None
    if args.resume:
        resumed = torch.load(args.resume, map_location="cpu", weights_only=True)
        if (
            resumed["cache_manifest_sha256"] != cache_hash
            or resumed["model_config"] != model_config
        ):
            raise ValueError("Resume cache or model configuration differs")
        old_config = deepcopy(resumed["run_config"])
        new_config = deepcopy(config)
        for c in (old_config, new_config):
            for key in ("epochs", "output"):
                c["training"].pop(key, None)
        if old_config != new_config:
            raise ValueError(
                "Only epochs/output may change when resuming an exact training run"
            )
        model.load_state_dict(resumed["model_state_dict"], strict=True)
        optimizer.load_state_dict(resumed["optimizer_state_dict"])
        scales = resumed["scales"]
        start_epoch, best, global_step = (
            resumed["next_epoch"],
            resumed["best_val_loss"],
            resumed["global_step"],
        )
        torch.set_rng_state(resumed["torch_rng_state"])
        if device.type == "cuda" and resumed.get("cuda_rng_states"):
            torch.cuda.set_rng_state_all(resumed["cuda_rng_states"])
    else:
        scales, stats = estimate_scales(
            train, training.get("normalization_structures", 512)
        )
        (output / "normalization.json").write_text(json.dumps(stats, indent=2) + "\n")
    criterion = GeometryLoss(
        scales, config.get("loss", {}).get("static_weight", 0.2)
    ).to(device)
    (output / "resolved_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False)
    )
    (output / "cache_manifest.json").write_bytes(manifest_bytes)
    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": str(device),
        "label_version": LABEL_VERSION,
        "trainable_parameters": sum(p.numel() for p in parameters),
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "dependencies": {},
        "resume_from": str(args.resume) if args.resume else None,
        "training_structures":len(train.records),
        "training_subset_sha256":(hashlib.sha256(Path(config['data']['train_indices_file']).read_bytes()).hexdigest()
                                  if config['data'].get('train_indices_file') else None),
    }
    for package in (
        "torch",
        "e3nn",
        "torch-geometric",
        "torch-scatter",
        "torch-cluster",
        "ase",
        "pymatgen",
        "torch-nl",
    ):
        environment["dependencies"][package] = importlib.metadata.version(package)
    try:
        environment["base_git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    except subprocess.CalledProcessError:
        environment["base_git_commit"] = None
    source_dir = Path(__file__).resolve().parent
    files = list(source_dir.glob("*.py")) + [source_dir.parent / "model" / "models.py"]
    environment["source_sha256"] = {
        str(p.relative_to(source_dir.parent)): hashlib.sha256(
            p.read_bytes()
        ).hexdigest()
        for p in files
    }
    (output / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    if args.save_epochs is None:
        sample = train[0]
        atomic_save(
            {
                "graph": sample.to_dict(),
                "atom_type_mapper": mapper,
                "units": manifest["units"],
                "label_version": LABEL_VERSION,
                "q_cartesian_to_l2": _q_change_of_basis(),
                "ordering": "C, P(3), Q(5), dC, dP(3), dQ(5)",
            },
            output / "labeled_example.pt",
        )
    # Report the zero predictor baseline before training; losses are normalized.
    if not args.resume:
        with torch.no_grad():
            data = collate_geometry([val[0]]).to(device)
            zero, zero_groups, _ = criterion(
                torch.zeros_like(data.geometry_targets), data
            )
        print(
            json.dumps(
                {
                    "zero_baseline_first_validation_structure": float(zero),
                    "groups": dict(zip(GROUP_NAMES, zero_groups.cpu().tolist())),
                }
            ),
            flush=True,
        )
    print(json.dumps(environment), flush=True)
    with (output / "metrics.jsonl").open("a") as metrics:
        for epoch in range(start_epoch, training["epochs"]):
            train.set_epoch(epoch)
            sampler.set_epoch(epoch)
            # Validation remains at epoch zero with fixed U, independent of training.
            train_metrics = run_epoch(
                model,
                criterion,
                train_loader,
                device,
                optimizer,
                training.get("gradient_accumulation", 1),
                training.get("max_grad_norm", 1.0),
                training.get("max_batches"),
                training.get("log_every", 20),
            )
            val_metrics = run_epoch(
                model,
                criterion,
                val_loader,
                device,
                max_batches=training.get("max_batches"),
                log_every=0,
            )
            global_step += train_metrics["optimizer_steps"]
            improved = val_metrics["loss"] < best
            best = min(best, val_metrics["loss"])
            entry = {
                "epoch": epoch,
                "global_step": global_step,
                "train": train_metrics,
                "val": val_metrics,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
            metrics.write(json.dumps(entry) + "\n")
            metrics.flush()
            print(json.dumps(entry), flush=True)
            if args.save_epochs is not None and epoch + 1 not in args.save_epochs:
                continue
            checkpoint = {
                "format": "trajcast-geometry-v1",
                "label_version": LABEL_VERSION,
                "model_state_dict": {
                    k: v.detach().cpu() for k, v in model.state_dict().items()
                },
                "backbone_state_dict": model.backbone_state_dict(),
                "model_config": deepcopy(model_config),
                "head_config": config.get("head", {}),
                "atom_type_mapper": mapper,
                "optimizer_state_dict": optimizer.state_dict(),
                "scales": criterion.scales.detach().cpu(),
                "run_config": config,
                "cache_manifest_sha256": cache_hash,
                "next_epoch": epoch + 1,
                "best_val_loss": best,
                "global_step": global_step,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_states": (
                    torch.cuda.get_rng_state_all() if device.type == "cuda" else []
                ),
                "units": manifest["units"],
                "metrics": entry,
                "save_epochs": args.save_epochs,
                "training_structures":len(train.records),
                "training_subset_sha256":environment['training_subset_sha256'],
            }
            if args.save_epochs is not None:
                atomic_save(checkpoint, output / f"epoch{epoch + 1:04d}.pt")
            else:
                atomic_save(checkpoint, output / "latest.pt")
                if improved:
                    atomic_save(checkpoint, output / "best.pt")


if __name__ == "__main__":
    main()
