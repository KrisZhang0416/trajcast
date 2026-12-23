# <span style="font-size:larger;">TrajCast</span>

## Table of contents

- [About TrajCast](#about-trajcast)
- [Architecture overview](#architecture-overview) 
- [Geometry pretraining and Quartz fine-tuning](#geometry-pretraining-and-quartz-fine-tuning)
- [Getting Started](#getting-started)
  - [Installation](#installation)
  - [Training](#training)
  - [Inference](#inference)
  - [Resources](#resources)
- [Authors](#authors)
- [How to contribute](#how-to-contribute)
- [Citation](#citation)


## About TrajCast

*TrajCast* is a framework using autoregressive equivariant message-passing networks to evolve atomistic systems and generate molecular dynamics (MD) trajectories without relying on forces and solving the equations motion. Provided with a starting configuration comprising information about atom types, atomic positions, and velocities, *TrajCast* predicts displacements and new velocities for later state at time interval $\Delta t$. By rolling-out the predictions of *TrajCast* autoregressively, a MD trajectory of the system of interest of arbitrary length can be generated. Naturally, using larger time intervals than classical MD simulations, *TrajCast* can generate long trajectories with fewer steps. For more details, please refer to our [preprint](https://www.arxiv.org/abs/2503.23794).


**Please note, this code is still under development.**

## Architecture overview

<p align="center">
    <img src="./images/arch.svg">
</p>

**(A)** Autoregressive workflow: An atomistic system at time t0 is passed through an equivariant MPNN (grey box) to predict the new positions and velocities at time t1. Atomic attributes (positions, velocities, chemical elements) are encoded into initial features, which are refined over T message passing blocks. Estimates of the displacement and velocity vectors are generated based on the final features. These are then refined to ensure momentum conservation. The trajectory is built by rolling out predictions, where outputs from one step serve as inputs for the next. A thermostat ensures sampling from the canonical (NVT) ensemble at constant temperature T, with states following the Boltzmann distribution. **(B)** The embedding block encodes node and edge attributes and generates the initial features. **(C)** Messages are constructed by convolving latent features with filters derived from a learnable radial basis and the spherical harmonics expansion of edge vectors. **(D)** In the update block, messages from neighbors are pooled and combined via a tensor product with velocity vectors in a learnable radial and spherical harmonic basis. The result is passed through a non-linearity and added to the previous layer’s features, weighted by the node’s chemical element. **(E)** Conservation of total linear and angular momentum is enforced by adjusting the displacements and velocities.

## Getting started

### Installation

```sh
git clone https://github.com/IBM/trajcast
cd trajcast
pip install torch==2.5.1
pip install torch_scatter torch_cluster -f https://data.pyg.org/whl/torch-2.5.1+cpu.html
pip install .
```

In case you have CUDA, you can install `cuEquivariance` to get faster results.

```sh
git clone https://github.com/IBM/trajcast
cd trajcast
pip install torch==2.5.1
pip install torch_scatter torch_cluster -f https://data.pyg.org/whl/torch-2.5.1+cu121.html
pip install .[cueq]
```

For getting started, we also recommend installing the packages for our example notebooks:
```sh
pip install .[examples]
```

### Training

To train your own *TrajCast* model we recommend getting started with [this tutorial](examples/training/training.ipynb).

### Inference

To validate your own or one pretrained *TrajCast* model or generate a MD trajectory, please have a look at [this notebook](examples/inference/forecasting.ipynb).

### Resources

The model weights for a set of different chemical systems, as described in our [preprint]([https://arxiv.org/](https://www.arxiv.org/abs/2503.23794)), are available on [HuggingFace](https://huggingface.co/ibm-research/trajcast.models-arxiv2025). Dependent on the system, we use different time intervals:


| Model       | Time interval $\Delta t$ [fs] |
|-------------|----------|
| Paracetamol | 7   |
| Quartz      | 30    | 
| Water       | 5     |

The datasets used for training are available [here](https://huggingface.co/datasets/ibm-research/trajcast.datasets-arxiv2025).

## Authors

*Trajcast* is developed by:
- Fabian Thiemann
- Thiago Reschützegger
- Massimiliano Esposito

## How to contribute

If you find a bug or have a proposal for a feature, please post it in the [Issues](#). If you have a question, topic, or issue that isn’t obviously one of these, try our [GitHub Discussions](#).

Please feel free to reach out to [fabian.thiemann@ibm.com](mailto:fabian.thiemann@ibm.com) for any questions.

## Citation

If you use this work, consider citing our paper

```
@misc{thiemann2025Force-Free,
      title={Force-Free Molecular Dynamics Through Autoregressive Equivariant Networks}, 
      author={Fabian L. Thiemann and Thiago Reschützegger and Massimiliano Esposito and Tseden Taddese and Juan D. Olarte-Plata and Fausto Martelli},
      year={2025},
      eprint={2503.23794},
      archivePrefix={arXiv},
      primaryClass={physics.comp-ph},
      url={https://arxiv.org/abs/2503.23794}, 
}
```
# MP-20 geometry and velocity-directional pre-training

This branch adds a geometry pre-training head to `EfficientTrajCastModel` before
MD compression. The head predicts RMS-normalized `C, P(3), Q(5), dC, dP(3), dQ(5)`
for each center and species present in its structure. Q uses the e3nn real l=2
basis. This is a geometry/kinematics proxy task, without energy, force, or
acceleration supervision. The initial implementation uses the e3nn backend on a
single CPU or CUDA device; it does not yet provide cuEquivariance or DDP training.

The raw MP-20 splits are in
`/mnt/shared-storage-gpfs2/ailab-omnimat-shared/zhangyusu/MP-20`.
`download_manifest.json` records the CDVAE Git revision, SHA-256, byte counts and
structure counts. To download into another empty directory:

```bash
python scripts/download_mp20.py --output /path/to/MP-20
```

Use an environment with the repository dependencies and the `pretraining` extra
(pymatgen). This task also creates `.venv-cpu` for CPU validation; it is not a
CUDA training environment. Exact validation dependencies are recorded in
`validation/environment-freeze.txt`.

First cache CIF parsing, explicit supercells, the complete periodic neighbor
graph, static C/P/Q labels, and edge geometry. No velocities are stored in this
cache, and no energy/force/property columns are used as targets. Existing caches
are never overwritten. The default reads train and validation; add
`--splits train val test` only when a test cache is needed. Use `--exclude-ids`
with a file containing downstream held-out MP IDs, one ID per line, when those
identities are known.

```bash
python -m trajcast.pretraining.prepare \
  --raw-dir /mnt/shared-storage-gpfs2/ailab-omnimat-shared/zhangyusu/MP-20 \
  --cache-dir /mnt/shared-storage-gpfs2/ailab-omnimat-shared/zhangyusu/MP-20/cache_rc5_min8 \
  --cutoff 5 --min-atoms 8
```

Every training sample independently generates mass-scaled velocities, subtracts
center-of-mass velocity, and computes matching analytic derivative labels on the
cached graph. Seeds depend on global seed, material ID, epoch, and draw, not worker
assignment. Training uses four fresh draws per parent per epoch; validation draws
stay fixed. Static labels and graph geometry are reused. The sampler shuffles
shards and samples within shards while respecting edge/node/query budgets.

```bash
bash scripts/pretrain_mp20.sh
# Resume at the next complete epoch; epochs/output may change, other settings must match.
bash scripts/pretrain_mp20.sh --resume runs/mp20_seed42/latest.pt --epochs 20
```

Edit `configs/pretrain_mp20.yaml` for temperature, geometry cache, model size,
batch budgets, gradient accumulation, output location, and number of workers.
The temperature defaults to 300 K as an engineering starting point; match it to
the actual downstream training conditions before a scientific experiment.
RMS is estimated from training structures only, with one scale per scalar,
vector or tensor group. Head outputs are normalized: multiply each group by the
checkpoint's corresponding `scales` value to recover physical-unit labels.
Derivatives have units 1/fs. Training logs a zero-prediction baseline, six loss
groups, counts, throughput, data wait time and CUDA peak memory where available.

Each run saves resolved configuration, source hashes, dependency versions,
normalization statistics, a self-contained labeled example, `metrics.jsonl`, and
`best.pt` / `latest.pt`. Checkpoints include the geometry head and optimizer for
resumption, plus a separate `backbone_state_dict` for downstream transfer. Restore
the six scales alongside the model when using normalized geometry predictions.

For downstream MD, build a fresh `EfficientTrajCastModel` with the checkpoint's
model configuration and vocabulary, but compute target RMS from MD training
data. Then transfer only the backbone:

```python
import torch
from trajcast.pretraining.model import load_pretrained_backbone

checkpoint = torch.load("runs/mp20_seed42/best.pt", map_location="cpu", weights_only=True)
# md_model is a fresh EfficientTrajCastModel with MD target normalization.
audit = load_pretrained_backbone(md_model, checkpoint, atom_type_mapper)
```

The helper checks complete key sets, shapes, element order, units, velocity basis
and cutoff. It retains the new MD readout, MD normalization, conservation layer
and downstream `avg_num_neighbors` buffers; save the returned loaded/reset audit.
Use the same downstream architecture and vocabulary for the random-init arm.
The official quartz dataset already includes paired `displacements` and
`update_velocities` at a 30 fs horizon; do not rebuild pairs from file adjacency.

For a small CPU check, use a separate limited cache and output:

```bash
.venv-cpu/bin/python -m trajcast.pretraining.prepare \
  --raw-dir /mnt/shared-storage-gpfs2/ailab-omnimat-shared/zhangyusu/MP-20 \
  --cache-dir /path/to/new/smoke-cache --limit-per-split 16 --cutoff 5
.venv-cpu/bin/python -m trajcast.pretraining.train \
  --config configs/pretrain_mp20.yaml --cache-dir /path/to/new/smoke-cache \
  --device cpu --epochs 1 --max-train-structures 8 --max-val-structures 4 \
  --max-batches 2 --output runs/smoke
.venv-cpu/bin/python -m pytest -q tests/test_geometry_pretraining.py
```

Material IDs are checked across all original splits; literal cached geometry
duplicates are filtered. Full crystallographic equivalence matching is not
implemented. An optional smoke run is an implementation check, not evidence of
MD transfer improvement. No downstream fine-tuning or long MD rollout is run by
the geometry training command.

GPU batch jobs use `scripts/submit_gpu_pretraining.py` (`--mode print`, `predict`,
or `submit`) and `scripts/gpu_pretrain_worker.py`. The current submission record
is `validation/gpu_run_current.json`. Each allocation uses a saved source snapshot,
AI4Chem priority 9, one GPU, eight CPUs, and 64000 MiB memory. The worker runs a
CUDA pilot, waits for the completed full-cache manifest, then starts ten epochs
of full pre-training. Shared outputs include `run.log`, `status.json`, submission
records, the pilot, and pre-training checkpoints. Source the official
`/etc/profile.d/ssh-init.sh` before using rjob in an SSH shell; avoid printing the
initialization environment. Inspect existing Job IDs before resubmitting.

For milestone-only model saving, use `--epochs 1000 --save-epochs 500 1000`.
This writes only `epoch0500.pt` and `epoch1000.pt` (complete resumable checkpoints),
while retaining per-epoch metrics. With `--resume`, the epoch numbers refer to
total completed epochs, including the original run. The two 1000-epoch jobs
continue from the verified epoch-10 checkpoints for seeds 42 and 43.

## Three-time temporal experiment

**Current mode: train from scratch.** The two former epoch-500 transfer jobs
were stopped at the user's request on 2026-12-16. New jobs use
`configs/pretrain_temporal_scratch.yaml`, `--from-scratch --seed 42/43`, and
`gpu_temporal_scratch_worker.py`. No model weights, optimizer state, or
normalization are loaded from the original experiment. All trainable current
and future components train jointly from epoch 1, with no frozen warmup.
Current-time loss plus the mean future loss has future weight 1 throughout.
The times remain 0/5/10 fs and the save epochs are 250/500/750/1000 of a fresh
1000-epoch run. A short CUDA pilot also starts from random weights; its weights
are not used to initialize the full run. `run_config.json` records the random
initial-state hash and initially empty optimizer. The checkpoint-transfer
description below documents the earlier mode, retained for reproducibility.

`trajcast.pretraining.train_temporal` adds supervision at 0, 5, and 10 fs under
one sampled constant velocity field. Each time has C/P/Q and analytic directional
derivatives (18 outputs; 54 per query across three times). Future periodic
neighbor lists are rebuilt for labels only. The encoder receives only the current
geometry and velocity. `temporal.py` retains the original current head and adds
a shared future head conditioned on scalar time and query species.

This is ballistic geometry/kinematics supervision without forces or accelerations.
The current loss remains 0.2 static + 0.8 derivative, with the exact old RMS.
Future RMS is estimated per time and irrep from training samples only. The first
two temporal epochs freeze the original model; ten joint epochs ramp the future
weight from 0.1 to 1. Logs distinguish all three losses, predicted-current Taylor
and oracle-current Taylor baselines, closest distances, displacements and speed.
The oracle baseline uses true current labels and should be interpreted separately.

The temporal stage initializes from the original epoch-500 checkpoint, whose
hash, epoch and seed are pinned and checked by the worker. Existing Adam states
are migrated for original parameters; the new head starts with fresh state.
It then trains **1000 new temporal epochs**, saving only stage epochs 250, 500,
750 and 1000. The sampling epoch is source epoch plus temporal epoch index.
Original jobs, code snapshots and results remain independent. The worker first
runs a three-epoch CUDA pilot from an already available checkpoint, then waits
for the authorized epoch-500 handoff before beginning formal temporal training.

Plan and job records: `validation/temporal_gpu_plan.json` and
`validation/temporal_gpu_current.json`. Use `scripts/launch_temporal_pair.py`
after official ssh-init; its default mode prints commands without submitting.
The dedicated configuration is `configs/pretrain_temporal.yaml`. Test evidence
is in `validation/temporal_pytest.xml`; CPU warmup/joint smoke output is under
`runs/temporal_cpu_smoke`.

## Quartz epoch-500 transfer study

`trajcast.finetuning` trains the downstream displacement and future-velocity
readout on the official 30 fs quartz pairs. Two independent pipelines (seeds 43
and 42) each run four cases: epoch-500 backbone transfer and random initialization,
each with all 5,000 training pairs and the same fixed random 2,500-pair subset.
The validation/test sets retain all 1,250/1,000 pairs. This study uses the original
static/instantaneous-derivative pretraining checkpoints; their full SHA256 hashes
are pinned in the reference registry. Temporal pretraining jobs remain separate.

Matched cases retain the 88-species mapper and the 32-channel, three-layer
backbone. MD heads and AdamW states start fresh. Target RMS comes only from each
training subset. Each formal case receives 20,000 optimizer updates with physical
batch four and two accumulation steps (effective eight pairs). At full/half size
this is about 32/64 data passes. `configs/quartz_finetune.yaml` fixes the shared
hyperparameters. Best validation, latest and final checkpoints are retained;
the test set never selects checkpoints. Four 200-update CUDA pilots precede the
formal runs and are discarded. Both transfer and scratch heads start with the
same seed and identical training example order for each matched comparison.

Assessments report displacement MAE (Angstrom) and future-velocity MAE
(Angstrom/fs), including O/Si errors and a ballistic baseline. Sixteen common
test initial states are rolled forward at 30 fs with the official 300 K CSVR
thermostat (75 fs damping), checking 3 ps and continuing to about 100 ps.
Predeclared overlap, displacement and pre-thermostat temperature bounds record
failure rather than allowing the thermostat to conceal it. Trajectories save
every ten steps. Static test-ensemble partial RDF and angle distributions are
valid references; shuffled pairs do not provide reference VACF/VDOS or an energy
drift measurement. Structural averages from surviving rollouts are accompanied
by survival counts.

CPU checks: `python -m scripts.check_quartz_pipeline` (use `.venv-cpu`).
After official ssh-init, `python scripts/launch_quartz_pair.py --mode submit`
freezes source, predicts each exact resource request and submits two priority-9
single-GPU workers. Run only for an authorized new study. Live shared evidence:
`python scripts/monitor_quartz.py`. Current paths and allocation IDs are in
`validation/quartz_study_plan.json` and `validation/quartz_gpu_current.json`.

### Quartz rerun for 1,500 epochs

The subsequent study uses `configs/quartz_paper.yaml` and
`trajcast.finetuning.train_paper`. It retains the transferable MP20 backbone:
32 channels, three layers, a 5 Angstrom cutoff, a velocity embedding maximum of
0.1 Angstrom/fs and the 88-element mapper. Seeds 42 and 43 each run full/half
transfer and random initialization fits. Every case starts from its original
initialization and trains exactly 1,500 epochs, with early stopping disabled
as explicitly requested. This gives 3,750,000 optimizer updates for 5,000 pairs
and 1,875,000 for 2,500 pairs. The half subset and shared 1,250 validation and
1,000 test pairs are unchanged. The paper uses 64 channels and four layers;
this study evaluates longer training with the existing transferable architecture.

The 2025 preprint supplies batch size 2, float64, Adam with AMSGrad
(betas 0.9/0.999, initial learning rate 0.01, no weight decay), equally weighted
RMS-normalized displacement/velocity losses and ReduceLROnPlateau
(factor 0.8, patience 20 epochs, minimum learning rate 0.0001). Double precision
graphs are rebuilt directly from the original decimal data. Pretraining weights
are transferred to float64 with fresh MD readouts and Adam states. Latest and
best validation models are saved each epoch; milestone weights save every
250 epochs, and `final.pt` is the model after epoch 1,500. After interruption,
`train_paper --resume` restores the previous complete epoch. Jobs are not
automatically resubmitted.

The released IBM quartz model checks target scaling, its two-element mapper,
periodic neighbors and a 100 ps forecast before formal training. Four short
CUDA pilots are discarded. Formal tests use the best validation model and three
paired initial states, Maxwell-Boltzmann velocities at 300 K, CSVR damping of
75 fs and forecast steps of 30 fs. Each long forecast uses 50,000 equilibration
steps (1.5 ns), followed by 500,000 production steps (15 ns). Every production
velocity is retained for species-resolved VDOS; positions save every ten steps.
Temperature means, fluctuations and failure reasons are reported. Reaching the
horizon alone does not establish an accurate NVT ensemble. The released pairs
do not include continuous reference MD or exact truncated-BKS inputs. Reference
VDOS overlap and potential energy distribution comparisons therefore remain
explicitly unavailable.

Check with `python -m scripts.check_quartz_paper` using .venv-cpu. After official
ssh-init, the authorized pair is submitted by
`python scripts/launch_quartz_paper_pair.py --mode submit`. Each priority 9 job
uses one GPU, eight CPUs and 64,000 MiB of memory. Frozen source and outputs
use a separate directory from the 20,000-step study. Read current paths/IDs from `validation/quartz_paper_plan.json`
and `validation/quartz_paper_gpu_current.json`; use
`python scripts/monitor_quartz_paper.py` for progress.

### Differential learning rates for quartz fine-tuning

The additional single-GPU study uses `configs/quartz_low_lr.yaml`. Its one
worker serially runs full and half-data fine-tuning for seeds 43 and 42. Each
fit starts with the corresponding original epoch-500 backbone and a fresh MD
readout and Adam optimizer, and trains all 1,500 epochs without early stopping.
The transferred backbone starts at a learning rate of 0.0001; the new MD
compression/readout layers start at 0.001. Their independent scheduler floors
are 0.000001 and 0.00001. Metadata lists every parameter assigned to each group,
and epoch logs record both actual learning rates. The geometric pretraining
heads are absent from these MD models. Architecture, float64 data, the fixed
half subset, validation/test splits and evaluation match the preceding study.

Check with `python -m scripts.check_quartz_low_lr` using `.venv-cpu`. The check
verifies complete and disjoint groups, actual Adam update magnitudes, independent
decay floors, the unchanged uniform-rate optimizer path and real MD updates.
After official ssh-init, `python scripts/launch_quartz_low_lr.py --mode submit`
submits one priority-9 job requesting one GPU, eight CPUs and 64,000 MiB. Existing
paper-protocol jobs retain their frozen source and configuration. Paths and the
allocation ID are in `validation/quartz_low_lr_plan.json` and
`validation/quartz_low_lr_gpu_current.json`. Use
`python scripts/monitor_quartz_low_lr.py` for current progress.


## Geometry pretraining and Quartz fine-tuning

The implemented C/P/Q geometry and velocity-directional-derivative pretraining, its shared TrajCast backbone, and the Quartz fine-tuning protocol are documented in the [Chinese technical report](docs/pretraining_finetuning_report_zh.md). The report includes the supervision formulas, equivariant readout, checkpoint transfer rules, parameter counts, and experiment settings.

The MD velocity output is the **next-state velocity**, not a velocity increment. The temporal pretraining targets are generated from constant-velocity pseudo trajectories.
