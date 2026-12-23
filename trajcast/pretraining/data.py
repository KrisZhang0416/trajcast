"""Sharded static caches, reproducible online velocity/JVP labels, edge budgets."""

from collections import OrderedDict
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from torch_geometric.data import Batch

from trajcast.data.atomic_graph import AtomicGraph
from .geometry import derivative_labels, sample_velocities, stable_seed, LABEL_VERSION


class GeometryGraph(AtomicGraph):
    def __inc__(self, key, value, *args, **kwargs):
        if key == "center_index":
            return self.num_nodes
        return super().__inc__(key, value, *args, **kwargs)


class CachedGeometryDataset(Dataset):
    def __init__(
        self,
        cache_dir,
        split,
        draws=4,
        seed=0,
        temperature=(300.0, 300.0),
        max_structures=None,
        shard_cache_size=2,
        dtype=torch.float32,
        structure_indices=None,
    ):
        self.root = Path(cache_dir)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        if self.manifest["label_version"] != LABEL_VERSION:
            raise ValueError("Incompatible cache label version; rebuild the cache")
        self.records = self.manifest["splits"][split]["records"]
        if structure_indices is not None:
            indices=list(map(int,structure_indices))
            if len(set(indices))!=len(indices) or any(i<0 or i>=len(self.records) for i in indices):
                raise ValueError('Invalid or duplicate structure subset indices')
            self.records=[self.records[i] for i in indices]
        if max_structures is not None:
            self.records = self.records[:max_structures]
        if not self.records:
            raise ValueError(f"Empty {split} split")
        self.mapper = {int(k): v for k, v in self.manifest["atom_type_mapper"].items()}
        self.draws = int(draws)
        if self.draws < 1:
            raise ValueError("draws must be >= 1")
        self.seed, self.epoch = int(seed), 0
        self.temperature = tuple(temperature)
        if len(self.temperature) != 2 or not (
            0 < self.temperature[0] <= self.temperature[1]
        ):
            raise ValueError("temperature must be an ordered positive (min, max) pair")
        self.shard_cache_size = shard_cache_size
        self.dtype = dtype
        self._shards = OrderedDict()

    def __getstate__(self):
        state = self.__dict__.copy()
        # Spawn workers reopen their own shards instead of pickling a large
        # parent-process tensor cache into shared memory.
        state["_shards"] = OrderedDict()
        return state

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.records) * self.draws

    def record(self, index):
        meta = self.records[index]
        shard = meta["shard"]
        if shard not in self._shards:
            self._shards[shard] = torch.load(
                self.root / shard, map_location="cpu", weights_only=True
            )
            if len(self._shards) > self.shard_cache_size:
                self._shards.popitem(last=False)
        self._shards.move_to_end(shard)
        return self._shards[shard][meta["offset"]]

    def __getitem__(self, index):
        parent, draw = divmod(int(index), self.draws)
        record = self.record(parent)
        if record["positions"].dtype != self.dtype:
            record = {
                key: (
                    value.to(dtype=self.dtype)
                    if isinstance(value, torch.Tensor) and value.is_floating_point()
                    else value
                )
                for key, value in record.items()
            }
        seed = stable_seed(self.seed, record["structure_id"], self.epoch, draw)
        generator = torch.Generator().manual_seed(seed)
        low, high = self.temperature
        # Explicit dtype keeps the RNG stream identical in spawned workers,
        # whose default dtype may differ from the training process.
        temperature = (
            low
            + (high - low)
            * torch.rand((), generator=generator, dtype=torch.float32).item()
        )
        velocities = sample_velocities(record["masses"], temperature, generator)
        center_index = record["center_index"]
        derivative = derivative_labels(
            velocities,
            record["edge_index"],
            record["d"],
            record["e"],
            record["w"],
            record["dw_dd"],
            record["edge_query"],
            len(center_index),
        )
        z = record["atomic_numbers"]
        query_species = torch.tensor(
            [self.mapper[int(a)] for a in record["query_z"]], dtype=torch.long
        )
        return GeometryGraph(
            pos=record["positions"].clone(),
            edge_index=record["edge_index"].clone(),
            shifts=record["shifts"].clone(),
            cell=record["cell"].clone().unsqueeze(0),
            pbc=record["pbc"].clone().unsqueeze(0),
            atomic_numbers=z.clone().reshape(-1, 1),
            atom_types=torch.tensor(
                [self.mapper[int(a)] for a in z], dtype=torch.long
            ).reshape(-1, 1),
            atomic_masses=record["masses"].clone().reshape(-1, 1),
            total_mass=record["masses"].sum().reshape(1),
            velocities=velocities,
            center_index=center_index.clone(),
            query_species=query_species,
            geometry_targets=torch.cat((record["static"], derivative), dim=-1),
            structure_id=record["structure_id"],
            velocity_seed=str(seed),
            sampling_temperature=torch.tensor([temperature]),
        )


def collate_geometry(graphs):
    return Batch.from_data_list(graphs)


class EdgeBudgetBatchSampler(Sampler):
    """Bound edge/node/query counts, including repeated velocity draws."""

    def __init__(
        self,
        dataset,
        max_edges=40000,
        max_nodes=2048,
        max_queries=8192,
        shuffle=True,
        seed=0,
    ):
        self.dataset = dataset
        self.budgets = (int(max_edges), int(max_nodes), int(max_queries))
        if min(self.budgets) <= 0:
            raise ValueError("Batch budgets must be positive")
        self.shuffle, self.seed = shuffle, seed
        self.epoch = 0
        for record in dataset.records:
            counts = (record["n_edges"], record["n_atoms"], record["n_queries"])
            if any(n > cap for n, cap in zip(counts, self.budgets)):
                raise ValueError(
                    f"Structure {record['structure_id']} exceeds batch budget: {counts}; increase budgets"
                )

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        order = np.arange(len(self.dataset))
        if self.shuffle:
            rng = np.random.default_rng(
                stable_seed(self.seed, "batch-order", self.epoch, 0)
            )
            # Shuffle shard order and samples within each shard. Global random
            # per-sample access would reload the same GPFS shards thousands of times.
            by_shard = {}
            for index in order:
                record = self.dataset.records[int(index) // self.dataset.draws]
                by_shard.setdefault(record["shard"], []).append(index)
            shard_names = list(by_shard)
            rng.shuffle(shard_names)
            chunks = []
            for name in shard_names:
                chunk = np.asarray(by_shard[name])
                rng.shuffle(chunk)
                chunks.append(chunk)
            order = np.concatenate(chunks)
        batch, used = [], [0, 0, 0]
        for index in order:
            record = self.dataset.records[int(index) // self.dataset.draws]
            counts = (record["n_edges"], record["n_atoms"], record["n_queries"])
            if batch and any(
                a + b > cap for a, b, cap in zip(used, counts, self.budgets)
            ):
                yield batch
                batch, used = [], [0, 0, 0]
            batch.append(int(index))
            used = [a + b for a, b in zip(used, counts)]
        if batch:
            yield batch

    def __len__(self):
        return sum(1 for _ in self)
