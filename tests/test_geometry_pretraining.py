"""Scientific invariants, batching, MD compatibility and strict weight transfer."""

from copy import deepcopy
import json

from ase import Atoms
from e3nn import o3
import numpy as np
import pytest
import torch

from trajcast.model.models import EfficientTrajCastModel
from trajcast.pretraining.data import (
    CachedGeometryDataset,
    collate_geometry,
    EdgeBudgetBatchSampler,
)
from trajcast.pretraining.geometry import (
    LABEL_VERSION,
    derivative_labels,
    edge_geometry,
    query_layout,
    sample_velocities,
    static_labels,
)
from trajcast.pretraining.model import (
    GeometryPretrainingModel,
    load_pretrained_backbone,
)
from trajcast.pretraining.prepare import prepare_atoms
from trajcast.pretraining.train import GeometryLoss, estimate_scales


@pytest.fixture(autouse=True)
def precision():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.manual_seed(7)
    yield
    torch.set_default_dtype(previous)


def labels(positions, velocities, z, edge_index, shifts, cutoff=4.0):
    r = positions[edge_index[1]] - positions[edge_index[0]] + shifts
    d, e, w, dw = edge_geometry(r, cutoff)
    center, _, edge_query = query_layout(z, edge_index)
    static = static_labels(e, w, edge_query, len(center))
    derivative = derivative_labels(
        velocities, edge_index, d, e, w, dw, edge_query, len(center)
    )
    return static, derivative


def geometry_example():
    positions = torch.tensor([[0.02, 0.2, 0.3], [2.0, 0.4, 0.6], [0.5, 1.8, 0.7]])
    z = torch.tensor([8, 14, 8])
    edges = torch.tensor([[0, 0, 1, 1, 2, 2, 0, 1], [1, 2, 0, 2, 0, 1, 1, 0]])
    shifts = torch.zeros((edges.shape[1], 3))
    shifts[-2, 0] = -3.0
    shifts[-1, 0] = 3.0
    velocities = torch.randn((3, 3)) * 0.004
    return positions, velocities, z, edges, shifts


def test_directional_derivatives_and_velocity_identities():
    r, u, z, edges, shifts = geometry_example()
    static, derivative = labels(r, u, z, edges, shifts)
    h = 0.01
    plus, _ = labels(r + h * u, u, z, edges, shifts)
    minus, _ = labels(r - h * u, u, z, edges, shifts)
    torch.testing.assert_close(
        derivative, (plus - minus) / (2 * h), atol=1e-9, rtol=1e-6
    )
    zero, reverse = labels(r, -u, z, edges, shifts)
    torch.testing.assert_close(static, zero)
    torch.testing.assert_close(derivative, -reverse)
    _, boosted = labels(r, u + torch.tensor([0.01, -0.02, 0.03]), z, edges, shifts)
    torch.testing.assert_close(derivative, boosted)
    v = torch.randn_like(u) * 0.002
    _, d_v = labels(r, v, z, edges, shifts)
    _, d_sum = labels(r, u + v, z, edges, shifts)
    torch.testing.assert_close(d_sum, derivative + d_v)
    _, scaled = labels(r, 3 * u, z, edges, shifts)
    torch.testing.assert_close(scaled, 3 * derivative)


@pytest.mark.parametrize("reflect", [False, True])
def test_labels_rotation_reflection_and_permutation(reflect):
    r, u, z, edges, shifts = geometry_example()
    static, derivative = labels(r, u, z, edges, shifts)
    rotation = o3.rand_matrix()
    if reflect:
        rotation = -rotation
    representation = o3.Irreps("0e+1o+2e").D_from_matrix(rotation)
    actual_static, actual_derivative = labels(
        r @ rotation.T, u @ rotation.T, z, edges, shifts @ rotation.T
    )
    torch.testing.assert_close(
        actual_static, static @ representation.T, atol=1e-7, rtol=1e-6
    )
    torch.testing.assert_close(
        actual_derivative, derivative @ representation.T, atol=1e-9, rtol=1e-6
    )
    permutation = torch.tensor([2, 0, 1])
    inverse = torch.argsort(permutation)
    perm_static, perm_derivative = labels(
        r[permutation], u[permutation], z[permutation], inverse[edges], shifts
    )
    torch.testing.assert_close(
        perm_static.reshape(3, 2, 9), static.reshape(3, 2, 9)[permutation]
    )
    torch.testing.assert_close(
        perm_derivative.reshape(3, 2, 9), derivative.reshape(3, 2, 9)[permutation]
    )


def test_periodic_self_images_supercell_and_crossing_boundary():
    atom = Atoms("Si", positions=[[0.0, 0.0, 0.0]], cell=[3.0, 3.0, 3.0], pbc=True)
    primitive = prepare_atoms(atom, "one", cutoff=3.2, min_atoms=1)
    assert primitive["edge_index"].shape[1] == 6
    assert (primitive["edge_index"][0] == primitive["edge_index"][1]).all()
    d = derivative_labels(
        torch.zeros((1, 3), dtype=torch.float32),
        primitive["edge_index"],
        primitive["d"],
        primitive["e"],
        primitive["w"],
        primitive["dw_dd"],
        primitive["edge_query"],
        len(primitive["center_index"]),
    )
    assert torch.count_nonzero(d) == 0
    expanded = prepare_atoms(atom, "eight", cutoff=3.2, min_atoms=8)
    assert len(expanded["positions"]) == 8
    u = sample_velocities(expanded["masses"], 300.0, torch.Generator().manual_seed(123))
    d = derivative_labels(
        u,
        expanded["edge_index"],
        expanded["d"],
        expanded["e"],
        expanded["w"],
        expanded["dw_dd"],
        expanded["edge_query"],
        len(expanded["center_index"]),
    )
    assert d.abs().max() > 1e-5
    assert torch.sum(expanded["masses"][:, None] * u, 0).abs().max() < 1e-6
    wrapped = Atoms(
        "SiO",
        positions=[[0.00001, 0.2, 0.3], [2.1, 1.2, 0.7]],
        cell=[4.0, 4.0, 4.0],
        pbc=True,
    )
    record = prepare_atoms(wrapped, "boundary", cutoff=3.5, min_atoms=1)
    velocities = torch.tensor(
        [[-0.005, 0.001, 0.0], [0.005, -0.001, 0.0]], dtype=torch.float32
    )
    analytic = derivative_labels(
        velocities,
        record["edge_index"],
        record["d"],
        record["e"],
        record["w"],
        record["dw_dd"],
        record["edge_query"],
        len(record["center_index"]),
    )
    changed = []
    for direction in (1, -1):
        displaced = wrapped.copy()
        displaced.positions += direction * 0.1 * velocities.numpy()
        changed.append(
            prepare_atoms(displaced, "boundary", cutoff=3.5, min_atoms=1)["static"]
        )
    torch.testing.assert_close(
        analytic, (changed[0] - changed[1]) / 0.2, atol=2e-6, rtol=2e-3
    )


def write_cache(path):
    records = [
        prepare_atoms(
            Atoms(
                "SiO",
                positions=[[0.0, 0.0, 0.0], [1.6, 0.2, 0.1]],
                cell=[4.0, 4.0, 4.0],
                pbc=True,
            ),
            "binary",
            cutoff=3.5,
            min_atoms=1,
        ),
        prepare_atoms(
            Atoms(
                "O2",
                positions=[[0.0, 0.0, 0.0], [1.4, 0.2, 0.1]],
                cell=[4.0, 4.0, 4.0],
                pbc=True,
            ),
            "single-species",
            cutoff=3.5,
            min_atoms=1,
        ),
    ]
    torch.save(records, path / "shard.pt")
    info = [
        {
            "shard": "shard.pt",
            "offset": i,
            "structure_id": r["structure_id"],
            "n_atoms": len(r["positions"]),
            "n_edges": r["edge_index"].shape[1],
            "n_queries": len(r["center_index"]),
        }
        for i, r in enumerate(records)
    ]
    manifest = {
        "label_version": LABEL_VERSION,
        "atom_type_mapper": {8: 0, 14: 1},
        "splits": {"train": {"records": info}, "val": {"records": info}},
        "cutoff": 3.5,
        "units": {"length": "Angstrom", "time": "fs", "mass": "amu"},
    }
    (path / "manifest.json").write_text(json.dumps(manifest))
    return CachedGeometryDataset(path, "train", draws=2, seed=17)


def tiny_config():
    return {
        "num_chem_elements": 2,
        "edge_cutoff": 3.5,
        "num_edge_rbf": 4,
        "num_edge_poly_cutoff": 6,
        "vel_max": 0.04,
        "num_vel_rbf": 4,
        "max_rotation_order": 2,
        "num_hidden_channels": 8,
        "num_mp_layers": 2,
        "avg_num_neighbors": 10.0,
        "o3_backend": "e3nn",
        "units": "real",
        "edge_mlp_kwargs": {"n_neurons": [8], "activation": "silu"},
        "vel_mlp_kwargs": {"n_neurons": [8], "activation": "silu"},
        "conserve_ang_mom": False,
        "net_lin_mom": [0.0, 0.0, 0.0],
        "net_ang_mom": [0.0, 0.0, 0.0],
    }


def test_reproducible_online_labels_and_mixed_species_batch(tmp_path):
    dataset = write_cache(tmp_path)
    first = dataset[0]
    torch.testing.assert_close(first.velocities, dataset[0].velocities)
    assert not torch.equal(first.velocities, dataset[1].velocities)
    dataset.set_epoch(1)
    assert not torch.equal(first.velocities, dataset[0].velocities)
    batch = collate_geometry([dataset[0], dataset[2]])
    assert batch.geometry_targets.shape == (6, 18)
    assert batch.center_index.tolist() == [0, 0, 1, 1, 2, 3]
    assert batch.query_species.tolist() == [0, 1, 0, 1, 0, 0]
    sampler = EdgeBudgetBatchSampler(dataset, max_edges=100, max_nodes=2, max_queries=4)
    indices = list(sampler)
    assert sorted(index for part in indices for index in part) == list(
        range(len(dataset))
    )
    assert len(indices) == len(dataset)
    # DataLoader worker assignment must not change any velocity draw.
    from torch.utils.data import DataLoader

    serial = list(
        DataLoader(dataset, batch_size=1, collate_fn=collate_geometry, num_workers=0)
    )
    workers = list(
        DataLoader(
            dataset,
            batch_size=1,
            collate_fn=collate_geometry,
            num_workers=2,
            multiprocessing_context="spawn",
            timeout=120,
        )
    )
    for a, b in zip(serial, workers):
        torch.testing.assert_close(a.geometry_targets, b.geometry_targets)


def test_head_equivariance_gradients_overfit_and_transfer(tmp_path):
    dataset = write_cache(tmp_path)
    scales, _ = estimate_scales(dataset, 2)
    batch = collate_geometry([dataset[0], dataset[2]])
    # Cached tensors are float32, matching the original TrajCast tensor mixers.
    torch.set_default_dtype(torch.float32)
    config = tiny_config()
    model = GeometryPretrainingModel(config, embedding_dim=8)
    first = model(batch.clone())
    assert first.shape == (6, 18)
    rotation = o3.rand_matrix()
    transformed = batch.clone()
    transformed.pos = transformed.pos @ rotation.T
    transformed.shifts = transformed.shifts @ rotation.T
    transformed.velocities = transformed.velocities @ rotation.T
    actual = model(transformed)
    matrix = model.head.irreps_out.D_from_matrix(rotation)
    torch.testing.assert_close(actual, first @ matrix.T, atol=2e-5, rtol=1e-4)
    criterion = GeometryLoss(scales.float())
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=0.01
    )
    start = criterion(first, batch)[0].item()
    for _ in range(35):
        optimizer.zero_grad()
        loss, _, _ = criterion(model(batch.clone()), batch)
        loss.backward()
        optimizer.step()
    assert loss.item() < start * 0.8
    assert (
        model.backbone._encoding.VelocityNormEncoding.element_tp.weight.grad.abs().sum()
        > 0
    )
    assert model.backbone._int_out.LinearCompression.linear.weight.grad is None
    target = EfficientTrajCastModel(config=deepcopy(config))
    readout = target._int_out.LinearReadOut.linear.weight.detach().clone()
    checkpoint = {
        "backbone_state_dict": model.backbone_state_dict(),
        "model_config": config,
        "atom_type_mapper": {8: 0, 14: 1},
    }
    audit = load_pretrained_backbone(target, checkpoint, dataset.mapper)
    assert audit["loaded_tensor_elements"] > 0
    torch.testing.assert_close(target._int_out.LinearReadOut.linear.weight, readout)
    for key, value in checkpoint["backbone_state_dict"].items():
        torch.testing.assert_close(target.state_dict()[key], value)
    with pytest.raises(ValueError, match="mappings"):
        load_pretrained_backbone(target, checkpoint, {14: 0, 8: 1})
    # Original MD forward must equal its previous encoding -> all layers -> constraints path.
    md_data = batch.clone()
    md_data.displacements = torch.randn_like(md_data.velocities) * 0.01
    md_data.update_velocities = md_data.velocities.clone()
    expected = md_data.clone()
    expected.compute_edge_vectors()
    expected = target._encoding(expected)
    expected.node_features = torch.cat(
        (
            expected.atom_type_embedding,
            expected.velocities_norm_embedding,
            expected.sh_embedding_velocities[:, 1:],
        ),
        dim=1,
    )
    expected = target._int_out(expected)
    expected = target._conservation(expected)
    actual = target(md_data.clone())
    torch.testing.assert_close(actual.target, expected.target, atol=0.0, rtol=0.0)
