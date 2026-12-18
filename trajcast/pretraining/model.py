"""Species-conditioned equivariant readout on the original TrajCast backbone."""

from copy import deepcopy
import math

import torch
from e3nn.o3 import Irreps
from torch import nn

from trajcast.model.models import EfficientTrajCastModel


class SpeciesConditionedGeometryHead(nn.Module):
    """Mix multiplicities only; every magnetic component shares its weights."""

    irreps_out = Irreps("0e + 1o + 2e + 0e + 1o + 2e")

    def __init__(self, irreps_in, num_species, embedding_dim=32):
        super().__init__()
        irreps_in = Irreps(irreps_in)
        self.multiplicities = []
        for ell, parity in ((0, 1), (1, -1), (2, 1)):
            indexes = []
            for (mul, irrep), block in zip(irreps_in, irreps_in.slices()):
                if (irrep.l, irrep.p) == (ell, parity):
                    indexes.extend(range(block.start, block.stop))
            if not indexes:
                raise ValueError(f"Backbone has no l={ell}, parity={parity} features")
            self.register_buffer(
                f"indexes_{ell}", torch.tensor(indexes, dtype=torch.long)
            )
            self.multiplicities.append(len(indexes) // (2 * ell + 1))
        self.embedding = nn.Embedding(num_species, embedding_dim)
        self.condition = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.SiLU(),
            nn.Linear(embedding_dim, 2 * sum(self.multiplicities) + 2),
        )

    def forward(self, features, center_index, query_species):
        conditioned = self.condition(self.embedding(query_species))
        outputs = [[], []]
        offset = 0
        for ell, multiplicity in enumerate(self.multiplicities):
            values = features[center_index][:, getattr(self, f"indexes_{ell}")]
            values = values.reshape(-1, multiplicity, 2 * ell + 1)
            weights = conditioned[:, offset : offset + 2 * multiplicity].reshape(
                -1, 2, multiplicity
            )
            mixed = torch.einsum("qcm,qkc->qkm", values, weights) / math.sqrt(
                multiplicity
            )
            for k in range(2):
                outputs[k].append(mixed[:, k])
            offset += 2 * multiplicity
        for k in range(2):
            outputs[k][0] = outputs[k][0] + conditioned[:, offset + k : offset + k + 1]
        return torch.cat([*outputs[0], *outputs[1]], dim=-1)


class GeometryPretrainingModel(nn.Module):
    """Predict RMS-normalized labels; MD output layers are neither run nor trained.

    The six training-set RMS values live in the training checkpoint. Multiply
    each output group by its RMS to reconstruct labels in physical units.
    """

    def __init__(self, config, embedding_dim=32):
        super().__init__()
        config = deepcopy(config)
        if config.get("o3_backend", "e3nn") != "e3nn":
            raise ValueError("Initial geometry pre-training supports the e3nn backend")
        if config.get("max_rotation_order", 0) < 2:
            raise ValueError("Geometry Q supervision requires max_rotation_order >= 2")
        self.backbone = EfficientTrajCastModel(config=config)
        for name in ("LinearCompression", "LinearReadOut"):
            self.backbone._int_out._modules[name].requires_grad_(False)
        last = self.backbone._int_out._modules[
            f"mp_layer_{config['num_mp_layers'] - 1}"
        ]
        self.head = SpeciesConditionedGeometryHead(
            last.irreps_out["node_features"], config["num_chem_elements"], embedding_dim
        )

    def forward(self, data):
        features = self.backbone.forward_features(data).node_features
        return self.head(features, data.center_index, data.query_species)

    def backbone_state_dict(self):
        """Only transferable learned tensors; MD readout and dataset buffers excluded."""
        return {
            name: value.detach().cpu()
            for name, value in self.backbone.state_dict().items()
            if name.startswith(("_encoding.", "_int_out."))
            and not name.startswith(
                (
                    "_encoding.Normalization.",
                    "_int_out.LinearCompression.",
                    "_int_out.LinearReadOut.",
                )
            )
            and not name.endswith("avg_num_neighbors")
        }


def load_pretrained_backbone(model, checkpoint, atom_type_mapper, cutoff=None):
    """Strict, auditable transfer into a fresh EfficientTrajCastModel.

    Keep downstream target RMS, conservation, MD readout and neighbor normalization.
    All transferred shapes and the complete element order must match.
    """
    expected_mapper = {
        int(k): int(v) for k, v in checkpoint["atom_type_mapper"].items()
    }
    if {int(k): int(v) for k, v in atom_type_mapper.items()} != expected_mapper:
        raise ValueError("Pre-training and downstream element mappings differ")
    source_config = checkpoint["model_config"]
    if cutoff is not None and cutoff != model.config["edge_cutoff"]:
        raise ValueError("Requested cutoff differs from the downstream model cutoff")
    cutoff = model.config["edge_cutoff"]
    if cutoff != source_config["edge_cutoff"]:
        raise ValueError("Pre-training and downstream cutoffs differ")
    for key in (
        "o3_backend",
        "vel_max",
        "num_vel_rbf",
        "num_edge_rbf",
        "num_edge_poly_cutoff",
        "max_rotation_order",
        "num_hidden_channels",
        "num_mp_layers",
        "units",
        "edge_mlp_kwargs",
        "vel_mlp_kwargs",
        "nl_gate_kwargs",
    ):
        if model.config.get(key) != source_config.get(key):
            raise ValueError(f"Incompatible downstream configuration: {key}")
    state = model.state_dict()
    source = checkpoint["backbone_state_dict"]
    expected = {
        key
        for key in state
        if key.startswith(("_encoding.", "_int_out."))
        and not key.startswith(
            (
                "_encoding.Normalization.",
                "_int_out.LinearCompression.",
                "_int_out.LinearReadOut.",
            )
        )
        and not key.endswith("avg_num_neighbors")
    }
    if set(source) != expected:
        raise ValueError(
            f"Backbone keys differ: missing={expected - set(source)}, extra={set(source) - expected}"
        )
    for key, value in source.items():
        if state[key].shape != value.shape:
            raise ValueError(
                f"Incompatible shape for {key}: {state[key].shape} vs {value.shape}"
            )
    state.update(source)
    model.load_state_dict(state, strict=True)
    return {
        "loaded_keys": sorted(source),
        "reset_keys": sorted(set(state) - set(source)),
        "loaded_tensor_elements": sum(t.numel() for t in source.values()),
    }
