"""Analytic local geometry labels and their velocity-directional derivatives.

Lengths: Angstrom; velocities: Angstrom/fs; derivatives: 1/fs.
Ordering: C, P(3), Q(5), dC, dP(3), dQ(5).
Q uses e3nn's orthonormal real l=2 basis, not five Cartesian entries.
"""

from functools import lru_cache
import hashlib
import math

import torch
from e3nn.io import CartesianTensor

GROUP_SLICES = (
    slice(0, 1),
    slice(1, 4),
    slice(4, 9),
    slice(9, 10),
    slice(10, 13),
    slice(13, 18),
)
GROUP_NAMES = ("C", "P", "Q", "dC", "dP", "dQ")
LABEL_VERSION = "cpq-jvp-e3nn-v1"


def stable_seed(seed, structure_id, epoch, draw):
    key = f"{seed}|{structure_id}|{epoch}|{draw}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % (2**63 - 1)


def sample_velocities(masses, temperature, generator):
    """Conditional Maxwell velocities with zero total linear momentum."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    masses = masses.reshape(-1)
    if not torch.isfinite(masses).all() or (masses <= 0).any():
        raise ValueError("Atomic masses must be finite and positive")
    u = torch.randn((len(masses), 3), generator=generator, dtype=masses.dtype)
    u *= (8.314462618e-7 * temperature / masses).sqrt()[:, None]
    return u - (masses[:, None] * u).sum(0) / masses.sum()


@lru_cache(maxsize=1)
def _q_change_of_basis():
    # from_cartesian on nine basis matrices yields the 9 -> (0e + 2e) map.
    # Construct in float64 even when the model uses float32.
    tensor = CartesianTensor("ij=ji")
    basis = tensor.from_cartesian(torch.eye(9, dtype=torch.float64).reshape(9, 3, 3))
    if str(tensor) != "1x0e+1x2e":
        raise RuntimeError(f"Unexpected symmetric tensor irreps: {tensor}")
    return basis[:, 1:].contiguous()


def q_to_irreps(q):
    return q.reshape(-1, 9) @ _q_change_of_basis().to(q)


def edge_geometry(vectors, cutoff, sigma=None):
    if cutoff <= 0 or (sigma is not None and sigma <= 0):
        raise ValueError("cutoff and sigma must be positive")
    sigma = cutoff / 2 if sigma is None else sigma
    d = torch.linalg.vector_norm(vectors, dim=-1)
    if (d <= 1e-8).any():
        raise ValueError("Zero-length/duplicate-position edge")
    e = vectors / d[:, None]
    inside = d < cutoff
    fc = torch.where(inside, (1 + torch.cos(math.pi * d / cutoff)) / 2, 0.0)
    dfc = torch.where(
        inside, -math.pi / (2 * cutoff) * torch.sin(math.pi * d / cutoff), 0.0
    )
    gaussian = torch.exp(-d.square() / (2 * sigma**2))
    w = gaussian * fc
    dw_dd = gaussian * (dfc - d / sigma**2 * fc)
    return d, e, w, dw_dd


def query_layout(atomic_numbers, edge_index):
    """All (center, species-present-in-this-structure) pairs, including zeros."""
    z = atomic_numbers.reshape(-1)
    species, inverse = torch.unique(z, sorted=True, return_inverse=True)
    n_species = len(species)
    centers = torch.arange(len(z), device=z.device).repeat_interleave(n_species)
    query_z = species.repeat(len(z))
    edge_query = edge_index[0] * n_species + inverse[edge_index[1]]
    return centers, query_z, edge_query


def static_labels(e, w, edge_query, n_queries):
    eye = torch.eye(3, dtype=e.dtype, device=e.device)
    tensor = e[:, :, None] * e[:, None, :] - eye / 3
    values = torch.cat(
        (w[:, None], w[:, None] * e, q_to_irreps(w[:, None, None] * tensor)), dim=-1
    )
    return values.new_zeros((n_queries, 9)).index_add_(0, edge_query, values)


def derivative_labels(velocities, edge_index, d, e, w, dw_dd, edge_query, n_queries):
    v = velocities[edge_index[1]] - velocities[edge_index[0]]
    dd = (e * v).sum(-1)
    de = (v - e * dd[:, None]) / d[:, None]
    dw = dw_dd * dd
    eye = torch.eye(3, dtype=e.dtype, device=e.device)
    tensor = e[:, :, None] * e[:, None, :] - eye / 3
    dq = dw[:, None, None] * tensor + w[:, None, None] * (
        de[:, :, None] * e[:, None, :] + e[:, :, None] * de[:, None, :]
    )
    values = torch.cat(
        (dw[:, None], dw[:, None] * e + w[:, None] * de, q_to_irreps(dq)), dim=-1
    )
    return values.new_zeros((n_queries, 9)).index_add_(0, edge_query, values)
