"""Three-time geometry/kinematics supervision; future geometry is label-only."""
import numpy as np
import torch
from torch import nn
from ase import Atoms
from ase.neighborlist import primitive_neighbor_list

from .data import CachedGeometryDataset
from .geometry import edge_geometry, query_layout, static_labels, derivative_labels, GROUP_SLICES
from .model import GeometryPretrainingModel, SpeciesConditionedGeometryHead
from .train import center_weights

TEMPORAL_VERSION = 'ballistic-cpq-jvp-three-times-v1'


def moved_labels(positions, velocities, numbers, cell, pbc, cutoff, sigma, time_fs):
    """Rebuild *all* periodic image edges at the displaced geometry."""
    atoms = Atoms(numbers=numbers.cpu().reshape(-1).numpy(),
                  positions=(positions + time_fs * velocities).cpu().double().numpy(),
                  cell=cell.cpu().reshape(3, 3).double().numpy(),
                  pbc=pbc.cpu().reshape(3).numpy())
    atoms.wrap()
    src, dst, shifts = primitive_neighbor_list('ijS', atoms.pbc, atoms.cell.array,
                                              atoms.positions, cutoff, self_interaction=False)
    edges = torch.from_numpy(np.stack((src, dst))).long()
    vectors = torch.tensor(atoms.positions[dst] - atoms.positions[src] + shifts @ atoms.cell.array,
                           dtype=positions.dtype)
    d, e, w, dw = edge_geometry(vectors, cutoff, sigma)
    centers, _, edge_query = query_layout(numbers.reshape(-1), edges)
    static = static_labels(e, w, edge_query, len(centers))
    deriv = derivative_labels(velocities, edges, d, e, w, dw, edge_query, len(centers))
    labels = torch.cat((static, deriv), -1)
    if not torch.isfinite(labels).all():
        raise FloatingPointError('Non-finite future labels')
    return labels, float(d.min()) if len(d) else float('inf'), len(d)


class TemporalGeometryDataset(CachedGeometryDataset):
    def __init__(self, *args, times=(0., 5., 10.), **kwargs):
        super().__init__(*args, **kwargs)
        self.times = tuple(times)
        if len(self.times) != 3 or self.times[0] != 0 or not 0 < self.times[1] < self.times[2]:
            raise ValueError('Require three increasing times beginning at zero')

    def __getitem__(self, index):
        data = super().__getitem__(index)
        targets = [data.geometry_targets]
        record = self.record(int(index)//self.draws)
        minimum = [float(record['d'].min()) if len(record['d']) else float('inf')]
        edge_counts = [data.edge_index.shape[1]]
        for tau in self.times[1:]:
            labels, distance, count = moved_labels(
                data.pos, data.velocities, data.atomic_numbers, data.cell, data.pbc,
                self.manifest['cutoff'], self.manifest['sigma'], tau)
            targets.append(labels)
            minimum.append(distance)
            edge_counts.append(count)
        data.temporal_targets = torch.stack(targets, dim=1)  # [queries, time, 18]
        data.minimum_distances = torch.tensor([minimum], dtype=data.pos.dtype)
        data.future_edge_counts = torch.tensor([edge_counts], dtype=torch.long)
        data.maximum_displacement = (data.velocities.norm(dim=-1).max()*self.times[-1]).reshape(1)
        return data


class TimeSpeciesEmbedding(nn.Module):
    def __init__(self, species_embedding, dimension, time_scale):
        super().__init__()
        self.species = species_embedding
        self.time = nn.Sequential(nn.Linear(1, dimension), nn.SiLU(), nn.Linear(dimension, dimension))
        self.time_scale = time_scale

    def forward(self, pair):
        species, tau = pair
        return self.species(species) + self.time(tau[:, None]/self.time_scale)


class TimeConditionedHead(SpeciesConditionedGeometryHead):
    def __init__(self, irreps, species, dimension, time_scale):
        super().__init__(irreps, species, dimension)
        self.embedding = TimeSpeciesEmbedding(self.embedding, dimension, time_scale)

    def forward(self, features, centers, species, tau):
        times = features.new_full(species.shape, tau)
        return super().forward(features, centers, (species, times))


class TemporalGeometryModel(nn.Module):
    def __init__(self, config, dimension=32, times=(0., 5., 10.)):
        super().__init__()
        self.times = tuple(times)
        self.current = GeometryPretrainingModel(config, dimension)
        layer = self.current.backbone._int_out._modules[f"mp_layer_{config['num_mp_layers']-1}"]
        self.future = TimeConditionedHead(layer.irreps_out['node_features'],
                                          config['num_chem_elements'], dimension, self.times[-1])
        self._original_trainable = {n: p.requires_grad for n, p in self.current.named_parameters()}

    def freeze_current(self, frozen):
        for name, parameter in self.current.named_parameters():
            parameter.requires_grad_(self._original_trainable[name] and not frozen)

    def forward(self, data):
        # Only R0, Z, H, U and the original graph enter the backbone.
        features = self.current.backbone.forward_features(data).node_features
        result = [self.current.head(features, data.center_index, data.query_species)]
        result.extend(self.future(features, data.center_index, data.query_species, t) for t in self.times[1:])
        return torch.stack(result, dim=1)


def normalized_groups(prediction, target, scales, data):
    weight, count = center_weights(data)
    if count == 0:
        raise ValueError('No valid centers')
    groups = torch.stack([
        torch.stack([(((prediction[:, t, b]-target[:, t, b]/scales[t, k]).square().mean(-1))*weight).sum()/count
                     for k, b in enumerate(GROUP_SLICES)]) for t in range(3)])
    return groups, count


def combined(groups):
    return .2*groups[..., :3].mean(-1)+.8*groups[..., 3:].mean(-1)


class TemporalLoss(nn.Module):
    def __init__(self, scales, times):
        super().__init__()
        self.register_buffer('scales', scales.clone())
        self.register_buffer('times', torch.tensor(times))
        self.future_weight = 1.

    def forward(self, prediction, data):
        groups, count = normalized_groups(prediction, data.temporal_targets, self.scales, data)
        losses = combined(groups)
        return losses[0]+self.future_weight*losses[1:].mean(), groups, count

    def expanded_scales(self):
        return torch.cat([self.scales[:, k:k+1].expand(-1, b.stop-b.start)
                          for k, b in enumerate(GROUP_SLICES)], dim=1)

    @torch.no_grad()
    def baselines(self, prediction, data):
        scales = self.expanded_scales()
        raw = prediction[:, 0]*scales[0]
        values = {}
        for name, initial in [('predicted_taylor', raw), ('oracle_taylor', data.temporal_targets[:, 0])]:
            result = initial[:, None].expand(-1, 3, -1).clone()
            result[:, :, :9] += self.times[None, :, None]*initial[:, None, 9:]
            groups, _ = normalized_groups(result/scales[None], data.temporal_targets, self.scales, data)
            values[name] = combined(groups)
        return values


def initialize_optimizer(model, checkpoint, lr):
    """Migrate Adam state by verified parameter order; new head gets fresh state."""
    old = [p for p in model.current.parameters() if p.requires_grad]
    future = list(model.future.parameters())
    saved = checkpoint['optimizer_state_dict']
    if len(saved['param_groups']) != 1 or len(saved['param_groups'][0]['params']) != len(old):
        raise ValueError('Unexpected source Adam parameter ordering')
    settings = {k: v for k, v in saved['param_groups'][0].items() if k != 'params'}
    optimizer = torch.optim.AdamW([{'params': old, **settings}, {'params': future, 'lr': lr,
                                    'weight_decay': settings.get('weight_decay', 1e-5)}])
    for parameter, key in zip(old, saved['param_groups'][0]['params']):
        state = saved['state'].get(key, {})
        for name in ('exp_avg', 'exp_avg_sq'):
            if name in state and state[name].shape != parameter.shape:
                raise ValueError('Source optimizer shape mismatch')
        optimizer.state[parameter] = {k: v.to(parameter.device) if isinstance(v, torch.Tensor) and k != 'step' else v
                                      for k, v in state.items()}
    return optimizer
