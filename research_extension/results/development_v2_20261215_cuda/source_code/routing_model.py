"""Differentiable FIGRET architecture and routing metrics, with variable path counts.

Tensor contract: B=batch, C=commodities, P=paths, E=directed edges.
weights/splits [B,P], demands [B,C], incidence [P,E], path_commodity [P],
capacities [E], optima [B], and training_std [C]. Incidence is dense or sparse.
No dataset reading, model selection, or experiment execution occurs on import.
"""
from __future__ import annotations

import copy
import math

import torch
from torch import nn


class RoutingMLP(nn.Module):
    """FIGRET's flattened-history Linear/ReLU stack and sigmoid path weights.

    hidden_layers counts actual hidden layers (unlike upstream num_layer, which
    counts additional hidden layers). Output is unnormalized: call normalize_splits.
    """

    def __init__(self, input_dim, output_dim, width=128, hidden_layers=4):
        super().__init__()
        if any(not isinstance(v, int) or isinstance(v, bool) or v < 1
               for v in (input_dim, output_dim, width, hidden_layers)):
            raise ValueError('network dimensions and hidden_layers must be positive integers')
        layers = []
        previous = input_dim
        for _ in range(hidden_layers):
            layers.extend([nn.Linear(previous, width), nn.ReLU()])
            previous = width
        layers.extend([nn.Linear(previous, output_dim), nn.Sigmoid()])
        self.flatten = nn.Flatten(start_dim=1)
        self.net = nn.Sequential(*layers)

    def forward(self, histories):
        return self.net(self.flatten(histories))


class RoutingGate(nn.Module):
    """Established two-hidden-layer history gate, not novelty by architecture name."""

    def __init__(self, input_dim, width=32):
        super().__init__()
        if any(not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in (input_dim, width)):
            raise ValueError('gate dimensions must be positive integers')
        self.flatten = nn.Flatten(start_dim=1)
        self.net = nn.Sequential(nn.Linear(input_dim,width),nn.ReLU(),
                                 nn.Linear(width,width),nn.ReLU(),nn.Linear(width,1),nn.Sigmoid())
        nn.init.constant_(self.net[-2].bias,-4.)

    def forward(self, histories):
        return self.net(self.flatten(histories))


class GatedRoutingPolicy(nn.Module):
    """History-gated convex path-share mixture with exact teacher initialization.

    Owns frozen copies of teacher/risk networks, preserving caller parameter
    flags. forward(X) returns normalized [B,P] shares. A projected scalar scale
    in [0,1] multiplies the sigmoid gate, starting at exactly zero. The training
    driver must call project_parameters() after each optimizer step, so a
    negative unconstrained scale cannot become stuck behind clamp's zero gradient.
    This is a policy parameterization, not an unseen mean-safety guarantee.
    """

    def __init__(self, teacher, risk, path_commodity, n_commodities, input_dim):
        super().__init__()
        if path_commodity.ndim != 1:
            raise ValueError('path_commodity must be a vector')
        _mapping(path_commodity,path_commodity.numel(),n_commodities,path_commodity.device)
        self.teacher = copy.deepcopy(teacher)
        self.risk = copy.deepcopy(risk)
        for model in (self.teacher,self.risk):
            model.requires_grad_(False)
            model.eval()
        self.register_buffer('path_commodity',path_commodity.detach().clone())
        self.n_commodities = n_commodities
        self.gate = RoutingGate(input_dim)
        self.gate_scale = nn.Parameter(torch.tensor(0.))

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        self.risk.eval()
        return self

    @torch.no_grad()
    def project_parameters(self):
        self.gate_scale.clamp_(0.,1.)

    def forward(self, histories):
        with torch.no_grad():
            teacher = normalize_splits(self.teacher(histories),self.path_commodity,self.n_commodities)
            risk = normalize_splits(self.risk(histories),self.path_commodity,self.n_commodities)
        # Torch versions differ on clamp's boundary derivative (2.15 gives
        # zero at exactly zero). Select the identity on the CLOSED feasible
        # interval so the projected scalar can leave its exact-zero fallback.
        scale = torch.where((self.gate_scale >= 0.) & (self.gate_scale <= 1.),
                            self.gate_scale,self.gate_scale.clamp(0.,1.))
        amount = scale * self.gate(histories)
        return teacher + amount * (risk-teacher)


def _mapping(path_commodity, paths, n_commodities, device):
    if not isinstance(n_commodities, int) or isinstance(n_commodities, bool) or n_commodities < 1:
        raise ValueError('n_commodities must be a positive integer')
    if path_commodity.ndim != 1 or path_commodity.shape[0] != paths:
        raise ValueError('path_commodity must have shape [paths]')
    if path_commodity.dtype != torch.long:
        raise ValueError('path_commodity must be torch.int64')
    if path_commodity.device != device:
        raise ValueError('path_commodity must be on the same device as routing weights')
    if paths < 1 or bool((path_commodity < 0).any()) or bool((path_commodity >= n_commodities).any()):
        raise ValueError('path_commodity contains an invalid commodity index')
    if bool((torch.bincount(path_commodity, minlength=n_commodities) == 0).any()):
        raise ValueError('every commodity must have at least one candidate path')


def normalize_splits(weights, path_commodity, n_commodities):
    """Positive per-commodity shares [B,P] using differentiable scatter sums.

    A tiny additive floor also gives a defined uniform split for an all-zero
    commodity. Valid neural sigmoid outputs are already strictly nonnegative.
    """
    if weights.ndim != 2 or not weights.is_floating_point() or not weights.shape[0]:
        raise ValueError('weights must be a nonempty floating tensor [batch, paths]')
    _mapping(path_commodity, weights.shape[1], n_commodities, weights.device)
    if not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()):
        raise ValueError('weights must be finite and nonnegative')
    positive = weights + max(1e-16, torch.finfo(weights.dtype).tiny)
    index = path_commodity.unsqueeze(0).expand(weights.shape[0], -1)
    totals = torch.zeros((weights.shape[0], n_commodities),
                         dtype=weights.dtype, device=weights.device).scatter_add(1, index, positive)
    return positive / totals.gather(1, index)


def edge_utilizations(splits, demands, incidence, path_commodity, capacities):
    """Return actual edge utilizations [B,E], before maximum or normalization.

    Sum path flows on each edge; never average path congestion or mix scalar
    maximum-utilization values when evaluating a routing-share mixture.
    """
    if splits.ndim != 2 or demands.ndim != 2 or splits.shape[0] != demands.shape[0]:
        raise ValueError('splits [B,P] and demands [B,C] must have matching batches')
    if not splits.is_floating_point() or not demands.is_floating_point():
        raise ValueError('splits and demands must be floating tensors')
    _mapping(path_commodity, splits.shape[1], demands.shape[1], splits.device)
    if capacities.ndim != 1 or incidence.ndim != 2 or tuple(incidence.shape) != (splits.shape[1], capacities.numel()):
        raise ValueError('incidence must be [paths, edges] and capacities [edges]')
    if not capacities.numel() or not bool(torch.isfinite(capacities).all()) or bool((capacities <= 0).any()):
        raise ValueError('capacities must be a nonempty positive finite vector')
    if not bool(torch.isfinite(demands).all()) or bool((demands < 0).any()):
        raise ValueError('demands must be finite and nonnegative')
    if not bool(torch.isfinite(splits).all()) or bool((splits < 0).any()):
        raise ValueError('splits must be finite and nonnegative')
    for value in (demands, incidence, capacities):
        if value.device != splits.device or value.dtype != splits.dtype:
            raise ValueError('splits, demands, incidence and capacities must share dtype and device')
    path_flows = splits * demands.index_select(1, path_commodity)
    if incidence.layout == torch.strided:
        edge_flows = path_flows @ incidence
    else:
        edge_flows = torch.sparse.mm(incidence.transpose(0, 1), path_flows.transpose(0, 1)).transpose(0, 1)
    return edge_flows / capacities.unsqueeze(0)


def normalized_losses(splits, demands, incidence, path_commodity, capacities, optima):
    """Per-snapshot normalized maximum link utilization [B].

    Positive offline optima are training/evaluation labels, not network inputs.
    """
    if optima.ndim != 1 or optima.shape[0] != splits.shape[0]:
        raise ValueError('optima must have one value per snapshot')
    if not bool(torch.isfinite(optima).all()) or bool((optima <= 0).any()):
        raise ValueError('optima must be positive and finite')
    if optima.device != splits.device or optima.dtype != splits.dtype:
        raise ValueError('optima must share routing dtype and device')
    return edge_utilizations(splits, demands, incidence, path_commodity, capacities).amax(dim=1) / optima


def fractional_cvar(values, beta=0.9):
    """Exact upper-tail empirical CVaR scalar, including fractional boundaries.

    values must be [B]. Sorting is piecewise differentiable; ties admit a valid
    subgradient but have no unique classical gradient.
    """
    if values.ndim != 1 or not values.numel() or not values.is_floating_point():
        raise ValueError('values must be a nonempty floating vector')
    if not bool(torch.isfinite(values).all()):
        raise ValueError('values must be finite')
    if not math.isfinite(beta) or not 0 <= beta < 1:
        raise ValueError('beta must satisfy 0 <= beta < 1')
    size = (1.0 - float(beta)) * values.numel()
    whole = int(math.floor(size))
    fraction = size - whole
    ordered = values.sort(descending=True).values
    total = ordered[:whole].sum()
    if fraction > 0 and whole < values.numel():
        total = total + fraction * ordered[whole]
    return total / size


def pair_penalty(splits, path_commodity, n_commodities, training_std):
    """Fixed-scale FIGRET-style pair regularizer, scalar mean over [B,C].

    Each commodity contributes training_std[c] times its maximum path share.
    Scale is the fixed mean training standard deviation (floor 1e-12). This
    matches the controlled local variant, not the detached released-style loss.
    """
    if splits.ndim != 2 or not splits.is_floating_point() or not splits.shape[0]:
        raise ValueError('splits must be nonempty [batch, paths] floating tensor')
    _mapping(path_commodity, splits.shape[1], n_commodities, splits.device)
    if training_std.shape != (n_commodities,) or training_std.dtype != splits.dtype or training_std.device != splits.device:
        raise ValueError('training_std must be [commodities], with routing dtype and device')
    if not bool(torch.isfinite(training_std).all()) or bool((training_std < 0).any()):
        raise ValueError('training_std must be finite and nonnegative')
    index = path_commodity.unsqueeze(0).expand(splits.shape[0], -1)
    initial = torch.zeros((splits.shape[0], n_commodities), dtype=splits.dtype, device=splits.device)
    maxima = initial.scatter_reduce(1, index, splits, reduce='amax', include_self=True)
    return (maxima * training_std.unsqueeze(0)).mean() / training_std.mean().clamp_min(1e-12)
