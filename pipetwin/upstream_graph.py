"""Frozen masked graph inference; current target values are never inputs."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from .upstream_common import example_weights

NODE_FEATURES = ['nominal_wall_mm', 'reference_wall_mm', 'diameter_mm', 'segment_length_m', 'low_point_m', 'abs_slope', 'slope_signed', 'relief_m', 'profile_missing', 'state_wall_mm', 'state_observed', 'state_support', 'state_history_loss_fraction', 'prev_count', 'prev_cluster_count', 'temperature_mean_c', 'watercut_mean', 'velocity_mean', 'history_coverage', 'temperature_coverage', 'age_years', 'horizon_years']

def graph_edges(frame, radius_m=20.0):
    """Local directed edges, with no wraparound, cross-pipe or wall-block links."""
    sources, destinations, features = ([], [], [])
    for indices in frame.groupby('example_id', sort=False).indices.values():
        group = frame.iloc[indices]
        order = np.argsort(group.center_m.to_numpy(float), kind='stable')
        indices = indices[order]
        group = frame.iloc[indices]
        position = group.center_m.to_numpy(float)
        wall = group.reference_wall_mm.to_numpy(float)
        height = group.height_relative_m.to_numpy(float)
        height = np.nan_to_num(height)
        blocks = np.cumsum(np.r_[True, np.abs(np.diff(wall)) > 0.5])
        for i in range(len(group)):
            delta = position - position[i]
            eligible = (np.abs(delta) <= radius_m) & (blocks == blocks[i])
            eligible[i] = False
            for j in np.flatnonzero(eligible):
                sources.append(indices[j])
                destinations.append(indices[i])
                features.append([delta[j] / 10.0, abs(delta[j]) / 10.0, (height[j] - height[i]) / 10.0, (wall[j] - wall[i]) / 8.0])
    return (np.asarray(sources, dtype=np.int64), np.asarray(destinations, dtype=np.int64), np.asarray(features, dtype=np.float32).reshape(-1, 4))

@dataclass
class NodeScaling:
    columns: list
    median: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    active: np.ndarray
    minimum: np.ndarray
    maximum: np.ndarray
    clip_to_train: bool = False

    @classmethod
    def fit(cls, frame, physical=False, clip_to_train=False, columns=None):
        columns = list(columns) if columns is not None else [c for c in NODE_FEATURES if not physical or c not in {'age_years', 'horizon_years'}]
        values = frame[columns].astype(float).replace([np.inf, -np.inf], np.nan)
        median = values.median().fillna(0).to_numpy(float)
        values = np.where(np.isfinite(values), values, median)
        weights = example_weights(frame)
        center = np.average(values, axis=0, weights=weights)
        variance = np.average((values - center) ** 2, axis=0, weights=weights)
        active = np.ptp(values, axis=0) > 1e-06
        scale = np.maximum(np.sqrt(variance), 0.1)
        return cls(columns, median, center, scale, active, values.min(axis=0), values.max(axis=0), clip_to_train)

    def transform(self, frame):
        values = frame[self.columns].to_numpy(float)
        values = np.where(np.isfinite(values), values, self.median)
        if self.clip_to_train:
            values = np.minimum(np.maximum(values, self.minimum), self.maximum)
        scaled = (values - self.center) / self.scale
        scaled[:, ~self.active] = 0.0
        return np.clip(scaled, -10.0, 10.0).astype(np.float32)

class PipeGraph(nn.Module):

    def __init__(self, n_features, width=32, layers=2, physical=False, residual_limit=None):
        super().__init__()
        self.physical = physical
        self.residual_limit = residual_limit
        self.encoder = nn.Sequential(nn.Linear(n_features, width), nn.SiLU())
        self.messages = nn.ModuleList([nn.Sequential(nn.Linear(2 * width + 4, width), nn.SiLU(), nn.Linear(width, width)) for _ in range(layers)])
        self.updates = nn.ModuleList([nn.Sequential(nn.Linear(2 * width, width), nn.SiLU()) for _ in range(layers)])
        self.head = nn.Linear(width, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, 0.0 if residual_limit is not None else -1.25 if physical else 1.25)

    def forward(self, nodes, sources, destinations, edge_features, anchor, exposure):
        hidden = self.encoder(nodes)
        for message, update in zip(self.messages, self.updates):
            aggregate = torch.zeros_like(hidden)
            count = torch.zeros((len(hidden), 1), dtype=hidden.dtype, device=hidden.device)
            if len(sources):
                messages = message(torch.cat([hidden[sources], hidden[destinations], edge_features], dim=1))
                aggregate.index_add_(0, destinations, messages)
                count.index_add_(0, destinations, torch.ones((len(sources), 1), device=hidden.device))
            hidden = hidden + update(torch.cat([hidden, aggregate / count.clamp(min=1.0)], dim=1))
        raw = self.head(hidden).squeeze(-1)
        if self.residual_limit is not None:
            return self.residual_limit * torch.tanh(raw)
        positive = F.softplus(raw)
        loss = positive * exposure if self.physical else positive
        return torch.clamp(anchor - loss, min=0.0)
GEOMETRY = ['nominal_wall_mm', 'reference_wall_mm', 'diameter_mm', 'segment_length_m', 'low_point_m', 'abs_slope', 'slope_signed', 'relief_m', 'profile_missing']

def reconstruction_inputs(frame, observations, visible, scaling, topology='local', radius_m=20.0, relative=False, junctions=False, vector_geometry=False):
    observations = np.asarray(observations, float)
    if junctions or vector_geometry:
        raise ValueError('Unsupported topology in released replay')
    visible = np.asarray(visible, bool) & np.isfinite(observations)
    centers = np.zeros(len(frame))
    for indices in frame.groupby('example_id', sort=False).indices.values():
        values = observations[indices][visible[indices]]
        fallback = 1.0 if relative else frame.iloc[indices].reference_wall_mm.median()
        centers[indices] = np.median(values) if len(values) else fallback
    residual = np.where(visible, observations - centers, 0.0)
    unit = 0.05 if relative else 0.5
    nodes = np.column_stack([scaling.transform(frame), residual / unit, visible.astype(float)]).astype(np.float32)
    source, destination, edge = graph_edges(frame, radius_m)
    if topology == 'self_only':
        source = destination = np.arange(len(frame), dtype=np.int64)
        edge = np.zeros((len(frame), 4), dtype=np.float32)
    placeholders = torch.zeros(len(frame), dtype=torch.float32)
    inputs = (torch.from_numpy(nodes), torch.from_numpy(source), torch.from_numpy(destination), torch.from_numpy(edge), placeholders, placeholders)
    return (inputs, centers)

def inference_queries(frame, past, pairs=0):
    """Queries cover every node; each queried value is absent from its inputs.

    Random pairs use a coordinate-sorted, per-example reset RNG, so row order
    or the presence of unrelated examples cannot change a pipe's masks.
    """
    if not pairs:
        query = frame.segment_id.to_numpy(int) % 2 == 0
        return [query, ~query]
    queries = []
    for repeat in range(pairs):
        query = np.zeros(len(frame), dtype=bool)
        for indices in frame.groupby('example_id', sort=False).indices.values():
            order = np.argsort(frame.iloc[indices].segment_id.to_numpy(int), kind='stable')
            ordered = indices[order]
            observed = np.isfinite(past[ordered])
            rng = np.random.default_rng(814 + repeat)
            for subset in (ordered[observed], ordered[~observed]):
                permuted = rng.permutation(subset)
                query[permuted[:len(permuted) // 2]] = True
        queries.extend([query, ~query])
    return queries

class NoiseReconstructor:

    def __init__(self, train, seed, variant='control', epochs=150):
        if variant != 'augment':
            raise ValueError('Only the released augment checkpoint is supported')
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.seed, self.variant, self.epochs = (seed, variant, epochs)
        self.scaling = NodeScaling.fit(train, clip_to_train=True, columns=GEOMETRY)
        self.model = PipeGraph(len(GEOMETRY) + 2, 16, 2, residual_limit=1.5)

    def predict(self, test, h1, past=None):
        h1 = np.asarray(h1, dtype=float)
        past = test.state_raw_min_mm.to_numpy(float) if past is None else np.asarray(past, float)
        reconstructed, counts = (np.zeros(len(test)), np.zeros(len(test)))
        masks = [(query, ~query) for query in inference_queries(test, past)]
        for query, visible in masks:
            inputs, centers = reconstruction_inputs(test, past, visible, self.scaling)
            with torch.no_grad():
                residual = self.model(*inputs).numpy()
            reconstructed[query] += (residual + centers)[query]
            counts[query] += 1
        if not np.all(counts == 1):
            raise ValueError('Each node must be queried exactly once')
        result = np.array(h1, copy=True)
        for idx in test.groupby('example_id', sort=False).indices.values():
            shape = reconstructed[idx] - np.median(reconstructed[idx])
            result[idx] = np.median(h1[idx]) + shape
        return np.clip(result, 0, test.reference_wall_mm.to_numpy(float))
