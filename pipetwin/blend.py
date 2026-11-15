"""One fixed variance-floor version of the accepted history blend.

Floors are resolution/conditioning conventions, not an estimate of instrument
noise. No labels or score-dependent choices enter this transformation. The
original arithmetic is retained whenever the floors are inactive.
"""
import numpy as np
import pandas as pd


MIN_SEGMENTS = 20
THICKNESS_FLOOR_MM = 1.e-4
SHAPE_FLOOR = 1.
ZERO_SHAPE_TOLERANCE = 16 * np.finfo(float).eps


def _smooth3(values):
    return pd.Series(values).rolling(3, center=True, min_periods=1).mean().to_numpy()


def _zscore_floor(values, floor):
    """RMS-unit-ball projection with L2 sensitivity at most 1/floor."""
    values = np.asarray(values, float)
    spread = values.std()
    return (values - values.mean()) / max(spread, floor), float(spread)


def _blend(prediction, segment_ids, previous, reference_wall_mm):
    prediction = np.asarray(prediction, float)
    segment_ids = np.asarray(segment_ids, float)
    if (prediction.ndim != 1 or segment_ids.shape != prediction.shape
            or not np.isfinite(prediction).all() or not np.isfinite(segment_ids).all()
            or not np.equal(segment_ids, np.floor(segment_ids)).all()
            or len(np.unique(segment_ids)) != len(segment_ids)):
        raise ValueError('History blend requires finite predictions and unique integer segment IDs')
    diagnostics = {'method': 'fixed_variance_floor_v1', 'thickness_floor_mm': THICKNESS_FLOOR_MM,
                   'shape_floor': SHAPE_FLOOR, 'blocks': [], 'fallback': None}
    if len(prediction) < MIN_SEGMENTS or previous.empty:
        diagnostics['fallback'] = 'insufficient_support_or_empty_history'
        return prediction.copy(), diagnostics
    if previous.segment_id.duplicated().any():
        raise ValueError('History blend requires one inspection row per segment')
    order = np.argsort(segment_ids, kind='stable')
    sorted_ids, base = segment_ids[order], prediction[order]
    previous = previous.set_index('segment_id').reindex(sorted_ids)
    wall = previous.wall_mm.to_numpy(float)
    valid_wall = wall[np.isfinite(wall) & (wall > 0)]
    if not len(valid_wall):
        diagnostics['fallback'] = 'no_valid_history_wall'
        return prediction.copy(), diagnostics
    median_wall = float(np.median(valid_wall))
    minimum = previous.min_mm.fillna(median_wall).to_numpy(float)
    counts = previous.records.fillna(0).to_numpy(float)
    if not np.isfinite(minimum).all() or not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError('Invalid historical minima or record counts')
    density = np.log1p(counts)
    boundary = np.diff(sorted_ids) != 1
    if reference_wall_mm is not None:
        reference = np.asarray(reference_wall_mm, float)
        if reference.shape != prediction.shape or not np.isfinite(reference).all() or (reference <= 0).any():
            raise ValueError('Reference wall must be finite, positive and aligned to query rows')
        boundary |= np.abs(np.diff(reference[order])) > .5
    cuts = np.flatnonzero(boundary) + 1
    result = base.copy()
    for indices in np.split(np.arange(len(base)), cuts):
        source = base[indices]
        # The smallest log-density increment of ONE extra record at this
        # block's largest count; log1p avoids cancellation of nearly equal logs.
        density_floor = float(np.log1p(1. / (float(counts[indices].max()) + 1.)))
        zbase, base_spread = _zscore_floor(source, THICKNESS_FLOOR_MM)
        zminimum, min_spread = _zscore_floor(_smooth3(minimum[indices]), THICKNESS_FLOOR_MM)
        zdensity, density_spread = _zscore_floor(-_smooth3(density[indices]), density_floor)
        shape = zbase + zminimum + zdensity
        spread = shape.std()
        fallback = spread <= ZERO_SHAPE_TOLERANCE
        row = {'first_segment_id': int(sorted_ids[indices[0]]), 'grid_rows': len(indices),
               'base_std_mm': base_spread, 'minimum_std_mm': min_spread,
               'density_std': density_spread, 'density_floor': density_floor,
               'shape_std': float(spread), 'zero_shape_base_fallback': bool(fallback),
               'base_floor_active': bool(0 < base_spread < THICKNESS_FLOOR_MM),
               'minimum_floor_active': bool(0 < min_spread < THICKNESS_FLOOR_MM),
               'density_floor_active': bool(0 < density_spread < density_floor),
               'shape_floor_active': bool(not fallback and spread < SHAPE_FLOOR)}
        diagnostics['blocks'].append(row)
        if not fallback and spread >= SHAPE_FLOOR:
            # Keep the original multiply-then-divide arithmetic order. Changing
            # it alone can perturb a perfectly healthy control by one ULP.
            result[indices] = (np.median(source) + source.std()
                               * (shape - np.median(shape)) / spread)
        elif not fallback:
            # Continuous bridge to the original base as channel agreement
            # vanishes. A plain variance floor would tend to a flat median and
            # jump to BASE at the exact-zero legacy fallback.
            bridge = ((1. - spread) * source + spread * np.median(source)
                      + source.std() * (shape - np.median(shape)))
            # The median of a sum need not be the sum of medians. This keeps
            # the accepted separation of profile level from shape, continuously.
            bridge += np.median(source) - np.median(bridge)
            result[indices] = bridge
    restored = np.empty_like(result)
    restored[order] = result
    return restored, diagnostics


def stable_history_blend(prediction, segment_ids, previous, *, reference_wall_mm=None):
    """Return only predictions, with the same input contract as history_blend."""
    return _blend(prediction, segment_ids, previous, reference_wall_mm)[0]


def diagnose_history_blend(prediction, segment_ids, previous, *, reference_wall_mm=None):
    """Describe fixed-floor activation without consulting labels or scores."""
    return _blend(prediction, segment_ids, previous, reference_wall_mm)[1]
