"""Accepted forecast arithmetic and legacy control for exact checks."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'models/predictions'
MIN_SEGMENTS = 20
CASE_2_SHAPE_STD = .07

def segment_minima(vtd, passport):
    v = vtd[vtd.label_mm.notna() & ~vtd.is_beyond_pot.astype(bool)].copy()
    v['segment_id'] = (v.distance_m // 10).astype(int)
    v['date'] = pd.to_datetime(v.inspection_at).dt.normalize()
    s = v.groupby(['id', 'date', 'segment_id']).agg(min_mm=('label_mm', 'min'), wall_mm=('wall_mm', 'median'),
                                                    records=('label_mm', 'size'), available_at=('available_at', 'max')).reset_index()
    s['ratio'] = s.min_mm / s.wall_mm
    return s.merge(passport[['id', 'group_main']], on='id')


def available_segment_history(vtd, passport, cutoff):
    """Aggregate only records acquired AND available strictly before the query.

    Filter before taking minima: an unavailable low reading must not affect
    either the minimum or the recorded defect count of an eligible segment.
    """
    cutoff = pd.Timestamp(cutoff)
    eligible = (pd.to_datetime(vtd.inspection_at).lt(cutoff)
                & pd.to_datetime(vtd.available_at).lt(cutoff))
    return segment_minima(vtd.loc[eligible], passport)


def zscore(values):
    values = np.asarray(values, float)
    spread = values.std()
    return (values - values.mean()) / (spread if spread > 0 else 1.)


def smooth3(values):
    return pd.Series(values).rolling(3, center=True, min_periods=1).mean().to_numpy()


def history_blend(prediction, segment_ids, previous, *, reference_wall_mm=None):
    """Keep the forecast's median and spread; blend its shape with inspection history.

    `previous` holds one row per segment with defects in the last available
    inspection of the same pipe: min_mm, wall_mm, records. Optional
    reference_wall_mm describes known query-pipe boundaries, not noisy per-record
    wall readings from an old inspection.
    """
    prediction = np.asarray(prediction, float)
    segment_ids = np.asarray(segment_ids, float)
    if (prediction.ndim != 1 or segment_ids.shape != prediction.shape
            or not np.isfinite(prediction).all() or not np.isfinite(segment_ids).all()
            or not np.equal(segment_ids, np.floor(segment_ids)).all()
            or len(np.unique(segment_ids)) != len(segment_ids)):
        raise ValueError('History blend requires finite predictions and unique integer segment IDs')
    if len(prediction) < MIN_SEGMENTS or previous.empty:
        return prediction.copy()
    if previous.segment_id.duplicated().any():
        raise ValueError('History blend requires one inspection row per segment')
    order = np.argsort(segment_ids, kind='stable')
    sorted_ids, base = segment_ids[order], prediction[order]
    previous = previous.set_index('segment_id').reindex(sorted_ids)
    wall = previous.wall_mm.to_numpy(float)
    valid_wall = wall[np.isfinite(wall) & (wall > 0)]
    if not len(valid_wall):
        return prediction.copy()
    # Keep the existing missing-history assumption; this is not a denoising fit.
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
        # Same query-wall convention as the CPU spatial-filter protocol. Raw
        # inspection wall variation alone is not evidence of a pipe boundary.
        boundary |= np.abs(np.diff(reference[order])) > .5
    cuts = np.flatnonzero(boundary) + 1
    result = base.copy()
    for indices in np.split(np.arange(len(base)), cuts):
        source = base[indices]
        shape = (zscore(source) + zscore(smooth3(minimum[indices]))
                 + zscore(-smooth3(density[indices])))
        spread = shape.std()
        if spread > 16 * np.finfo(float).eps:
            result[indices] = (np.median(source) + source.std()
                               * (shape - np.median(shape)) / spread)
    restored = np.empty_like(result)
    restored[order] = result
    return restored
