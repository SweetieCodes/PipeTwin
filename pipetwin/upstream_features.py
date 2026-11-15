"""Frozen historical descriptors and bounded spatial/location corrections."""
import numpy as np
import pandas as pd

QUANTILES = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
OBSERVATION_FEATURES = [f'obs_q{int(q * 100):02d}_mm' for q in QUANTILES] + ['obs_mean_mm', 'obs_std_mm', 'obs_records', 'obs_cluster_fraction', 'obs_internal_fraction', 'obs_external_fraction', 'obs_angle_bottom_fraction', 'obs_depth_mean_fraction', 'obs_depth_max_fraction', 'obs_missing']
REPORTING_FEATURES = ['quality_depth_near10_fraction', 'quality_depth_q10_above10', 'quality_depth_min_above10', 'quality_depth_missing']
SHAPE_BASE = ['nominal_wall_mm', 'reference_wall_mm', 'diameter_mm', 'low_point_m', 'abs_slope', 'slope_signed', 'relief_m', 'state_raw_min_mm', 'state_spread_mm', 'state_support', 'state_observed', 'prev_angle_sin', 'prev_angle_cos', *OBSERVATION_FEATURES]
COLUMNS = list(dict.fromkeys(SHAPE_BASE + REPORTING_FEATURES))

def matrix(frame, columns=COLUMNS):
    return frame[columns].astype(float).replace([np.inf, -np.inf], np.nan)

def features(frame, h2):
    """Only historical wall and frozen base inputs; never target-derived centres."""
    frame = frame.copy()
    h2 = np.asarray(h2, float)
    if h2.shape != (len(frame),) or not np.isfinite(h2).all():
        raise ValueError('Finite aligned H2 predictions required')
    frame['base_shape_mm'] = 0.0
    wall_cols = ['state_raw_min_mm', 'obs_mean_mm'] + [c for c in COLUMNS if c.startswith('obs_q')]
    for idx in frame.groupby('example_id', sort=False).indices.values():
        part = frame.iloc[idx]
        past = part.state_raw_min_mm.to_numpy(float)
        centre = np.nanmedian(past) if np.isfinite(past).any() else part.reference_wall_mm.median()
        for col in wall_cols:
            frame.iloc[idx, frame.columns.get_loc(col)] = part[col].to_numpy(float) - centre
        counts = part.obs_records.to_numpy(float)
        denom = np.median(counts[counts > 0]) if (counts > 0).any() else 1.0
        frame.iloc[idx, frame.columns.get_loc('obs_records')] = counts / denom
        frame.iloc[idx, frame.columns.get_loc('base_shape_mm')] = h2[idx] - np.median(h2[idx])
    return frame

def bounded_shape(frame, values, limit):
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError('Positive finite amplitude required')
    result = np.array(values, float, copy=True)
    if result.shape != (len(frame),) or not np.isfinite(result).all():
        raise ValueError('Finite aligned corrections required')
    for idx in frame.groupby('example_id', sort=False).indices.values():
        result[idx] -= np.median(result[idx])
        maximum = np.max(abs(result[idx]))
        if maximum > limit:
            result[idx] *= limit / maximum
    return result

def inputs(frame, h2):
    """All normalizing centres are from old observations or the base forecast."""
    result = frame.copy().reset_index(drop=True)
    h2 = np.asarray(h2, float)
    if h2.shape != (len(result),) or not np.isfinite(h2).all():
        raise ValueError('Finite aligned H2 required')
    raw = result.state_raw_min_mm.to_numpy(float)
    for name in ('h2_shape_mm', 'old_minus_h2_mm', 'own_minus_neighbour_mm', 'neighbour_missing'):
        result[name] = 0.0
    wall_columns = ['state_raw_min_mm', 'obs_mean_mm'] + [c for c in OBSERVATION_FEATURES if c.startswith('obs_q')]
    for idx in result.groupby('example_id', sort=False).indices.values():
        part = result.iloc[idx]
        past = raw[idx]
        centre = np.nanmedian(past) if np.isfinite(past).any() else part.reference_wall_mm.median()
        for col in wall_columns:
            result.loc[idx, col] = part[col].to_numpy(float) - centre
        hshape = h2[idx] - np.median(h2[idx])
        result.loc[idx, 'h2_shape_mm'] = hshape
        result.loc[idx, 'old_minus_h2_mm'] = past - centre - hshape
        for name in ('obs_records', 'quality_occupied_cells'):
            count = part[name].to_numpy(float)
            denom = np.nanmedian(count[count > 0]) if (count > 0).any() else 1.0
            result.loc[idx, name] = count / denom
        x = part.center_m.to_numpy(float)
        wall = part.reference_wall_mm.to_numpy(float)
        order = np.argsort(x, kind='stable')
        blocks = np.zeros(len(idx), int)
        blocks[order] = np.cumsum(np.r_[0, (np.abs(np.diff(wall[order])) > 0.5) | (np.diff(x[order]) > 10.01)])
        for pos in range(len(idx)):
            take = np.isfinite(past) & (abs(x - x[pos]) <= 30.0 + 1e-08) & (blocks == blocks[pos])
            take[pos] = False
            if take.any() and np.isfinite(past[pos]):
                result.loc[idx[pos], 'own_minus_neighbour_mm'] = past[pos] - np.median(past[take])
            else:
                result.loc[idx[pos], 'neighbour_missing'] = 1.0
    return result

def correction(frame, raw, limit):
    value = bounded_shape(frame, raw, limit)
    value[frame.case.eq('cold_start').to_numpy()] = 0.0
    return value

def bounded_location(frame, prediction, limit):
    prediction = np.asarray(prediction, float)
    if prediction.shape != (len(frame),) or not np.isfinite(prediction).all() or (not np.isfinite(limit)) or (limit <= 0):
        raise ValueError('Finite aligned field and positive location limit required')
    result = np.zeros(len(frame))
    for idx in frame.groupby('example_id', sort=False).indices.values():
        if frame.iloc[idx].case.eq('cold_start').all():
            continue
        result[idx] = np.clip(np.median(np.asarray(prediction, float)[idx]), -limit, limit)
    return result
