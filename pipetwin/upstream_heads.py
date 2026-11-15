"""Kernel support vectors and additive position kernel, NPZ-only replay."""
import numpy as np
from scipy.spatial.distance import cdist
from .upstream_trees import filled

COLUMNS = ['reference_wall_mm', 'low_point_m', 'slope_signed', 'relief_m', 'state_raw_min_mm', 'obs_q10_mm', 'obs_q50_mm', 'obs_std_mm', 'obs_records', 'obs_cluster_fraction', 'h2_shape_mm', 'old_minus_h2_mm', 'own_minus_neighbour_mm', 'neighbour_missing', 'quality_q10_min_gap_mm', 'quality_occupied_cells', 'quality_aspect_median', 'quality_depth_near10_fraction', 'quality_depth_q10_above10']

def predict_arrays(frame, arrays):
    if str(arrays['kind']) == 'isotonic':
        value = frame.old_minus_h2_mm.to_numpy(float)
        value = np.where(np.isfinite(value), value, float(arrays['isotonic_fill']))
        return np.interp(value, arrays['knots_x'], arrays['knots_y'])
    x = np.ascontiguousarray((filled(frame[COLUMNS], arrays['fill']) - arrays['centre']) / arrays['scale'])
    if str(arrays['kind']) == 'ridge':
        return x @ arrays['coefficient'] + arrays['intercept']
    kernel = np.exp(-float(arrays['gamma']) * cdist(x, arrays['support'], 'sqeuclidean'))
    return kernel @ arrays['dual'] + arrays['intercept']

def replay(frame, path):
    with np.load(path, allow_pickle=False) as arrays:
        return predict_arrays(frame, arrays)

def spatial_kernel(x, position, support, locations, length, weight):
    rbf = np.exp(-cdist(x, support, 'sqeuclidean') / len(COLUMNS))
    spatial = np.exp(-np.abs(position[:, None] - locations[None, :]) / length)
    return (1 - weight) * rbf + weight * spatial

def position_predict(frame, arrays):
    x = np.ascontiguousarray((filled(frame[COLUMNS], arrays['fill']) - arrays['centre']) / arrays['scale'])
    return spatial_kernel(x, frame.center_m.to_numpy(float), arrays['support'], arrays['locations'], float(arrays['length']), float(arrays['weight'])) @ arrays['dual'] + arrays['intercept']
