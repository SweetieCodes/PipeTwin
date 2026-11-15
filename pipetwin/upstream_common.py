"""Shared numerical inputs for the released model replay."""
import numpy as np
import pandas as pd

def example_weights(frame: pd.DataFrame) -> np.ndarray:
    """Every inspection example contributes equal total training weight."""
    counts = frame.groupby('example_id')['example_id'].transform('size').to_numpy(float)
    weights = 1.0 / counts
    return weights / weights.mean()

def prior_shape(test, radius):
    result = np.zeros(len(test))
    for indices in test.groupby('example_id', sort=False).indices.values():
        group = test.iloc[indices]
        values = group.state_raw_min_mm.to_numpy(float)
        positions = group.segment_id.to_numpy(int)
        valid = np.isfinite(values)
        if not valid.any():
            continue
        median = np.median(values[valid])
        for i in range(len(group)):
            distance = np.abs(positions - positions[i])
            use = valid & (distance <= radius)
            if use.any():
                weights = 1 / (1 + distance[use])
                result[indices[i]] = np.average(values[use], weights=weights) - median
        result[indices] -= np.median(result[indices])
    return result
STATIC_FEATURES = ['nominal_wall_mm', 'diameter_mm', 'relative_distance', 'segment_length_m', 'height_relative_m', 'low_point_m', 'abs_slope', 'slope_signed', 'relief_m', 'profile_missing', 'profile_extrapolated']
HISTORY_FEATURES = ['initial_wall_mm', 'reference_wall_mm', 'initial_observed', 'prev_count', 'prev_cluster_count', 'prev_area_mm2', 'prev_angle_sin', 'prev_angle_cos', 'prev_missing', 'prev_min_roll1_mm', 'prev_min_roll2_mm', 'prev_min_roll5_mm', 'prev_count_roll1', 'prev_count_roll2', 'prev_count_roll5', 'passport_wall_mismatch', 'case_code', 'age_years']
EXPOSURE_FEATURES = ['physics_bare_mm', 'physics_wet_mm', 'physics_slow_mm', 'horizon_years', 'history_coverage', 'temperature_coverage', 'watercut_mean', 'velocity_mean', 'temperature_mean_c', 'observed_days', 'missing_days']
MODEL_FEATURES = STATIC_FEATURES + HISTORY_FEATURES + EXPOSURE_FEATURES
