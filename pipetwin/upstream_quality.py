"""Descriptors of a previous available ILI, never of the evaluated report.

These are temporal model inputs. Masked reconstruction must recompute them from
visible raw records; precomputing them from a complete training report would leak
hidden labels. Occupancy describes reported defects, not inspected surface area.
"""
import numpy as np
import pandas as pd


RELIABILITY_FEATURES = [
    'quality_q10_min_gap_mm', 'quality_cluster_noncluster_gap_mm',
    'quality_cluster_present', 'quality_noncluster_present',
    'quality_occupied_cells', 'quality_angular_coverage',
    'quality_axial_coverage', 'quality_missing',
]
MORPHOLOGY_FEATURES = [
    'quality_aspect_median', 'quality_length_diameter_median',
    'quality_width_circumference_median', 'quality_aspect_missing',
    'quality_length_missing', 'quality_width_missing',
]
REPORTING_FEATURES = [
    'quality_depth_near10_fraction', 'quality_depth_q10_above10',
    'quality_depth_min_above10', 'quality_depth_missing',
]
QUALITY_FEATURES = RELIABILITY_FEATURES + MORPHOLOGY_FEATURES + REPORTING_FEATURES
_MISSING = ['quality_missing', 'quality_aspect_missing', 'quality_length_missing',
            'quality_width_missing', 'quality_depth_missing']


def _numeric(group, name):
    return pd.to_numeric(group[name], errors='coerce').to_numpy(float)


def add_quality_features(snapshot, assigned):
    """Return one example's grid, preserving its index and row order.

    Unknown statistics stay NaN with explicit missing flags. Cold-start does not
    inspect any ILI. The fixed near-threshold band is 10% ±0.5 percentage points;
    it is a descriptor, not an inferred reporting threshold or device accuracy.
    Dimensions retain the source mm assumption. Distance anchoring is not assumed
    for defect extents: only point-location occupancy is computed.
    """
    result = snapshot.copy()
    for name in QUALITY_FEATURES:
        result[name] = np.nan
    for name in _MISSING:
        result[name] = 1.
    if result.empty:
        return result
    for column in ('id', 'case', 'origin_date', 'target_date'):
        if result[column].nunique(dropna=False) != 1:
            raise ValueError('Quality features require a single prediction example')
    if result['case'].iloc[0] == 'cold_start':
        return result
    if result['case'].iloc[0] != 'between_ili':
        raise ValueError('Unsupported quality-feature prediction case')
    if result.segment_id.duplicated().any():
        raise ValueError('Segment IDs must be unique within a prediction example')
    origin = pd.Timestamp(result.origin_date.iloc[0])
    target = pd.Timestamp(result.target_date.iloc[0])
    if pd.isna(origin) or pd.isna(target) or origin >= target:
        raise ValueError('Quality features need a valid origin before target')
    # Filter metadata clocks before consulting labels, types or geometry.
    use = (assigned.id.astype(str).eq(str(result.id.iloc[0]))
           & assigned.inspection_at.eq(origin)
           & assigned.inspection_at.lt(target)
           & assigned.available_at.le(target)
           & assigned.available_at.ge(assigned.inspection_at))
    past = assigned.loc[use].copy()
    if past.empty:
        return result
    past['label_mm'] = pd.to_numeric(past.label_mm, errors='coerce')
    past = past.loc[np.isfinite(past.label_mm) & past.label_mm.ge(0)]
    for segment, group in past.groupby('segment_id', sort=True):
        select = result.segment_id.eq(segment)
        if not select.any():
            continue
        row = result.loc[select].iloc[0]
        labels = _numeric(group, 'label_mm')
        cluster = group.is_cluster.fillna(False).to_numpy(bool)
        result.loc[select, 'quality_missing'] = 0.
        result.loc[select, 'quality_q10_min_gap_mm'] = np.quantile(labels, .1)-labels.min()
        result.loc[select, 'quality_cluster_present'] = float(cluster.any())
        result.loc[select, 'quality_noncluster_present'] = float((~cluster).any())
        if cluster.any() and (~cluster).any():
            result.loc[select, 'quality_cluster_noncluster_gap_mm'] = labels[~cluster].min()-labels[cluster].min()

        distance_column = 'assigned_distance_m' if 'assigned_distance_m' in group else 'distance_m'
        distance = _numeric(group, distance_column)
        angles = _numeric(group, 'angle_deg')
        valid_x = np.isfinite(distance)
        valid_a = np.isfinite(angles) & (angles >= 0) & (angles <= 360)
        meters = np.floor(distance[valid_x]).astype(np.int64)
        sectors = np.floor((angles[valid_a] % 360)/30).astype(np.int64)
        if valid_a.any():
            result.loc[select, 'quality_angular_coverage'] = len(np.unique(sectors))/12.
        if (valid_x & valid_a).any():
            both = valid_x & valid_a
            cells = np.column_stack([np.floor(distance[both]), np.floor((angles[both] % 360)/30)])
            result.loc[select, 'quality_occupied_cells'] = len(np.unique(cells, axis=0))
        if valid_x.any() and np.isfinite(row.segment_length_m) and row.segment_length_m > 0:
            # Count actual intersection of occupied metre cells with this segment,
            # including a partial terminal segment; coverage must not exceed one.
            starts = np.unique(meters)
            covered = np.maximum(0., np.minimum(starts+1., row.end_m)-np.maximum(starts, row.start_m)).sum()
            result.loc[select, 'quality_axial_coverage'] = min(1., covered/row.segment_length_m)

        noncluster = group.loc[~cluster]
        if not noncluster.empty:
            length = _numeric(noncluster, 'feature_length_mm')
            width = _numeric(noncluster, 'feature_width_mm')
            valid_l = np.isfinite(length) & (length >= 0)
            valid_w = np.isfinite(width) & (width > 0)
            aspect = valid_l & valid_w
            if aspect.any():
                result.loc[select, 'quality_aspect_median'] = np.median(length[aspect]/width[aspect])
                result.loc[select, 'quality_aspect_missing'] = 0.
            diameter = float(row.diameter_mm)
            if np.isfinite(diameter) and diameter > 0:
                if valid_l.any():
                    result.loc[select, 'quality_length_diameter_median'] = np.median(length[valid_l]/diameter)
                    result.loc[select, 'quality_length_missing'] = 0.
                if valid_w.any():
                    result.loc[select, 'quality_width_circumference_median'] = np.median(width[valid_w]/(np.pi*diameter))
                    result.loc[select, 'quality_width_missing'] = 0.
        wall = _numeric(group, 'wall_mm')
        valid = np.isfinite(wall) & (wall > 0)
        if valid.any():
            depth = 1.-labels[valid]/wall[valid]
            result.loc[select, 'quality_depth_near10_fraction'] = np.mean(np.abs(depth-.1) <= .005+1e-12)
            result.loc[select, 'quality_depth_q10_above10'] = np.quantile(depth, .1)-.1
            result.loc[select, 'quality_depth_min_above10'] = depth.min()-.1
            result.loc[select, 'quality_depth_missing'] = 0.
    return result
