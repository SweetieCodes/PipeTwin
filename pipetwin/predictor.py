"""Pure accepted-recipe inference and atomic single-file publication.

Upstream forecasts remain frozen. This module hardens only their final history
blend and the cold prior; it does not refit H2/SVR/ET or read future diagnostics.
"""
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from pipetwin import recipe as build
from pipetwin.validation import align_forecast, normalize_forecast
from pipetwin.data import make_segment_grid
from pipetwin.features import geometry_features

ROOT = build.ROOT
SRC = build.SRC
CASES = {'case_1': ('1250022871', '2023-12-01', 525, 8.),
         'case_2': ('1250009583', '2022-07-01', 1475, 4.5)}
CASE_COLUMNS = ['id', 'segment_id', 'target_date', 'start_m', 'end_m',
                'prediction_mm', 'upstream_prediction_mm']


def _read(path):
    # Match the accepted builder's float parser and arithmetic exactly.
    return pd.read_csv(path, dtype={'id': str, 'example_id': str})


def _history(raw, cutoff, robust):
    if robust:
        from pipetwin.ingest import stable_history
        return stable_history(raw.vtd, raw.passport, cutoff)
    return build.available_segment_history(raw.vtd, raw.passport, cutoff), {
        'policy': 'legacy_history', 'cutoff_exclusive': str(pd.Timestamp(cutoff))}


def _blend(prediction, ids, previous, robust, numerical_guard):
    if robust and numerical_guard:
        from pipetwin.blend import stable_history_blend
        return stable_history_blend(prediction, ids, previous)
    return build.history_blend(prediction, ids, previous)


def predict_development(raw, version_frame=None, robust=True, *, source_dir=SRC, numerical_guard=True):
    """Rebuild the frozen recipe on full keys, optionally replacing only v4.

    Labels are checked for alignment and carried for reporting. No label value
    or future observation mask participates in arithmetic or history selection.
    ``robust=False`` is the legacy control. For robust ingestion without the
    independent variance-floor experiment, pass ``numerical_guard=False``.
    """
    source_dir = Path(source_dir)
    v2 = normalize_forecast(_read(source_dir / 'base_v2.csv.gz'))
    v3 = align_forecast(_read(source_dir / 'base_v3.csv.gz'), v2)
    supplied = _read(source_dir / 'base_v4.csv.gz') if version_frame is None else version_frame
    v4 = align_forecast(supplied, v2)
    result = v4.copy()
    result['prediction_mm'] = v4.prediction_mm.to_numpy() - .5 * (
        v3.prediction_mm.to_numpy() - v2.prediction_mm.to_numpy())
    histories, diagnostics = {}, []
    for cutoff in result.target_date.unique():
        histories[cutoff], report = _history(raw, cutoff, robust)
        diagnostics.append(report)
    for _, idx in result.groupby('example_id', sort=False).indices.items():
        part = result.iloc[idx]
        if part.id.nunique() != 1 or part.target_date.nunique() != 1:
            raise ValueError('A development example must contain exactly one physical pipe/date')
        previous = histories[part.target_date.iloc[0]]
        previous = previous.loc[previous.id.astype(str).eq(str(part.id.iloc[0]))]
        if not previous.empty:
            previous = previous.loc[previous.date.eq(previous.date.max())]
        value = _blend(part.prediction_mm.to_numpy(), part.segment_id.to_numpy(), previous, robust, numerical_guard)
        result.iloc[idx, result.columns.get_loc('prediction_mm')] = value
    if not np.isfinite(result.prediction_mm).all():
        raise ValueError('Nonfinite development forecast')
    result.attrs['history_diagnostics'] = diagnostics
    result.attrs['frozen_upstream'] = True
    return result


def _case_source(frame, case):
    pid, date, count, wall = CASES[case]
    required = {'id', 'segment_id', 'target_date', 'start_m', 'end_m', 'prediction_mm'}
    if not required.issubset(frame):
        raise ValueError(f'{case}: incomplete source forecast schema')
    result = frame.copy()
    if result.id.isna().any() or not result.id.astype(str).eq(pid).all():
        raise ValueError(f'{case}: unexpected physical pipe')
    result['id'] = result.id.astype(str)
    dates = pd.to_datetime(result.target_date, errors='raise')
    if dates.isna().any() or not dates.eq(pd.Timestamp(date)).all():
        raise ValueError(f'{case}: unexpected target clock')
    result['target_date'] = date
    ids = pd.to_numeric(result.segment_id, errors='raise').to_numpy(float)
    if (not np.isfinite(ids).all() or not np.equal(ids, np.floor(ids)).all()
            or len(ids) != count or len(np.unique(ids)) != count
            or not np.array_equal(np.sort(ids), np.arange(count))):
        raise ValueError(f'{case}: incomplete or ambiguous segment grid')
    result['segment_id'] = ids.astype(np.int64)
    for name in ('start_m', 'end_m', 'prediction_mm'):
        result[name] = pd.to_numeric(result[name], errors='raise').astype(float)
        if not np.isfinite(result[name]).all():
            raise ValueError(f'{case}: nonfinite source values')
    if (not np.equal(result.start_m.to_numpy(), ids * 10).all()
            or not ((result.end_m > result.start_m) & (result.end_m <= result.start_m + 10)).all()
            or not result.prediction_mm.between(0, wall).all()):
        raise ValueError(f'{case}: invalid geometry or physical source bounds')
    return result


def _height_in_query_order(query, geometry, pid):
    """Interpolate along physical segment order, then undo the row permutation."""
    height = geometry.loc[geometry.id.astype(str).eq(pid), ['segment_id', 'height_relative_m']].copy()
    if height.segment_id.duplicated().any():
        raise ValueError('Ambiguous case2 height key')
    values = query[['segment_id']].merge(height, on='segment_id', how='left', validate='one_to_one')
    order = np.argsort(values.segment_id.to_numpy(), kind='stable')
    ordered = pd.to_numeric(values.height_relative_m, errors='raise').to_numpy(float)[order]
    if np.isinf(ordered).any():
        raise ValueError('Infinite static elevation')
    ordered = pd.Series(ordered).interpolate(limit_direction='both').fillna(0.).to_numpy()
    result = np.empty_like(ordered)
    result[order] = ordered
    return result


def _validate_case_geometry(frame, grid):
    """Bind the frozen query geometry to the known passport, including its end."""
    pid = frame.id.iloc[0]
    expected = grid.loc[grid.id.astype(str).eq(pid), ['segment_id', 'start_m', 'end_m']]
    if len(expected) != len(frame) or expected.segment_id.duplicated().any():
        raise ValueError('Case query and passport grids differ')
    aligned = frame[['segment_id', 'start_m', 'end_m']].merge(
        expected, on='segment_id', how='left', validate='one_to_one', suffixes=('', '_passport'))
    for name in ('start_m', 'end_m'):
        # A decimal terminal length can round differently on a CSV round trip.
        if not np.allclose(aligned[name], aligned[name + '_passport'], rtol=0, atol=1.e-8):
            raise ValueError('Case query geometry differs from passport')


def predict_cases(raw, robust=True, *, source_dir=SRC, numerical_guard=True):
    """Build current cases; independently control ingestion and variance floors.

    Neither path performs any all-pass/future diagnostic joins. ``robust=False``
    selects the legacy control; robust ingestion with the original arithmetic
    is ``robust=True, numerical_guard=False``.
    """
    source_dir = Path(source_dir)
    c1 = _case_source(_read(source_dir / 'case_1_base.csv'), 'case_1')
    c2 = _case_source(_read(source_dir / 'case_2_base.csv'), 'case_2')
    grid = make_segment_grid(raw.passport, 10)
    _validate_case_geometry(c1, grid)
    _validate_case_geometry(c2, grid)
    if 'v2_prediction_mm' not in c1:
        raise ValueError('Case1 lacks frozen v2 anchor')
    v2 = pd.to_numeric(c1.v2_prediction_mm, errors='raise').to_numpy(float)
    if not np.isfinite(v2).all() or ((v2 < 0) | (v2 > 8.)).any():
        raise ValueError('Invalid frozen case1 v2 anchor')
    c1['upstream_prediction_mm'] = c1.prediction_mm
    anchor = (v2 + c1.upstream_prediction_mm.to_numpy()) / 2
    history, c1_report = _history(raw, '2023-12-01', robust)
    previous = history.loc[history.id.astype(str).eq('1250022871')
                           & history.date.eq(pd.Timestamp('2022-07-06'))]
    c1['prediction_mm'] = np.clip(_blend(anchor, c1.segment_id.to_numpy(), previous, robust, numerical_guard), 0, 8.)

    c2['upstream_prediction_mm'] = c2.prediction_mm
    earlier, c2_report = _history(raw, '2022-07-01', robust)
    same_wall = earlier.loc[earlier.wall_mm.sub(4.5).abs() < .05]
    if same_wall.empty or not np.isfinite(same_wall.ratio).all():
        raise ValueError('No finite eligible same-wall cold-start donors')
    ratio = (float(same_wall.ratio.median()) + float(same_wall.ratio.mean())) / 2
    geometry = geometry_features(grid, raw.profile)
    height = _height_in_query_order(c2, geometry, '1250009583')
    # These are metres. Do not apply the history-thickness numerical floor here.
    # Reduce in physical order too: floating-point sums otherwise depend on the
    # CSV row permutation even when the interpolated heights are identical.
    order = np.argsort(c2.segment_id.to_numpy(), kind='stable')
    shape = np.empty_like(height)
    shape[order] = build.zscore(height[order])
    c2['prediction_mm'] = (ratio * 4.5 + build.CASE_2_SHAPE_STD * shape).clip(0, 4.5)
    result = {'case_1': c1[CASE_COLUMNS].copy(), 'case_2': c2[CASE_COLUMNS].copy()}
    for case, frame in result.items():
        if not np.isfinite(frame.prediction_mm).all():
            raise ValueError(f'{case}: nonfinite prediction')
        frame.attrs['history_diagnostics'] = c1_report if case == 'case_1' else c2_report
        frame.attrs['frozen_upstream'] = True
    return result


def _submission_frame(frame):
    if list(frame.columns) != ['id', 'segment_id', 'thickness_pred']:
        raise ValueError('Submission schema must be id,segment_id,thickness_pred only')
    result = frame.copy()
    if result.id.isna().any():
        raise ValueError('Missing submission pipe ID')
    result['id'] = result.id.astype(str)
    segment = pd.to_numeric(result.segment_id, errors='raise').to_numpy(float)
    prediction = pd.to_numeric(result.thickness_pred, errors='raise').to_numpy(float)
    if (result.segment_id.dtype.kind == 'b' or not np.isfinite(segment).all()
            or not np.equal(segment, np.floor(segment)).all() or not np.isfinite(prediction).all()):
        raise ValueError('Finite integer keys and thicknesses required')
    result['segment_id'] = segment.astype(np.int64)
    result['thickness_pred'] = prediction
    if len(result) != 2000 or result.duplicated(['id', 'segment_id']).any():
        raise ValueError('Submission must contain exactly 2000 unique physical keys')
    if set(result.id) != {case[0] for case in CASES.values()}:
        raise ValueError('Unexpected submission pipe support')
    for pid, _, count, wall in CASES.values():
        part = result.loc[result.id.eq(pid)]
        if (not np.array_equal(np.sort(part.segment_id), np.arange(count))
                or not part.thickness_pred.between(0, wall).all()):
            raise ValueError('Incomplete grid or out-of-bounds submitted thickness')
    return result.sort_values(['id', 'segment_id'], kind='stable').reset_index(drop=True)


def to_submission(cases):
    """Validate and return the complete two-case, four-decimal submission."""
    if set(cases) != set(CASES):
        raise ValueError('Both requested cases are required')
    pieces = []
    for case, (pid, date, _, _) in CASES.items():
        frame = cases[case]
        if 'id' not in frame or 'target_date' not in frame:
            raise ValueError('Case output lacks physical keys')
        if not frame.id.astype(str).eq(pid).all() or not pd.to_datetime(frame.target_date).eq(pd.Timestamp(date)).all():
            raise ValueError('Case output physical keys differ')
        pieces.append(frame[['id', 'segment_id', 'prediction_mm']].rename(columns={'prediction_mm': 'thickness_pred'}))
    result = _submission_frame(pd.concat(pieces, ignore_index=True))
    # Match the accepted case1-then-case2 order, independent of input row order.
    result['thickness_pred'] = result.thickness_pred.round(4)
    return pd.concat([result.loc[result.id.eq(pid)] for pid, _, _, _ in CASES.values()], ignore_index=True)


def publish_result(frame, path):
    """Validate fully, then fsync/atomically replace one CSV; preserve last good.

    If an existing valid CSV already has exactly the same values, keep its bytes
    (including newline style). A failed validation/write/replace never overwrites
    it. This publishes one result file, not a collection of independently updated
    diagnostics that could otherwise end up from different builds.
    """
    normalized = _submission_frame(frame)
    normalized['thickness_pred'] = normalized.thickness_pred.round(4)
    normalized = pd.concat([normalized.loc[normalized.id.eq(pid)] for pid, _, _, _ in CASES.values()], ignore_index=True)
    path = Path(path)
    if path.exists():
        try:
            previous = _submission_frame(_read(path))
            expected = _submission_frame(normalized)
            if previous.equals(expected):
                return {'published': False, 'reason': 'already_identical',
                        'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        except (ValueError, TypeError, KeyError):
            # A new valid build may replace an invalid previous artifact.
            pass
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=path.parent,
                                         prefix='.' + path.name + '.', suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            normalized.to_csv(handle, index=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
    return {'published': True, 'reason': 'atomic_validated_replace',
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
