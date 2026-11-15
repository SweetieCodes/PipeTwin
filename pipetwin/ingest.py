"""Identity-aware ingestion for the accepted final postprocessor.

Canonicalization removes replay copies, never distinct observations sharing
geometry. Eligibility clocks are evaluated before any identity or payload test.
The helper is deliberately separate from the frozen GPU/source data modules.
"""
from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd

from pipetwin.data import assign_segments


IDENTITY = ('id', 'inspection_at', 'row_id')
PAYLOAD = (
    'id', 'row_id', 'inspection_at', 'available_at', 'distance_m', 'wall_mm',
    'label_mm', 'angle_deg', 'feature_length_mm', 'feature_width_mm',
    'description', 'defect_type', 'is_cluster', 'is_beyond_pot',
)
NUMERIC = ('distance_m', 'wall_mm', 'label_mm', 'angle_deg',
           'feature_length_mm', 'feature_width_mm')
HISTORY_COLUMNS = ('id', 'date', 'segment_id', 'min_mm', 'wall_mm', 'records',
                   'available_at', 'ratio', 'group_main')


def _dates(values):
    return pd.to_datetime(values, format='mixed', errors='coerce', utc=True).dt.tz_localize(None)


def _pipe_id(value):
    if pd.isna(value):
        return None
    try:
        number = Decimal(str(value).strip())
    except (InvalidOperation, ValueError):
        return None
    return str(int(number)) if number.is_finite() and number >= 0 and number == number.to_integral_value() else None


def _numbers(values):
    """Preserve existing binary floats; parse text without a decimal roundtrip."""
    if pd.api.types.is_numeric_dtype(values.dtype):
        return values.astype(float)

    def convert(value):
        if isinstance(value, str):
            value = value.strip().replace(',', '.')
        try:
            return float(value)
        except (TypeError, ValueError, OverflowError):
            return np.nan

    return values.map(convert).astype(float)


def _empty_records():
    frame = pd.DataFrame({name: pd.Series(dtype='object') for name in PAYLOAD})
    for name in ('id', 'row_id', 'description', 'defect_type'):
        frame[name] = frame[name].astype('string')
    for name in ('inspection_at', 'available_at'):
        frame[name] = pd.to_datetime(frame[name])
    for name in NUMERIC:
        frame[name] = frame[name].astype(float)
    return frame


def canonical_records(vtd, cutoff):
    """Return eligible normalized observations and replay/conflict diagnostics.

    Unknown/invalid clocks cannot establish eligibility and are explicitly
    excluded. An eligible row without a physical/observation identity is an
    error. Conflicting eligible payloads under one identity are an error rather
    than a silently selected report revision. Unknown extra columns are ignored.
    """
    if not {'inspection_at', 'available_at'}.issubset(vtd):
        raise ValueError('Inspection and availability clock columns are required')
    when = _dates(pd.Series([cutoff])).iloc[0]
    if pd.isna(when):
        raise ValueError('A valid cutoff is required')
    acquired, available = _dates(vtd.inspection_at), _dates(vtd.available_at)
    known = acquired.notna() & available.notna()
    reversed_clock = known & available.lt(acquired)
    eligible = known & ~reversed_clock & acquired.lt(when) & available.lt(when)
    diagnostics = {
        'input_rows': len(vtd), 'cutoff_exclusive': when.isoformat(),
        'clock_eligible_rows': int(eligible.sum()),
        'invalid_clock_rows': int((~known).sum()),
        'availability_before_inspection_rows': int(reversed_clock.sum()),
        'known_unavailable_rows': int((known & ~reversed_clock & ~eligible).sum()),
        'identity_key': list(IDENTITY),
        'extra_columns_ignored': sorted(set(vtd.columns) - set(PAYLOAD)),
        'duplicate_copies_removed': 0, 'canonical_rows': 0,
        'scope': 'Only eligible known normalized payload; distinct observation IDs retained',
    }
    if not eligible.any():
        diagnostics['compared_payload_columns'] = list(PAYLOAD)
        return _empty_records(), diagnostics
    required = set(IDENTITY) | {'distance_m', 'wall_mm', 'label_mm', 'is_beyond_pot'}
    if not required.issubset(vtd):
        raise ValueError('Eligible observations lack identity or required payload columns')
    names = [name for name in PAYLOAD if name in vtd]
    work = vtd.loc[eligible, names].copy()
    work['id'] = work.id.map(_pipe_id).astype('string')
    work['row_id'] = work.row_id.astype('string')
    if (work.id.isna().any() or work.row_id.isna().any()
            or work.row_id.str.strip().eq('').any()):
        raise ValueError('Eligible observation identity is missing or invalid')
    work['inspection_at'] = acquired.loc[eligible]
    work['available_at'] = available.loc[eligible]
    for name in NUMERIC:
        if name in work:
            work[name] = _numbers(work[name])
    for name in ('description', 'defect_type'):
        if name in work:
            work[name] = work[name].astype('string')
    for name in ('is_cluster', 'is_beyond_pot'):
        if name in work:
            normalized = work[name].astype('string').str.strip().str.lower()
            values = normalized.map({'true': True, 'false': False, '1': True, '0': False})
            work[name] = values.where(values.notna(), normalized)
    unique = work.drop_duplicates(subset=names)
    conflict = unique.duplicated(list(IDENTITY), keep=False)
    if conflict.any():
        keys = unique.loc[conflict, list(IDENTITY)].drop_duplicates()
        raise ValueError(f'Conflicting eligible observation identity: {len(keys)} key(s)')
    diagnostics.update(duplicate_copies_removed=len(work) - len(unique), canonical_rows=len(unique),
                       compared_payload_columns=names)
    return unique.sort_values(list(IDENTITY), kind='stable', ignore_index=True), diagnostics


def _empty_history(passport):
    result = pd.DataFrame({name: pd.Series(dtype='float64') for name in HISTORY_COLUMNS})
    result['id'] = result.id.astype('string')
    result['date'] = pd.to_datetime(result.date).astype('datetime64[us]')
    result['available_at'] = pd.to_datetime(result.available_at).astype('datetime64[us]')
    result['segment_id'] = result.segment_id.astype('int64')
    result['records'] = result.records.astype('int64')
    result['group_main'] = pd.Series(dtype=passport.group_main.dtype)
    return result.loc[:, HISTORY_COLUMNS]


def _compact_clock(values):
    """Keep the source's microsecond representation when it loses no precision.

    Appending an excluded NaT row can promote pandas' unit to nanoseconds. That
    metadata-only promotion must not change an otherwise identical history's
    dtype. Genuine sub-microsecond timestamps remain nanosecond-precision.
    """
    converted = values.astype('datetime64[us]')
    return converted if (converted == values).all() else values


def stable_history(vtd, passport, cutoff):
    """Deduplicate eligible replay identities, quarantine geometry, aggregate.

    Uses the existing assignment policy, including the terminal segment and
    preserving perforations, above-nominal readings and missing raw wall values.
    No targets from the requested/future inspection are consulted.
    """
    if not {'id', 'length_m', 'group_main'}.issubset(passport):
        raise ValueError('Passport id, length_m and group_main are required')
    metadata = passport.copy()
    metadata['id'] = metadata.id.map(_pipe_id).astype('string')
    if metadata.id.isna().any() or metadata.id.duplicated().any():
        raise ValueError('Passport identities must be known and unique')
    records, diagnostics = canonical_records(vtd, cutoff)
    if records.empty:
        diagnostics.update(assigned_rows=0, quarantined_rows=0, quarantine_reasons={})
        return _empty_history(metadata), diagnostics
    assigned, quarantine = assign_segments(records, metadata, boundary_policy='quarantine')
    if not assigned.empty:
        # The shared assignment helper validates geometry/labels and determines
        # quarantine and endpoint membership. Its legacy numeric parser also
        # serializes floats, which can move accepted payload values by one ULP.
        # Keep those decisions, but aggregate the canonical numeric observations
        # rather than the parser's decimal roundtrip. Identity is unique above.
        numeric_columns = [name for name in NUMERIC if name in records]
        canonical_payload = records.set_index(list(IDENTITY))
        assigned_identity = pd.MultiIndex.from_frame(assigned.loc[:, IDENTITY])
        assigned.loc[:, numeric_columns] = canonical_payload.reindex(assigned_identity)[numeric_columns].to_numpy()
    reasons = {}
    if not quarantine.empty:
        for value in quarantine.quarantine_reason:
            for reason in str(value).split(';'):
                reasons[reason] = reasons.get(reason, 0) + 1
    diagnostics.update(assigned_rows=len(assigned), quarantined_rows=len(quarantine), quarantine_reasons=reasons,
                       quarantine_count_note='Individual reasons may overlap within a row')
    if assigned.empty:
        return _empty_history(metadata), diagnostics
    assigned['date'] = assigned.inspection_at.dt.normalize()
    result = assigned.groupby(['id', 'date', 'segment_id']).agg(
        min_mm=('label_mm', 'min'), wall_mm=('wall_mm', 'median'),
        records=('label_mm', 'size'), available_at=('available_at', 'max'),
    ).reset_index()
    result['ratio'] = result.min_mm / result.wall_mm
    result['date'] = _compact_clock(result.date)
    result['available_at'] = _compact_clock(result.available_at)
    result = result.merge(metadata[['id', 'group_main']], on='id', validate='many_to_one')
    return result.loc[:, HISTORY_COLUMNS], diagnostics
