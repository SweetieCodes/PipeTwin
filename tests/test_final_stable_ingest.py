"""Stable historical ingestion never confuses replay copies with observations."""
import numpy as np
import pandas as pd
import pytest

from pipetwin.ingest import canonical_records, stable_history


def fixture():
    vtd = pd.DataFrame({
        'id': ['1'] * 4, 'row_id': ['a', 'b', 'c', 'd'],
        'inspection_at': pd.to_datetime(['2020-01-01'] * 4),
        'available_at': pd.to_datetime(['2020-01-02'] * 4),
        'distance_m': [1., 1., 12., 20.], 'angle_deg': [0., 0., 30., 60.],
        'label_mm': [5., 5., 4., 3.], 'wall_mm': [8., 8., np.nan, 8.],
        'is_beyond_pot': [False] * 4, 'description': ['corrosion'] * 4,
    })
    passport = pd.DataFrame({'id': ['1'], 'length_m': [20.], 'group_main': ['g']})
    return vtd, passport


def test_exact_replay_and_row_permutation_are_invariant():
    vtd, passport = fixture()
    expected, _ = stable_history(vtd, passport, '2021-01-01')
    replay = pd.concat([vtd, vtd.iloc[[1, 3]], vtd.iloc[[1]]], ignore_index=True).sample(frac=1, random_state=42)
    actual, diagnostic = stable_history(replay, passport, '2021-01-01')
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert diagnostic['duplicate_copies_removed'] == 3
    assert actual.records.sum() == 4


def test_distinct_row_ids_at_same_geometry_are_not_deduplicated():
    vtd, passport = fixture()
    history, diagnostic = stable_history(vtd, passport, '2021-01-01')
    assert diagnostic['duplicate_copies_removed'] == 0
    assert history.loc[history.segment_id.eq(0), 'records'].item() == 2


@pytest.mark.parametrize('field,value', [('label_mm', 4.9), ('distance_m', 2.), ('available_at', pd.Timestamp('2020-01-03'))])
def test_conflicting_eligible_identity_is_rejected(field, value):
    vtd, passport = fixture()
    conflict = vtd.iloc[[0]].copy(); conflict[field] = value
    with pytest.raises(ValueError, match='Conflicting eligible'):
        stable_history(pd.concat([vtd, conflict], ignore_index=True), passport, '2021-01-01')


def test_unavailable_conflict_or_malformed_identity_cannot_poison_history():
    vtd, passport = fixture()
    expected, _ = stable_history(vtd, passport, '2021-01-01')
    late = vtd.iloc[[0]].copy()
    late['available_at'] = pd.Timestamp('2022-01-01')
    late['label_mm'] = -1.e12; late['distance_m'] = np.inf
    malformed = late.copy(); malformed['row_id'] = pd.NA; malformed['id'] = pd.NA
    actual, diagnostic = stable_history(pd.concat([late, malformed, vtd], ignore_index=True), passport, '2021-01-01')
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert diagnostic['known_unavailable_rows'] == 2


@pytest.mark.parametrize('field,value', [('id', pd.NA), ('id', 'bad'), ('row_id', pd.NA), ('row_id', ' ')])
def test_missing_eligible_identity_is_rejected(field, value):
    vtd, passport = fixture(); vtd.loc[0, field] = value
    with pytest.raises(ValueError, match='identity'):
        stable_history(vtd, passport, '2021-01-01')


def test_quarantine_perforation_above_wall_and_terminal_policy():
    vtd, passport = fixture()
    vtd.loc[0, 'label_mm'] = 0.
    vtd.loc[2, 'label_mm'] = 9.  # Above wall is an observation, not deleted.
    vtd.loc[2, 'wall_mm'] = 8.
    extra = pd.concat([vtd.iloc[[0]]] * 4, ignore_index=True)
    extra['row_id'] = ['negative', 'infinite', 'outside', 'flagged']
    extra.loc[0, 'label_mm'] = -1.
    extra.loc[1, 'label_mm'] = np.inf
    extra.loc[2, 'distance_m'] = 20.1
    extra.loc[3, 'is_beyond_pot'] = True
    history, diagnostic = stable_history(pd.concat([vtd, extra], ignore_index=True), passport, '2021-01-01')
    assert diagnostic['assigned_rows'] == 4 and diagnostic['quarantined_rows'] == 4
    assert history.loc[history.segment_id.eq(0), 'min_mm'].item() == 0.
    assert history.loc[history.segment_id.eq(1), 'records'].item() == 2
    assert history.loc[history.segment_id.eq(1), 'wall_mm'].item() == 8.
    assert history.segment_id.max() == 1  # The exact endpoint belongs to the last segment.


def test_unknown_columns_do_not_create_observation_revisions():
    vtd, passport = fixture()
    copies = pd.concat([vtd, vtd], ignore_index=True)
    copies['untrusted_future_summary'] = np.arange(len(copies))
    expected, _ = stable_history(vtd, passport, '2021-01-01')
    actual, diagnostic = stable_history(copies, passport, '2021-01-01')
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert diagnostic['extra_columns_ignored'] == ['untrusted_future_summary']


def test_all_unavailable_records_ignore_even_absent_payload_schema():
    frame = pd.DataFrame({'inspection_at': [pd.Timestamp('2030-01-01')],
                          'available_at': [pd.Timestamp('2030-01-02')]})
    _, passport = fixture()
    history, diagnostic = stable_history(frame, passport, '2021-01-01')
    assert history.empty and diagnostic['canonical_rows'] == 0


def test_invalid_clocks_are_explicitly_excluded_and_source_is_unchanged():
    vtd, passport = fixture(); before = vtd.copy(deep=True)
    late = vtd.iloc[[0]].copy(); late['row_id'] = pd.NA
    late['available_at'] = pd.NaT
    reversed_clock = vtd.iloc[[0]].copy(); reversed_clock['row_id'] = pd.NA
    reversed_clock['available_at'] = pd.Timestamp('2019-01-01')
    actual, diagnostic = stable_history(pd.concat([vtd, late, reversed_clock], ignore_index=True), passport, '2021-01-01')
    expected, _ = stable_history(vtd, passport, '2021-01-01')
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    pd.testing.assert_frame_equal(vtd, before, check_exact=True)
    assert diagnostic['invalid_clock_rows'] == 1
    assert diagnostic['availability_before_inspection_rows'] == 1


def test_zero_delay_cutoff_is_exclusive_and_known_clocks_are_normalized():
    vtd, passport = fixture()
    _, diagnostic = stable_history(vtd, passport, '2020-01-02')
    assert diagnostic['canonical_rows'] == 0
    equivalent = vtd.copy()
    equivalent['inspection_at'] = equivalent.inspection_at.dt.tz_localize('UTC')
    equivalent['available_at'] = equivalent.available_at.dt.tz_localize('UTC')
    expected, _ = stable_history(vtd, passport, '2021-01-01')
    actual, _ = stable_history(equivalent, passport, '2021-01-01T00:00:00Z')
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)


def test_submicrosecond_clock_precision_is_not_silently_lost():
    vtd, passport = fixture()
    vtd['available_at'] = pd.to_datetime([
        '2020-01-02T00:00:00.000000123', '2020-01-02', '2020-01-02', '2020-01-02'], format='mixed')
    cutoff = pd.Timestamp('2020-01-02T00:00:00.000000124')
    history, diagnostic = stable_history(vtd, passport, cutoff)
    assert diagnostic['assigned_rows'] == 4
    assert history.loc[history.segment_id.eq(0), 'available_at'].item() == vtd.available_at.iloc[0]
    _, exact = stable_history(vtd, passport, vtd.available_at.iloc[0])
    assert exact['assigned_rows'] == 3


def test_heterogeneous_iso_clocks_are_equivalent_and_row_order_independent():
    vtd, passport = fixture()
    expected, _ = stable_history(vtd, passport, '2021-01-01')
    vtd['inspection_at'] = ['2020-01-01', '2020-01-01T00:00:00',
                            '2020-01-01T00:00:00Z', '2020-01-01T03:00:00+03:00']
    vtd['available_at'] = ['2020-01-02T00:00:00Z', '2020-01-02',
                           '2020-01-02T03:00:00+03:00', '2020-01-02T00:00:00']
    for frame in (vtd, vtd.iloc[::-1]):
        actual, diagnostic = stable_history(frame, passport, '2021-01-01')
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)
        assert diagnostic['invalid_clock_rows'] == 0
        assert diagnostic['assigned_rows'] == len(vtd)


def test_normalized_numeric_and_boolean_copies_share_identity():
    vtd, passport = fixture()
    replay = vtd.iloc[[0]].copy()
    replay['id'] = '1.0'; replay['label_mm'] = '5,0'; replay['wall_mm'] = '8.0'
    replay['is_beyond_pot'] = 'false'
    expected, _ = stable_history(vtd, passport, '2021-01-01')
    actual, diagnostic = stable_history(pd.concat([vtd, replay], ignore_index=True), passport, '2021-01-01')
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert diagnostic['duplicate_copies_removed'] == 1


def test_float_payload_preserves_binary_values_in_numeric_and_mixed_columns():
    vtd, _ = fixture()
    for name in ('distance_m', 'label_mm', 'wall_mm', 'angle_deg'):
        vtd[name] = np.nextafter(vtd[name].to_numpy(), np.inf)
    expected = vtd.sort_values(['id', 'inspection_at', 'row_id']).reset_index(drop=True)
    canonical, _ = canonical_records(vtd, '2021-01-01')
    for name in ('distance_m', 'label_mm', 'wall_mm', 'angle_deg'):
        np.testing.assert_array_equal(canonical[name], expected[name], strict=True)
    replay = vtd.iloc[[0]].copy()
    for name in ('distance_m', 'label_mm', 'wall_mm', 'angle_deg'):
        replay[name] = repr(replay[name].iloc[0].item())
    actual, diagnostic = canonical_records(pd.concat([vtd, replay], ignore_index=True), '2021-01-01')
    pd.testing.assert_frame_equal(actual, canonical, check_exact=True)
    assert diagnostic['duplicate_copies_removed'] == 1
