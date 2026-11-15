"""Scenario uncertainty is deterministic, causal and preserves submitted points."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from pipetwin.data import load_data
from pipetwin.ingest import canonical_records
from pipetwin.predictor import ROOT
from pipetwin.uncertainty import (
    INTERVAL_KIND, build_uncertainty, cold_donor_levels, measurement_scenarios,
    summarize_case,
)


@pytest.fixture(scope='module')
def real_uncertainty():
    raw = load_data(ROOT / 'data')
    frame, method, scenarios = build_uncertainty(raw)
    return raw, frame, method, scenarios


def test_actual_cases_preserve_every_submitted_point_and_bounds(real_uncertainty):
    _, frame, method, scenarios = real_uncertainty
    submitted = pd.read_csv(ROOT / 'result.csv', dtype={'id': str})
    pd.testing.assert_frame_equal(frame[['id', 'segment_id']], submitted[['id', 'segment_id']])
    np.testing.assert_array_equal(frame.prediction_mm, submitted.thickness_pred)
    assert len(frame) == 2000
    assert not frame.duplicated(['id', 'segment_id', 'target_date']).any()
    assert frame.interval_kind.eq(INTERVAL_KIND).all()
    assert (frame.lower_mm <= frame.prediction_mm).all()
    assert (frame.prediction_mm <= frame.upper_mm).all()
    assert (frame.lower_mm <= frame.scenario_p10_mm).all()
    assert (frame.scenario_p10_mm <= frame.scenario_p90_mm).all()
    assert (frame.scenario_p90_mm <= frame.upper_mm).all()
    assert frame.lower_mm.ge(0).all()
    assert frame.loc[frame.id.eq('1250022871'), 'upper_mm'].le(8).all()
    assert frame.loc[frame.id.eq('1250009583'), 'upper_mm'].le(4.5).all()
    assert method['case_scenario_counts'] == {'case_1': 13, 'case_2': 15}
    assert not method['calibrated_coverage'] and method['coverage_probability'] is None
    assert not method['future_labels_used'] and not method['parameter_fitting']
    assert len(scenarios) == 525 * 13 + 1475 * 15


def test_reordered_input_and_unavailable_poison_preserve_full_envelope(real_uncertainty):
    raw, expected, _, expected_scenarios = real_uncertainty
    changed = raw.vtd.copy()
    future = changed.inspection_at.ge(pd.Timestamp('2023-12-01'))
    changed.loc[future, ['label_mm', 'wall_mm', 'distance_m', 'angle_deg']] = np.nan
    late = changed.loc[changed.inspection_at.lt(pd.Timestamp('2022-07-01'))].iloc[:1].copy()
    late['available_at'] = pd.Timestamp('2024-01-01')
    late['label_mm'] = -1.e20; late['distance_m'] = np.inf
    invalid_late = late.copy(); invalid_late['id'] = pd.NA; invalid_late['row_id'] = pd.NA
    changed = pd.concat([changed, late, invalid_late], ignore_index=True).sample(frac=1, random_state=128)
    actual, _, actual_scenarios = build_uncertainty(replace(raw, vtd=changed))
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    pd.testing.assert_frame_equal(actual_scenarios, expected_scenarios, check_exact=True)


def test_cold_donor_range_uses_only_pre_case_history(real_uncertainty):
    raw, _, method, _ = real_uncertainty
    changed = raw.vtd.copy()
    future = changed.inspection_at.ge(pd.Timestamp('2022-07-01'))
    changed.loc[future, ['label_mm', 'wall_mm', 'distance_m']] = 1.e12
    level = cold_donor_levels(replace(raw, vtd=changed))
    assert level == method['case_donor_levels']['case_2']
    assert pd.Timestamp(level['latest_donor_available']) < pd.Timestamp('2022-07-01')
    assert level['q25_level_mm'] < level['point_level_mm'] < level['q75_level_mm']


def test_noise_draws_and_dropout_are_permutation_invariant():
    records = pd.DataFrame({'id': ['1'] * 10 + ['2'] * 10,
        'inspection_at': pd.Timestamp('2018-01-01'), 'row_id': np.arange(20).astype(str),
        'distance_m': np.arange(20, dtype=float) * 3.1, 'angle_deg': 95., 'label_mm': 4.})
    shuffled = records.sample(frac=1, random_state=9).reset_index(drop=True)
    for (name, a, definition), (other, b, other_definition) in zip(measurement_scenarios(records), measurement_scenarios(shuffled)):
        assert name == other and definition == other_definition
        a = a.sort_values('row_id').reset_index(drop=True)
        b = b.sort_values('row_id').reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_envelope_includes_rounding_anchor_and_clips_only_physical_bounds():
    clean = pd.DataFrame({'id': ['1', '1'], 'segment_id': [0, 1], 'target_date': '2023-01-01', 'prediction_mm': [1.000049, 1.999951]})
    scenarios = [clean.copy(), clean.assign(prediction_mm=[-3., 9.])]
    actual = summarize_case(clean, scenarios, 2.)
    np.testing.assert_array_equal(actual.prediction_mm, [1., 2.])
    np.testing.assert_array_equal(actual.lower_mm, [0., 1.999951])
    np.testing.assert_array_equal(actual.upper_mm, [1.000049, 2.])
    wrong = clean.assign(segment_id=[0, 2])
    with pytest.raises(ValueError, match='key support'):
        summarize_case(clean, [wrong], 2.)


def test_cli_adds_sidecars_without_touching_existing_submission(real_uncertainty, tmp_path, monkeypatch):
    import sys
    from pipetwin import uncertainty
    raw, frame, method, scenarios = real_uncertainty
    original = b'id,segment_id,thickness_pred\r\nkept-verbatim\r\n'
    (tmp_path / 'result.csv').write_bytes(original)
    monkeypatch.setattr(uncertainty, 'load_data', lambda _: raw)
    monkeypatch.setattr(uncertainty, 'build_uncertainty', lambda *args, **kwargs: (frame, method, scenarios))
    monkeypatch.setattr(sys, 'argv', ['uncertainty', '--output', str(tmp_path)])
    uncertainty.main()
    assert (tmp_path / 'result.csv').read_bytes() == original
    for name in ('uncertainty.csv', 'uncertainty_method.json', 'scenario_predictions.csv.gz'):
        assert (tmp_path / name).is_file()
    before = (tmp_path / 'uncertainty.csv').read_bytes()
    with pytest.raises(SystemExit, match='Refusing to overwrite'):
        uncertainty.main()
    assert (tmp_path / 'uncertainty.csv').read_bytes() == before
