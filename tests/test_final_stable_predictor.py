"""Inference contracts and last-good publication for the frozen final recipe."""
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

from pipetwin import predictor
from pipetwin.data import RawData


@pytest.fixture
def sources(tmp_path):
    for version in (2, 3, 4):
        frame = pd.DataFrame({
            'example_id': ['example'] * 2, 'id': ['123'] * 2,
            'segment_id': [0, 1], 'target_date': ['2023-12-01'] * 2,
            'y_true': [5., np.nan], 'prediction_mm': np.array([5., 5.2]) + version / 10,
        })
        frame.to_csv(tmp_path / f'base_v{version}.csv.gz', index=False)
    for name, (pid, date, count, _) in predictor.CASES.items():
        segment = np.arange(count)
        frame = pd.DataFrame({
            'id': pid, 'segment_id': segment, 'target_date': date,
            'start_m': segment * 10, 'end_m': (segment + 1) * 10,
            'prediction_mm': 6.2 + .1 * np.sin(segment / 11) if name == 'case_1' else 4.4,
        })
        if name == 'case_1':
            frame['v2_prediction_mm'] = frame.prediction_mm - .2
        frame.to_csv(tmp_path / f'{name}_base.csv', index=False)
    return tmp_path


@pytest.fixture
def raw():
    passport = pd.DataFrame({
        'id': ['1250022871', '1250009583', '333'],
        'length_m': [5250., 14750., 30.], 'group_main': ['a', 'b', 'c'],
    })
    rows = []
    for segment in range(30):
        rows.append({'id': '1250022871', 'row_id': f'a{segment}',
                     'inspection_at': pd.Timestamp('2022-07-06'),
                     'available_at': pd.Timestamp('2022-07-07'),
                     'distance_m': segment * 10 + 5., 'wall_mm': 8.,
                     'label_mm': 5. + .03 * np.sin(segment), 'is_beyond_pot': False})
    for segment, minimum in enumerate([4., 4.2]):
        rows.append({'id': '333', 'row_id': f'c{segment}',
                     'inspection_at': pd.Timestamp('2014-01-01'),
                     'available_at': pd.Timestamp('2014-01-02'),
                     'distance_m': segment * 10 + 5., 'wall_mm': 4.5,
                     'label_mm': minimum, 'is_beyond_pot': False})
    return RawData(passport=passport, profile=pd.DataFrame(),
                   vtd=pd.DataFrame(rows), regime=pd.DataFrame())


@pytest.fixture
def geometry(monkeypatch):
    values = pd.DataFrame({'id': '1250009583', 'segment_id': np.arange(1475),
                           'height_relative_m': 1.e-8 * np.arange(1475)})
    monkeypatch.setattr(predictor, 'geometry_features', lambda *_: values.copy())
    return values


@pytest.mark.parametrize('column,value', [
    ('id', '999'), ('target_date', '2024-01-01'), ('y_true', 0.),
    ('y_true', np.nan), ('prediction_mm', np.inf),
])
def test_development_rejects_misaligned_full_keys_or_labels(sources, raw, column, value):
    path = sources / 'base_v3.csv.gz'
    frame = predictor._read(path)
    frame.loc[0, column] = value
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError):
        predictor.predict_development(raw, source_dir=sources)


def test_development_aligns_frozen_keys_instead_of_row_positions(sources, raw):
    original = predictor.predict_development(raw, source_dir=sources)
    for version in (3, 4):
        path = sources / f'base_v{version}.csv.gz'
        predictor._read(path).iloc[::-1].to_csv(path, index=False)
    reordered = predictor.predict_development(raw, source_dir=sources)
    pd.testing.assert_frame_equal(original, reordered)
    np.testing.assert_allclose(original.prediction_mm, [5.35, 5.55], rtol=0, atol=1.e-15)
    json.dumps(original.attrs, allow_nan=False)


def test_development_override_changes_only_v4_and_preserves_alignment(sources, raw):
    baseline = predictor.predict_development(raw, source_dir=sources)
    override = predictor._read(sources / 'base_v4.csv.gz').iloc[::-1].copy()
    override['prediction_mm'] += .2
    changed = predictor.predict_development(raw, version_frame=override, source_dir=sources)
    np.testing.assert_allclose(changed.prediction_mm, baseline.prediction_mm + .2)


def test_development_labels_are_reporting_only(sources, raw):
    before = predictor.predict_development(raw, source_dir=sources)
    for version in (2, 3, 4):
        path = sources / f'base_v{version}.csv.gz'
        frame = predictor._read(path)
        frame['y_true'] = [1000., -1000.]
        frame.to_csv(path, index=False)
    after = predictor.predict_development(raw, source_dir=sources)
    np.testing.assert_array_equal(before.prediction_mm, after.prediction_mm)


def test_height_interpolates_sorted_physical_grid_and_restores_query_order():
    query = pd.DataFrame({'segment_id': [3, 0, 2, 1]})
    geometry = pd.DataFrame({'id': ['1250009583'] * 3, 'segment_id': [3, 0, 1],
                             'height_relative_m': [30., 0., np.nan]})
    actual = predictor._height_in_query_order(query, geometry, '1250009583')
    np.testing.assert_array_equal(actual, [30., 0., 20., 10.])
    with pytest.raises(ValueError, match='Ambiguous'):
        predictor._height_in_query_order(query, pd.concat([geometry, geometry.iloc[:1]]), '1250009583')
    geometry.loc[0, 'height_relative_m'] = np.inf
    with pytest.raises(ValueError, match='Infinite'):
        predictor._height_in_query_order(query, geometry, '1250009583')


def test_cases_use_only_available_payload_and_keep_static_height_units(sources, raw, geometry):
    cases = predictor.predict_cases(raw, source_dir=sources)
    poison = raw.vtd.iloc[:1].copy()
    poison['inspection_at'] = pd.Timestamp('2024-01-01')
    poison['available_at'] = pd.Timestamp('2024-01-02')
    poison['id'] = None
    poison['distance_m'] = 'unavailable-invalid-distance'
    poison['label_mm'] = np.inf
    changed_raw = replace(raw, vtd=pd.concat([raw.vtd, poison], ignore_index=True))
    poisoned_cases = predictor.predict_cases(changed_raw, source_dir=sources)
    for case in cases:
        pd.testing.assert_frame_equal(cases[case], poisoned_cases[case])
        json.dumps(poisoned_cases[case].attrs, allow_nan=False)
    expected = 4.1 + .07 * predictor.build.zscore(geometry.height_relative_m)
    np.testing.assert_allclose(cases['case_2'].prediction_mm, expected, rtol=0, atol=1.e-15)


def test_case_prediction_is_row_order_invariant(sources, raw, geometry):
    original = predictor.predict_cases(raw, source_dir=sources)
    for case in predictor.CASES:
        path = sources / f'{case}_base.csv'
        predictor._read(path).iloc[::-1].to_csv(path, index=False)
    reordered = predictor.predict_cases(raw, source_dir=sources)
    for case in original:
        assert reordered[case].segment_id.is_monotonic_decreasing
        np.testing.assert_array_equal(original[case].prediction_mm,
                                      reordered[case].sort_values('segment_id').prediction_mm)


def test_case_query_must_match_passport_terminal_geometry(sources, raw, geometry):
    changed = raw.passport.copy()
    changed.loc[changed.id.eq('1250022871'), 'length_m'] -= .1
    with pytest.raises(ValueError, match='geometry differs'):
        predictor.predict_cases(replace(raw, passport=changed), source_dir=sources)


def test_semantic_hardening_and_legacy_clean_cases_match(sources, raw, geometry):
    robust = predictor.predict_cases(raw, source_dir=sources, numerical_guard=False)
    legacy = predictor.predict_cases(raw, source_dir=sources, robust=False)
    for case in robust:
        np.testing.assert_array_equal(robust[case].prediction_mm, legacy[case].prediction_mm)


@pytest.fixture
def submission():
    pieces = []
    for pid, _, count, wall in predictor.CASES.values():
        pieces.append(pd.DataFrame({'id': pid, 'segment_id': np.arange(count),
                                     'thickness_pred': wall - 1.}))
    return pd.concat(pieces, ignore_index=True)


def test_submission_schema_complete_grid_bounds_and_rounding(sources, raw, geometry):
    cases = predictor.predict_cases(raw, source_dir=sources)
    result = predictor.to_submission(cases)
    assert result.shape == (2000, 3)
    assert result.id.iloc[0] == '1250022871'
    assert list(result.columns) == ['id', 'segment_id', 'thickness_pred']
    np.testing.assert_array_equal(result.thickness_pred, result.thickness_pred.round(4))
    cases['case_1'].loc[0, 'target_date'] = '2024-01-01'
    with pytest.raises(ValueError, match='physical keys'):
        predictor.to_submission(cases)


@pytest.mark.parametrize('fault', ['missing', 'duplicate', 'pipe', 'nonfinite', 'bound', 'fractional'])
def test_invalid_submission_never_changes_last_good(tmp_path, submission, fault):
    path = tmp_path / 'result.csv'
    predictor.publish_result(submission, path)
    before = path.read_bytes()
    invalid = submission.copy()
    if fault == 'missing':
        invalid = invalid.iloc[:-1]
    elif fault == 'duplicate':
        invalid.loc[1, 'segment_id'] = 0
    elif fault == 'pipe':
        invalid.loc[0, 'id'] = '999'
    elif fault == 'nonfinite':
        invalid.loc[0, 'thickness_pred'] = np.nan
    elif fault == 'bound':
        invalid.loc[0, 'thickness_pred'] = 8.01
    else:
        invalid['segment_id'] = invalid.segment_id.astype(float)
        invalid.loc[0, 'segment_id'] = .5
    with pytest.raises(ValueError):
        predictor.publish_result(invalid, path)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_atomic_replace_failure_preserves_old_bytes_and_cleans_owned_temp(tmp_path, submission, monkeypatch):
    path = tmp_path / 'result.csv'
    predictor.publish_result(submission, path)
    before = path.read_bytes()
    unrelated = tmp_path / '.other-result.csv.tmp'
    unrelated.write_text('do not touch', encoding='utf-8')
    changed = submission.copy()
    changed.loc[0, 'thickness_pred'] += .1

    def fail_replace(*_):
        raise PermissionError('simulated open Windows destination')

    monkeypatch.setattr(predictor.os, 'replace', fail_replace)
    with pytest.raises(PermissionError):
        predictor.publish_result(changed, path)
    assert path.read_bytes() == before
    assert unrelated.read_text(encoding='utf-8') == 'do not touch'
    assert set(tmp_path.iterdir()) == {path, unrelated}


def test_fsync_failure_preserves_last_good_file(tmp_path, submission, monkeypatch):
    path = tmp_path / 'result.csv'
    predictor.publish_result(submission, path)
    before = path.read_bytes()
    changed = submission.copy()
    changed.loc[0, 'thickness_pred'] += .1

    def fail_fsync(*_):
        raise OSError('simulated flush failure')

    monkeypatch.setattr(predictor.os, 'fsync', fail_fsync)
    with pytest.raises(OSError):
        predictor.publish_result(changed, path)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_identical_submission_is_byte_preserving_and_json_metadata(tmp_path, submission):
    path = tmp_path / 'result.csv'
    path.write_bytes(submission.to_csv(index=False, lineterminator='\r\n').encode('utf-8'))
    before = path.read_bytes()
    report = predictor.publish_result(submission.iloc[::-1], path)
    assert report['published'] is False
    assert report['reason'] == 'already_identical'
    assert path.read_bytes() == before
    json.dumps(report, allow_nan=False)

