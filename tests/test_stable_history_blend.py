"""Numerical conditioning without introducing a target-dependent decision."""
import numpy as np
import pandas as pd
import pytest

from pipetwin.recipe import history_blend
from pipetwin.blend import (
    THICKNESS_FLOOR_MM, _zscore_floor, diagnose_history_blend, stable_history_blend,
)


def profile(n=60):
    ids = np.arange(n)
    t = ids / 4.
    prediction = 6 + .2 * np.sin(t)
    previous = pd.DataFrame({'segment_id': ids, 'min_mm': 6 + .3 * np.sin(t),
                             'wall_mm': 8., 'records': np.exp(2 - .3 * np.sin(t))})
    return ids, prediction, previous


def test_normal_channels_keep_legacy_arithmetic_exactly():
    ids, prediction, previous = profile()
    expected = history_blend(prediction, ids, previous)
    np.testing.assert_array_equal(stable_history_blend(prediction, ids, previous), expected)
    row = diagnose_history_blend(prediction, ids, previous)['blocks'][0]
    assert not any(row[name] for name in ('base_floor_active', 'minimum_floor_active',
                                        'density_floor_active', 'shape_floor_active'))


def test_row_order_and_history_order_are_irrelevant():
    ids, prediction, previous = profile()
    expected = stable_history_blend(prediction, ids, previous)
    order = np.random.default_rng(7).permutation(len(ids))
    actual = stable_history_blend(prediction[order], ids[order], previous.sample(frac=1, random_state=42))
    np.testing.assert_array_equal(actual, expected[order])


def test_duplicate_history_is_rejected():
    ids, prediction, previous = profile()
    with pytest.raises(ValueError, match='one inspection row'):
        stable_history_blend(prediction, ids, pd.concat([previous, previous.iloc[:1]]))


def test_tiny_historical_variation_is_not_inflated_to_a_full_channel():
    ids, prediction, previous = profile()
    previous['records'] = 3.
    previous['min_mm'] = 6.
    control = stable_history_blend(prediction, ids, previous)
    old_control = history_blend(prediction, ids, previous)
    changed = previous.copy()
    changed['min_mm'] += 1.e-9 * np.cos(ids / 4.)
    stable_delta = np.max(np.abs(stable_history_blend(prediction, ids, changed) - control))
    old_delta = np.max(np.abs(history_blend(prediction, ids, changed) - old_control))
    assert old_delta > 1.e-3
    assert stable_delta < 1.e-4
    assert stable_delta < old_delta * 1.e-3
    assert diagnose_history_blend(prediction, ids, changed)['blocks'][0]['minimum_floor_active']


def test_floor_map_obeys_its_l2_sensitivity_bound():
    rng = np.random.default_rng(42)
    for amplitude in (1.e-8, 1.e-4, .1):
        first = amplitude * rng.normal(size=50)
        second = first + amplitude * rng.normal(size=50)
        a, _ = _zscore_floor(first, THICKNESS_FLOOR_MM)
        b, _ = _zscore_floor(second, THICKNESS_FLOOR_MM)
        assert np.linalg.norm(a - b) <= np.linalg.norm(first - second) / THICKNESS_FLOOR_MM + 1.e-10


def test_nearly_cancelling_channels_are_not_reinflated():
    n = 60
    ids = np.arange(n)
    t = 2 * np.pi * ids / n
    smoothing = np.zeros((n, n))
    for i in range(n):
        selected = np.arange(max(0, i - 1), min(n, i + 2))
        smoothing[i, selected] = 1. / len(selected)
    prediction = 6 + .2 * np.sin(t) + .001 * np.sin(2 * t)
    minimum = np.linalg.solve(smoothing, 6 + .3 * np.sin(t + 2 * np.pi / 3))
    log_counts = np.linalg.solve(smoothing, 5 - .3 * np.sin(t + 4 * np.pi / 3))
    previous = pd.DataFrame({'segment_id': ids, 'min_mm': minimum, 'wall_mm': 8.,
                             'records': np.expm1(log_counts)})
    stable = stable_history_blend(prediction, ids, previous)
    legacy = history_blend(prediction, ids, previous)
    assert np.isfinite(stable).all()
    assert np.max(np.abs(stable - prediction)) < np.max(np.abs(legacy - prediction)) * .1
    row = diagnose_history_blend(prediction, ids, previous)['blocks'][0]
    assert row['shape_floor_active'] and not row['zero_shape_base_fallback']


def test_near_zero_channel_agreement_continuously_returns_to_base():
    n = 60
    ids = np.arange(n)
    t = 2 * np.pi * ids / n
    smoothing = np.zeros((n, n))
    for i in range(n):
        selected = np.arange(max(0, i - 1), min(n, i + 2))
        smoothing[i, selected] = 1. / len(selected)
    minimum = np.linalg.solve(smoothing, 6 + .3 * np.sin(t + 2 * np.pi / 3))
    log_counts = np.linalg.solve(smoothing, 5 - .3 * np.sin(t + 4 * np.pi / 3))
    previous = pd.DataFrame({'segment_id': ids, 'min_mm': minimum, 'wall_mm': 8.,
                             'records': np.expm1(log_counts)})
    changes = []
    for perturbation in (1.e-3, 1.e-5, 1.e-7):
        prediction = 6 + .2 * np.sin(t) + perturbation * np.sin(2 * t)
        candidate = stable_history_blend(prediction, ids, previous)
        changes.append(float(np.max(np.abs(candidate - prediction))))
    assert changes[2] < changes[1] < changes[0]
    assert changes[2] < changes[0] * 1.e-3


def test_zero_shape_returns_the_exact_base_not_a_flat_median(monkeypatch):
    # Exercise the declared zero-shape branch explicitly; the three channels
    # form an exact cancelling triple while the original base is nonconstant.
    from pipetwin import blend
    ids, prediction, previous = profile()
    pattern = np.tile([-1., 0., 1.], len(ids) // 3)
    sequence = iter((pattern, -pattern, np.zeros(len(ids))))
    monkeypatch.setattr(blend, '_zscore_floor', lambda values, floor: (next(sequence), 1.))
    np.testing.assert_array_equal(stable_history_blend(prediction, ids, previous), prediction)


def test_continuous_bridge_preserves_the_base_median(monkeypatch):
    from pipetwin import blend
    ids, prediction, previous = profile()
    # Asymmetric source/shape medians make a plain weighted sum drift in level.
    prediction = 6 + np.linspace(0, 1, len(ids)) ** 2
    shape = .2 * np.linspace(-1, 1, len(ids)) ** 3
    sequence = iter((shape, np.zeros(len(ids)), np.zeros(len(ids))))
    monkeypatch.setattr(blend, '_zscore_floor', lambda values, floor: (next(sequence), 1.))
    candidate = stable_history_blend(prediction, ids, previous)
    assert np.median(candidate) == pytest.approx(np.median(prediction), abs=1e-14)
    assert not np.array_equal(candidate, prediction)


def test_constant_and_unsupported_cases_are_exact():
    ids, _, previous = profile()
    prediction = np.full(len(ids), 6.)
    previous[['min_mm', 'records']] = [6., 3.]
    np.testing.assert_array_equal(stable_history_blend(prediction, ids, previous), prediction)
    np.testing.assert_array_equal(stable_history_blend(prediction[:5], ids[:5], previous), prediction[:5])
    np.testing.assert_array_equal(stable_history_blend(prediction, ids, pd.DataFrame()), prediction)
    previous['wall_mm'] = np.nan
    np.testing.assert_array_equal(stable_history_blend(prediction, ids, previous), prediction)


def test_deep_coherent_pit_preserves_legacy_response_when_floors_inactive():
    ids, prediction, previous = profile()
    pit = (ids >= 20) & (ids <= 25)
    prediction[pit] -= .4
    previous.loc[pit, 'min_mm'] -= .4
    previous.loc[pit, 'records'] += 10.
    changed = previous.copy(); changed.loc[pit, 'min_mm'] -= .2
    for history in (previous, changed):
        np.testing.assert_array_equal(stable_history_blend(prediction, ids, history),
                                      history_blend(prediction, ids, history))
    before = stable_history_blend(prediction, ids, previous)
    after = stable_history_blend(prediction, ids, changed)
    assert np.mean(after[pit] - before[pit]) < 0


@pytest.mark.parametrize('boundary', ['gap', 'wall'])
def test_physical_blocks_are_separate(boundary):
    ids, prediction, previous = profile(60)
    options = {}
    if boundary == 'gap':
        ids[30:] += 10
        previous['segment_id'] = ids
    else:
        wall = np.r_[np.full(30, 8.), np.full(30, 6.)]
        options['reference_wall_mm'] = wall
    actual = stable_history_blend(prediction, ids, previous, **options)
    expected = np.concatenate([stable_history_blend(prediction[sl], ids[sl], previous.iloc[sl])
                               for sl in (slice(0, 30), slice(30, 60))])
    np.testing.assert_array_equal(actual, expected)
    changed = prediction.copy(); changed[30:] += 1.
    np.testing.assert_array_equal(stable_history_blend(changed, ids, previous, **options)[:30], actual[:30])


@pytest.mark.parametrize('kind', ['duplicate_ids', 'fractional_id', 'nan_prediction', 'negative_count'])
def test_invalid_inputs_fail_closed(kind):
    ids, prediction, previous = profile()
    if kind == 'duplicate_ids':
        ids[0] = ids[1]
    elif kind == 'fractional_id':
        ids = ids.astype(float); ids[0] = .5
    elif kind == 'nan_prediction':
        prediction[0] = np.nan
    else:
        previous.loc[0, 'records'] = -1.
    with pytest.raises(ValueError):
        stable_history_blend(prediction, ids, previous)
