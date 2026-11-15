"""Native replay of released graph/kernel/tree weights with raw-data feature regeneration.

H1 is refitted from historical training features; H2 and residual heads load
non-executable NPZ arrays. Features are rebuilt from raw CSVs by default; graph/kernel/tree weights remain trained checkpoints.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from .upstream_common import MODEL_FEATURES, example_weights, prior_shape
from .upstream_graph import NoiseReconstructor
from .upstream_features import inputs, correction, features as temporal_inputs, bounded_location
from .upstream_heads import replay, position_predict
from .upstream_trees import ShapeForest

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / 'models/upstream'
KEYS = ['example_id', 'id', 'segment_id', 'target_date', 'y_true']
CASES = [('case_1', '1250022871', '2023-12-01', 'fold1'),
         ('case_2', '1250009583', '2022-07-01', 'fold0')]


def read_frame(path):
    frame = pd.read_csv(path, dtype={'id': str, 'example_id': str})
    for col in ('target_date', 'origin_date', 'label_available_at'):
        if col in frame:
            frame[col] = pd.to_datetime(frame[col])
    return frame


def h1_prediction(train, test):
    """Released empirical level model; fit only labels available before query."""
    if not train.label_available_at.lt(test.target_date.min()).all():
        raise ValueError('Training labels must precede the query')
    train = train.loc[np.isfinite(train.y_true)].copy()
    between = train.loc[train.case.eq('between_ili')]
    thermal = len(between) >= 20 and between.example_id.nunique() >= 2
    columns = (['reference_wall_mm', 'nominal_wall_mm', 'temperature_mean_c',
                'watercut_mean', 'velocity_mean', 'age_years', 'horizon_years',
                'height_relative_m', 'low_point_m', 'abs_slope', 'relative_distance']
               if thermal else [name for name in MODEL_FEATURES if not name.startswith('physics_')])
    x = train[columns].astype(float).replace([np.inf, -np.inf], np.nan)
    xt = test[columns].astype(float).replace([np.inf, -np.inf], np.nan)
    y = train.y_true.to_numpy(float)
    if thermal:
        medians = x.median().fillna(0)
        keep = (x.max() - x.min()).fillna(0).gt(1e-6)
        x = x.loc[:, keep].fillna(medians); xt = xt.loc[:, keep].fillna(medians)
        weights = example_weights(train)
        center = np.average(x, axis=0, weights=weights)
        scale = np.maximum(np.sqrt(np.average((x-center)**2, axis=0, weights=weights)), 1e-3)
        xt = (xt-center)/scale; x = (x-center)/scale
        model = Ridge(alpha=10.)
    else:
        model = CatBoostRegressor(loss_function='RMSE', depth=4, iterations=200,
            learning_rate=.04, l2_leaf_reg=5, random_seed=42, thread_count=1,
            task_type='CPU', verbose=False, allow_writing_files=False)
    model.fit(x, y, sample_weight=example_weights(train))
    prediction = model.predict(xt)
    if thermal:
        prediction += .5 * prior_shape(test, 1)
    return np.clip(prediction, 0, np.maximum(test.reference_wall_mm, test.initial_wall_mm))


def base_prediction(train, test, folder):
    h1 = h1_prediction(train, test)
    members = []
    for seed in (42, 7):
        model = NoiseReconstructor(train, seed, 'augment')
        with np.load(folder / f'h2_{seed}.npz', allow_pickle=False) as data:
            model.model.load_state_dict({k: torch.from_numpy(data[k]) for k in data.files})
        model.model.eval()
        members.append(model.predict(test, h1))
    return np.mean(members, axis=0)


def apply_v2(train, test, h2, fold, models):
    manifest = json.loads((models / 'manifest.json').read_text(encoding='utf-8'))
    cutoff = test.target_date.min()
    if not train.label_available_at.lt(cutoff).all() or pd.Timestamp(manifest['source_labels_available_at_max']) >= cutoff:
        raise ValueError('Model history unavailable at prediction cutoff')
    known = train.loc[train.case.eq('between_ili') & train.y_true.notna()]
    temporal_support = len(known) >= 20 and known.example_id.nunique() >= 2
    raw = np.zeros(len(test))
    branches = {}
    if temporal_support:
        q = temporal_inputs(test, h2)
        raw = np.mean([ShapeForest.load(MODELS / f'et_{seed}_{fold}.npz').raw(q) for seed in (42, 7)], axis=0)
        branches = {str(pid): 'shared_temporal_et' for pid in test.id.unique()}
    else:
        q = inputs(test, h2)
        for pid, idx in test.groupby('id', sort=True).indices.items():
            pid = str(pid)
            eligible = manifest['source_distinct_segments'].get(pid, 0) >= 20
            path = models / (f'records_{pid}.npz' if eligible else 'global_records.npz')
            raw[idx] = replay(q.iloc[idx].reset_index(drop=True), path)
            branches[pid] = 'local_record_svr2' if eligible else 'shared_record_svr2'
    for pid in test.loc[test.case.eq('cold_start'), 'id'].unique():
        branches[str(pid)] = 'unchanged_cold_h2_no_own_inspection'
    adjustment = correction(test, raw, 0.2)
    return (np.clip(np.asarray(h2, float) + adjustment, 0, test.reference_wall_mm.to_numpy(float)), branches)


def apply_v3(train, test, h2, fold, models):
    current, branches = apply_v2(train, test, h2, fold, MODELS / 'v2')
    manifest = json.loads((models / 'manifest.json').read_text(encoding='utf-8'))
    cutoff = test.target_date.min()
    known = train.loc[train.case.eq('between_ili') & train.y_true.notna()]
    supported = len(known) >= 20 and known.example_id.nunique() >= 2
    if supported:
        if pd.Timestamp(manifest['temporal_labels_available_at_max']) >= cutoff:
            raise ValueError('Unavailable temporal location labels')
        q = temporal_inputs(test, h2)
        field = np.mean([ShapeForest.load(models / f'temporal_raw_{seed}_{fold}.npz').raw(q) for seed in (42, 7)], axis=0)
    else:
        if pd.Timestamp(manifest['record_labels_available_at_max']) >= cutoff:
            raise ValueError('Unavailable record location labels')
        field = replay(inputs(test, h2), models / 'records_global_raw.npz')
    shift = bounded_location(test, field, 0.2)
    return (np.clip(current + shift, 0, test.reference_wall_mm.to_numpy(float)), shift, branches)


def apply_v4(train, test, h2, fold, models):
    manifest = json.loads((models / 'manifest.json').read_text(encoding='utf-8'))
    cutoff = test.target_date.min()
    if pd.Timestamp(manifest['source_labels_available_at_max']) >= cutoff or not train.label_available_at.lt(cutoff).all():
        raise ValueError('Unavailable v4 training history')
    v3, level, branches = apply_v3(train, test, h2, fold, MODELS / 'v3')
    known = train.loc[train.case.eq('between_ili') & train.y_true.notna()]
    if len(known) >= 20 and known.example_id.nunique() >= 2:
        return (v3, level, branches)
    v2, _ = apply_v2(train, test, h2, fold, MODELS / 'v2')
    q = inputs(test, h2)
    field = replay(q, models / 'full_global.npz')
    for pid, idx in test.groupby('id', sort=True).indices.items():
        pid = str(pid)
        local = manifest['source_distinct_segments'].get(pid, 0) >= 20
        if local:
            with np.load(models / f'position_{pid}.npz', allow_pickle=False) as arrays:
                field[idx] = position_predict(q.iloc[idx].reset_index(drop=True), arrays)
        branches[pid] = 'local_hidden_full_position_svr2' if local else 'shared_hidden_full_svr2'
    full = correction(test, field, 0.5)
    shape = correction(test, 0.5 * (v2 - np.asarray(h2, float) + full), 0.5)
    for pid in test.loc[test.case.eq('cold_start'), 'id'].unique():
        branches[str(pid)] = 'unchanged_cold_h2_no_own_inspection'
    return (np.clip(np.asarray(h2, float) + shape + level, 0, test.reference_wall_mm.to_numpy(float)), level, branches)


def assert_provenance(models=MODELS):
    manifest = json.loads((models / 'manifest.json').read_text(encoding='utf-8'))
    for name, expected in manifest['files'].items():
        if hashlib.sha256((models / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Frozen numerical model or feature snapshot changed: {name}')
    return manifest


def replay_all(output, *, cached_features=False):
    if output.exists():
        raise ValueError('Output must be a new directory')
    manifest = assert_provenance()
    inputs_root = MODELS
    feature_provenance = {'rebuilt_from_raw': False}
    if not cached_features:
        from .upstream_prepare import regenerate
        inputs_root = output / 'features'
        feature_provenance = regenerate(ROOT / 'data', inputs_root)
    frames = {version: [] for version in (2, 3, 4)}
    contexts = {}
    checks = []
    for fold in ('fold0', 'fold1'):
        folder = MODELS / fold
        train, test = read_frame(inputs_root / fold / 'train.csv.gz'), read_frame(inputs_root / fold / 'test.csv.gz')
        contexts[fold] = train
        h2 = base_prediction(train, test, folder)
        attacked = test.copy(); attacked['y_true'] = -1.e20
        np.testing.assert_array_equal(base_prediction(train, attacked, folder), h2)
        for version, function in ((2, apply_v2), (3, apply_v3), (4, apply_v4)):
            prediction = function(train, test, h2, fold, MODELS / f'v{version}')[0]
            np.testing.assert_array_equal(prediction, function(train, attacked, h2, fold, MODELS / f'v{version}')[0])
            frame = test[KEYS].copy(); frame['prediction_mm'] = prediction
            frames[version].append(frame)
        checks.append({'fold': fold, 'training_rows': len(train), 'query_rows': len(test),
                       'training_latest_available': str(train.label_available_at.max()),
                       'query_cutoff': str(test.target_date.min()), 'target_poisoning_exact': True})
        print(f'Replayed {fold}: {len(test)} development segments', flush=True)
    cases = {}
    for case, pid, date, fold in CASES:
        test = read_frame(inputs_root / f'{case}_inputs.csv.gz')
        if not test.id.eq(pid).all() or not test.target_date.eq(pd.Timestamp(date)).all():
            raise ValueError('Case feature snapshot identity mismatch')
        train = contexts[fold]
        h2 = base_prediction(train, test, MODELS / fold)
        v2 = apply_v2(train, test, h2, fold, MODELS / 'v2')[0]
        v3, shift, _ = apply_v3(train, test, h2, fold, MODELS / 'v3')
        v4 = apply_v4(train, test, h2, fold, MODELS / 'v4')[0]
        np.testing.assert_array_equal(v4, v3)
        columns = ['id', 'segment_id', 'target_date', 'origin_date', 'case', 'start_m', 'end_m', 'center_m']
        frame = test[columns].copy()
        frame['v2_prediction_mm'] = v2; frame['location_adjustment_mm'] = shift; frame['prediction_mm'] = v3
        cases[case] = frame
        print(f'Replayed {case}: {len(test)} requested segments', flush=True)
    if assert_provenance() != manifest:
        raise ValueError('Input identity changed during inference')
    output.mkdir(parents=True, exist_ok=True)
    for version, parts in frames.items():
        pd.concat(parts, ignore_index=True).to_csv(output / f'base_v{version}.csv.gz', index=False)
    for case, frame in cases.items():
        frame.to_csv(output / f'{case}_base.csv', index=False)
    report = {'mode': 'native_weight_replay_on_temporal_features',
              'feature_provenance': feature_provenance,
              'h1_refitted_from_historical_features': True,
              'h2_and_residual_weights_loaded': True, 'full_training_from_raw': False,
              'independent_holdout': False, 'checks': checks,
              'versions': {'numpy': np.__version__, 'pandas': pd.__version__, 'torch': torch.__version__},
              'model_manifest_sha256': hashlib.sha256((MODELS / 'manifest.json').read_bytes()).hexdigest()}
    (output / 'replay_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--cached-features', action='store_true', help='Use included temporal feature snapshots instead of rebuilding from raw CSVs')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        replay_all(args.output, cached_features=args.cached_features)


if __name__ == '__main__':
    main()
