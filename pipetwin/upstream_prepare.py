"""Rebuild temporal model features from the four original organizer CSVs."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .config import RunConfig
from .data import load_data, assign_segments, make_segment_grid
from .features import prepare_dataset, build_snapshot, geometry_features
from .upstream_quality import add_quality_features
from .upstream_validation import make_folds, validate_fold


def enrich(frame, assigned):
    return pd.concat([add_quality_features(part, assigned)
                      for _, part in frame.groupby('example_id', sort=False)]).reindex(frame.index)

def snapshot(raw, pid, target, config):
    target = pd.Timestamp(target)
    eligible = raw.vtd.loc[raw.vtd.inspection_at.lt(target) & raw.vtd.available_at.lt(target)]
    past = replace(raw, vtd=eligible, regime=raw.regime.loc[raw.regime.event_at.lt(target)].copy())
    assigned, _ = assign_segments(past.vtd, past.passport)
    geometry = geometry_features(make_segment_grid(past.passport, config.segment_length_m), past.profile)
    inspections = eligible.loc[eligible.id.eq(pid)]
    mode = 'between_ili' if len(inspections) else 'cold_start'
    origin = inspections.inspection_at.max() if len(inspections) else past.passport.loc[past.passport.id.eq(pid), 'commissioned_at'].iloc[0]
    query = enrich(build_snapshot(past, assigned, geometry, pid, target, origin, mode, config), assigned)
    query['y_true'] = np.nan
    query['target_observed'] = False
    return query


def regenerate(data_dir, output):
    if output.exists():
        raise ValueError('Feature output must be new')
    raw = load_data(data_dir)
    config = RunConfig(state_models=True, observation_features=True, threads=1)
    original_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in raw.source_files.values()}
    expected_path = Path(__file__).resolve().parents[1] / 'models/upstream/raw_source_sha256.json'
    expected = json.loads(expected_path.read_text(encoding='utf-8'))
    if original_hashes != expected:
        raise ValueError('Raw inputs differ from the released trained-model data; retraining/revalidation required')
    prepared = prepare_dataset(raw, config)
    assigned, _ = assign_segments(raw.vtd, raw.passport)
    prepared.frame = enrich(prepared.frame, assigned)
    folds = [f for f in make_folds(prepared.examples) if f.protocol == 'forward_known']
    if len(folds) != 2:
        raise ValueError('Released model expects the two declared forward folds')
    output.mkdir(parents=True)
    summaries = []
    for number, fold in enumerate(folds):
        validate_fold(fold, prepared.examples, group_column=config.group_column)
        frame = prepared.frame
        train = frame.loc[frame.example_id.isin(fold.train_example_ids)].copy()
        test = frame.loc[frame.example_id.isin(fold.test_example_ids)].copy()
        if not train.label_available_at.lt(fold.cutoff).all():
            raise ValueError('Training availability violates forward cutoff')
        folder = output / f'fold{number}'; folder.mkdir()
        for name, part in (('train', train), ('test', test)):
            part.sort_values(['example_id', 'segment_id'], inplace=True)
            part.to_csv(folder / f'{name}.csv.gz', index=False)
        summaries.append({'fold': f'fold{number}', 'cutoff': str(fold.cutoff),
                          'training_rows': len(train), 'query_rows': len(test),
                          'training_latest_available': str(train.label_available_at.max())})
    for case, pid, date in (('case_1', '1250022871', '2023-12-01'), ('case_2', '1250009583', '2022-07-01')):
        snapshot(raw, pid, date, config).to_csv(output / f'{case}_inputs.csv.gz', index=False)
    if original_hashes != {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in raw.source_files.values()}:
        raise ValueError('Raw inputs changed while preparing model features')
    proof = {'rebuilt_from_raw': True, 'raw_input_sha256': original_hashes,
             'temporal_folds': summaries, 'case_targets_read': False}
    (output / 'feature_provenance.json').write_text(json.dumps(proof, indent=2) + '\n', encoding='utf-8')
    return proof
