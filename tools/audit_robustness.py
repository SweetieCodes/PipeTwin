"""Fixed perturbation audit. No stressed future-label scoring or fitting."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pipetwin.data import load_data
from pipetwin.ingest import stable_history
from pipetwin.predictor import predict_cases,predict_development
TOL=1e-12

def ordered(frame):
    keys = ['id', 'target_date', 'segment_id']
    return frame.sort_values(keys, kind='stable').reset_index(drop=True)

def compare(a, b):
    a, b = ordered(a), ordered(b)
    keys = ['id', 'target_date', 'segment_id']
    if not a[keys].equals(b[keys]):
        raise ValueError('Compared physical key supports differ')
    delta = np.abs(a.prediction_mm.to_numpy() - b.prediction_mm.to_numpy())
    return {'max_abs_delta_mm': float(delta.max()), 'mean_abs_delta_mm': float(delta.mean()),
            'round4_exact': bool(np.array_equal(a.prediction_mm.round(4), b.prediction_mm.round(4)))}

def require_exact(a, b):
    result = compare(a, b)
    if result['max_abs_delta_mm'] > TOL or not result['round4_exact']:
        raise ValueError(f'Zero-control/invariance gate failed: {result}')
    return result

def fingerprint(frame):
    frame = ordered(frame)
    identity = frame[['id', 'target_date', 'segment_id']].to_csv(index=False).encode()
    values = frame.prediction_mm.to_numpy(dtype='<f8').tobytes()
    return hashlib.sha256(identity + values).hexdigest()

def snapshot(raw, robust):
    return {'development': predict_development(raw, robust=robust), **predict_cases(raw, robust=robust)}

def sensitivity(clean, stressed):
    rows = []
    clean, stressed = ordered(clean), ordered(stressed)
    compare(clean, stressed)
    for (pid, date), positions in clean.groupby(['id', 'target_date'], sort=True).indices.items():
        a, b = clean.iloc[positions], stressed.iloc[positions]
        av, bv = a.prediction_mm.to_numpy(), b.prediction_mm.to_numpy()
        k = max(1, int(np.ceil(.1 * len(a))))
        lowest_a = set(a.segment_id.iloc[np.argsort(av, kind='stable')[:k]])
        lowest_b = set(b.segment_id.iloc[np.argsort(bv, kind='stable')[:k]])
        rows.append({'id': pid, 'target_date': date, 'grid_rows': len(a),
                     'mean_abs_delta_mm': float(np.abs(bv - av).mean()),
                     'max_abs_delta_mm': float(np.abs(bv - av).max()),
                     'median_delta_mm': float(np.median(bv) - np.median(av)),
                     'lowest10_k': k, 'lowest10_retention': len(lowest_a & lowest_b) / k})
    return {'versus_clean': compare(clean, stressed), 'per_pipe_date': rows,
            'prediction_sha256': fingerprint(stressed)}

def _rng(seed, pid, date, cell):
    # A cell does not depend on row order, duplicate counts or future campaigns.
    digest = hashlib.sha256(f'{seed}|{pid}|{pd.Timestamp(date).isoformat()}|{cell}'.encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], 'little'))

def stress_inputs(raw):
    v = raw.vtd
    yield 'zero', True, v.copy()
    yield 'row_permutation', True, v.sample(frac=1, random_state=73).reset_index(drop=True)
    yield 'full_replay', True, pd.concat([v, v], ignore_index=True)
    yield 'selective_replay_every_third', True, pd.concat([v, v.iloc[::3]], ignore_index=True)
    future = v.copy()
    mask = future.inspection_at.ge(pd.Timestamp('2023-12-01'))
    future.loc[mask, ['label_mm', 'wall_mm', 'distance_m', 'angle_deg']] = 1.e9
    conflict = future.loc[mask].iloc[:1].copy()
    conflict['label_mm'] = -1.e9
    late = v.loc[v.inspection_at.lt(pd.Timestamp('2022-07-01'))].iloc[:1].copy()
    late['available_at'] = pd.Timestamp('2024-01-01')
    late['label_mm'] = -1.e9
    # Both an ambiguous late revision and a late row with invalid identity
    # must be excluded by the availability clock before reading their payload.
    malformed = late.copy(); malformed['id'] = pd.NA; malformed['row_id'] = pd.NA
    future = pd.concat([future, conflict, late, malformed], ignore_index=True)
    yield 'unavailable_payload_poison', True, future
    bad = v.loc[v.inspection_at.lt(pd.Timestamp('2022-07-01')) & v.label_mm.notna()].iloc[:1].copy()
    bad['row_id'] = 'STRESS_NEW_INVALID_COORDINATE'
    bad['distance_m'] = np.nan
    yield 'new_invalid_past_coordinate', True, pd.concat([v, bad], ignore_index=True)
    biased = v.copy(); biased['label_mm'] += .1
    yield 'thickness_bias_plus_0p1mm', False, biased
    drift = v.copy()
    drift['label_mm'] += .05 * np.sin(2 * np.pi * drift.distance_m / 80)
    yield 'sine_drift_0p05mm_80m', False, drift
    for seed in (17, 29, 43):
        noisy = v.copy()
        cells = (np.floor(v.distance_m).astype('Int64').astype(str) + ':'
                 + np.floor(v.angle_deg / 30).astype('Int64').astype(str))
        keys = pd.DataFrame({'id': v.id, 'date': v.inspection_at, 'cell': cells})
        perturbation = np.zeros(len(v))
        for (pid, date, cell), positions in keys.groupby(['id', 'date', 'cell'], sort=True).indices.items():
            perturbation[positions] = _rng(seed, pid, date, cell).normal(0, .03)
        noisy['label_mm'] += perturbation
        yield f'cell_noise_0p03mm_seed{seed}', False, noisy
    for offset in (-.25, .25):
        shifted = v.copy(); shifted['distance_m'] += offset
        yield f'coordinate_shift_{offset:+.2f}m', False, shifted
    for seed in (17, 29, 43):
        cells = np.floor(v.distance_m / 20).astype('Int64').astype(str)
        keys = pd.DataFrame({'id': v.id, 'date': v.inspection_at, 'cell': cells})
        drop = np.zeros(len(v), bool)
        for (pid, date, cell), positions in keys.groupby(['id', 'date', 'cell'], sort=True).indices.items():
            drop[positions] = _rng(seed, pid, date, cell).random() < .1
        yield f'block_dropout_20m_p0p1_seed{seed}', False, v.loc[~drop].copy()

def pit_checks(raw, clean):
    reports = []
    warm = [('development', part) for _, part in clean['development'].groupby('example_id', sort=True)]
    warm.append(('case_1', clean['case_1']))
    for dataset, query in warm:
        pid, cutoff = query.id.iloc[0], query.target_date.iloc[0]
        history, _ = stable_history(raw.vtd, raw.passport, cutoff)
        previous = history.loc[history.id.eq(pid)]
        previous = previous.loc[previous.date.eq(previous.date.max())]
        eligible = previous.loc[previous.segment_id.isin(query.segment_id) & previous.min_mm.ge(.5)].copy()
        if eligible.empty:
            raise ValueError('Declared past-pit stress has no supported segment')
        eligible['distance_to_centre'] = (eligible.segment_id - np.median(query.segment_id)).abs()
        chosen = eligible.sort_values(['distance_to_centre', 'segment_id']).iloc[0]
        v = raw.vtd.copy()
        mask = (v.id.eq(pid) & v.inspection_at.dt.normalize().eq(chosen.date)
                & (v.distance_m // 10).eq(chosen.segment_id) & v.label_mm.notna()
                & ~v.is_beyond_pot.astype(bool) & v.inspection_at.lt(pd.Timestamp(cutoff))
                & v.available_at.lt(pd.Timestamp(cutoff)))
        if not mask.any():
            raise ValueError('Past pit did not touch an available source observation')
        v.loc[mask, 'label_mm'] -= .5
        changed = replace(raw, vtd=v)
        control = snapshot(changed, False)[dataset]
        candidate = snapshot(changed, True)[dataset]
        agreement = require_exact(control, candidate)
        control = control.loc[control.id.eq(pid) & control.target_date.eq(cutoff)]
        candidate = candidate.loc[candidate.id.eq(pid) & candidate.target_date.eq(cutoff)]
        response = compare(query, candidate)
        reports.append({'dataset': dataset, 'id': pid, 'target_date': cutoff,
                        'past_date': str(chosen.date), 'past_segment_id': int(chosen.segment_id),
                        'changed_records': int(mask.sum()), 'source_pit_mm': -.5,
                        'legacy_response_preserved': agreement,
                        'response': response, 'candidate_sha256': fingerprint(candidate)})
    return reports

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/robustness.json')
    args=parser.parse_args()
    if args.output.exists(): raise SystemExit('Use a new output path')
    raw=load_data(ROOT/'data'); clean=snapshot(raw,True); oldclean=snapshot(raw,False)
    result={'scope':'Frozen upstream; final history ingestion sensitivity only','stresses':{}}
    for name,equivalent,vtd in stress_inputs(raw):
        trial=replace(raw,vtd=vtd); stable=snapshot(trial,True)
        item={'semantically_equivalent':equivalent,'stable':{},'legacy':{}}
        for dataset,frame in stable.items():
            if equivalent: require_exact(clean[dataset],frame)
            item['stable'][dataset]=sensitivity(clean[dataset],frame)
        try:
            old=snapshot(trial,False)
            item['legacy']={dataset:sensitivity(oldclean[dataset],frame) for dataset,frame in old.items()}
        except (ValueError,TypeError) as error:
            item['legacy_failure']=type(error).__name__
        result['stresses'][name]=item
        print(name,flush=True)
    result['pit_checks']=pit_checks(raw,clean)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print('Saved',args.output)
if __name__=='__main__': main()
