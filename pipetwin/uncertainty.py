"""Fixed conditional scenario envelopes, declared before interval evaluation.

Scenario set: clean; common thickness bias +/-0.1 mm; sinusoidal drift
+/-0.05 mm with wavelength 80 m; 1 m x 30 degree shared-cell Gaussian noise
sigma=0.03 mm (seeds 17,29,43); coordinate translation +/-0.25 m; 20 m block
removal probability 0.1 (seeds 17,29,43). Negative perturbed thickness clips to
zero. Cold case adds the earlier same-wall segment-ratio Q25/Q75 levels with
unchanged static height shape. Parameters are assumptions, never fitted to
future labels. Upstream forecasts remain frozen in every scenario.

These are scenario ranges, NOT calibrated confidence/prediction intervals.
Their p10/p90 are percentiles of the declared scenario ensemble, not estimated
quantiles of future true thickness. No coverage probability is claimed.
"""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

from .data import load_data
from .ingest import canonical_records, stable_history
from .predictor import CASES, ROOT, SRC, predict_cases, to_submission

SEEDS = (17, 29, 43)
INTERVAL_KIND = 'scenario_envelope_not_calibrated'
KEYS = ['id', 'segment_id', 'target_date']


def _cell_rng(seed, pid, date, cell):
    material = f'{seed}|{pid}|{pd.Timestamp(date).isoformat()}|{cell}'.encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(material).digest()[:8], 'little'))


def _cells(values, scale):
    numeric = pd.to_numeric(values, errors='coerce').replace([np.inf, -np.inf], np.nan)
    return np.floor(numeric / scale).astype('Int64').astype(str)


def measurement_scenarios(records):
    """Yield declared perturbations of already eligible, canonical observations."""
    yield 'clean', records.copy(), {'kind': 'unchanged'}
    for sign in (-1, 1):
        changed = records.copy()
        changed['label_mm'] = np.maximum(0, changed.label_mm + sign * .1)
        yield f'bias_{sign:+d}', changed, {'kind': 'common_thickness_bias', 'offset_mm': sign * .1}
    for sign in (-1, 1):
        changed = records.copy()
        changed['label_mm'] = np.maximum(0, changed.label_mm + sign * .05 * np.sin(2 * np.pi * changed.distance_m / 80))
        yield f'drift_{sign:+d}', changed, {'kind': 'sinusoidal_thickness_drift', 'amplitude_mm': sign * .05, 'wavelength_m': 80}
    cells = _cells(records.distance_m, 1) + ':' + _cells(records.angle_deg, 30)
    keys = pd.DataFrame({'id': records.id, 'date': records.inspection_at, 'cell': cells})
    for seed in SEEDS:
        changed = records.copy(); perturbation = np.zeros(len(records))
        for (pid, date, cell), positions in keys.groupby(['id', 'date', 'cell'], sort=True).indices.items():
            perturbation[positions] = _cell_rng(seed, pid, date, cell).normal(0, .03)
        changed['label_mm'] = np.maximum(0, changed.label_mm + perturbation)
        yield f'cell_noise_{seed}', changed, {'kind': 'shared_cell_gaussian_noise', 'sigma_mm': .03, 'cell_length_m': 1, 'cell_angle_deg': 30, 'seed': seed}
    for offset in (-.25, .25):
        changed = records.copy(); changed['distance_m'] += offset
        yield f'coordinate_shift_{offset:+.2f}', changed, {'kind': 'coordinate_translation', 'offset_m': offset}
    cells = _cells(records.distance_m, 20)
    keys = pd.DataFrame({'id': records.id, 'date': records.inspection_at, 'cell': cells})
    for seed in SEEDS:
        drop = np.zeros(len(records), bool)
        for (pid, date, cell), positions in keys.groupby(['id', 'date', 'cell'], sort=True).indices.items():
            drop[positions] = _cell_rng(seed, pid, date, cell).random() < .1
        yield f'block_dropout_{seed}', records.loc[~drop].copy(), {'kind': 'spatial_block_dropout', 'block_length_m': 20, 'probability': .1, 'seed': seed}


def _ordered_case(frame):
    result = frame[KEYS + ['prediction_mm']].copy()
    result['id'] = result.id.astype(str)
    result['target_date'] = pd.to_datetime(result.target_date).dt.strftime('%Y-%m-%d')
    if result.duplicated(KEYS).any() or not np.isfinite(result.prediction_mm).all():
        raise ValueError('Unique physical keys and finite scenario predictions required')
    return result.sort_values('segment_id', kind='stable').reset_index(drop=True)


def cold_donor_levels(raw):
    """Q25/Q75 of eligible donor segment ratios; not future-target quantiles."""
    history, _ = stable_history(raw.vtd, raw.passport, '2022-07-01')
    donors = history.loc[history.wall_mm.sub(4.5).abs() < .05]
    if donors.empty or not np.isfinite(donors.ratio).all():
        raise ValueError('Finite earlier same-wall donors are required for the cold envelope')
    ratios = donors.ratio.to_numpy(float)
    center = 4.5 * (float(np.median(ratios)) + float(np.mean(ratios))) / 2
    return {'nominal_wall_mm': 4.5, 'donor_segments': len(donors), 'donor_pipes': int(donors.id.nunique()),
            'latest_donor_available': str(donors.available_at.max()), 'cutoff_exclusive': '2022-07-01',
            'point_level_mm': center, 'q25_level_mm': 4.5 * float(np.quantile(ratios, .25)),
            'q75_level_mm': 4.5 * float(np.quantile(ratios, .75)),
            'interpretation': 'Empirical variation among past same-wall donor segment ratios, not future case quantiles'}


def summarize_case(clean, predictions, nominal_wall):
    """Point is the published round4 forecast; envelopes include it explicitly."""
    clean = _ordered_case(clean)
    arrays = []
    for frame in predictions:
        frame = _ordered_case(frame)
        if not frame[KEYS].equals(clean[KEYS]):
            raise ValueError('Scenario and clean physical key support differ')
        arrays.append(np.clip(frame.prediction_mm.to_numpy(float), 0, nominal_wall))
    values = np.vstack(arrays)
    point = clean.prediction_mm.to_numpy(float).round(4)
    result = clean[KEYS].copy(); result['prediction_mm'] = point
    result['lower_mm'] = np.minimum(values.min(axis=0), point)
    result['upper_mm'] = np.maximum(values.max(axis=0), point)
    result['scenario_p10_mm'] = np.quantile(values, .1, axis=0)
    result['scenario_p90_mm'] = np.quantile(values, .9, axis=0)
    result['scenario_count'] = len(predictions)
    result['interval_kind'] = INTERVAL_KIND
    if ((result.lower_mm > result.prediction_mm) | (result.prediction_mm > result.upper_mm)
            | (result.lower_mm < 0) | (result.upper_mm > nominal_wall)).any():
        raise ValueError('Scenario envelope violates point containment or physical bounds')
    return result


def build_uncertainty(raw, *, source_dir=SRC):
    """Conditional envelopes for the two exact requested cases, with frozen upstream."""
    source_dir = Path(source_dir)
    # Exclude unavailable rows BEFORE geometry/noise cells and identity checks.
    # Each case's predictor then applies its own earlier cutoff independently.
    latest = max(pd.Timestamp(spec[1]) for spec in CASES.values())
    records, ingestion = canonical_records(raw.vtd, latest)
    eligible = replace(raw, vtd=records)
    clean = {case: _ordered_case(frame) for case, frame in predict_cases(eligible, source_dir=source_dir).items()}
    samples = {case: [] for case in CASES}; long_frames = []; definitions = []
    for name, changed, description in measurement_scenarios(records):
        trial = predict_cases(replace(eligible, vtd=changed), source_dir=source_dir)
        definitions.append({'name': name, **description, 'cases': list(CASES)})
        for case, frame in trial.items():
            frame = _ordered_case(frame); samples[case].append(frame)
            long_frames.append(frame.assign(case=case, scenario=name))
    donor = cold_donor_levels(eligible)
    for quantile in ('q25', 'q75'):
        frame = clean['case_2'].copy()
        frame['prediction_mm'] = np.clip(frame.prediction_mm - donor['point_level_mm'] + donor[f'{quantile}_level_mm'], 0, 4.5)
        name = f'cold_donor_{quantile}'
        samples['case_2'].append(frame); long_frames.append(frame.assign(case='case_2', scenario=name))
        definitions.append({'name': name, 'kind': 'same_wall_donor_level', 'cases': ['case_2'],
                            'donor_quantile': .25 if quantile == 'q25' else .75,
                            'level_mm': donor[f'{quantile}_level_mm'], 'height_shape': 'unchanged'})
    result = pd.concat([summarize_case(clean[case], samples[case], spec[3]) for case, spec in CASES.items()], ignore_index=True)
    submitted = to_submission(predict_cases(eligible, source_dir=source_dir))
    if (not result[['id', 'segment_id']].equals(submitted[['id', 'segment_id']])
            or not np.array_equal(result.prediction_mm, submitted.thickness_pred)):
        raise ValueError('Uncertainty output must preserve the exact point submission')
    method = {'method': 'fixed_conditional_scenario_envelope_v1', 'interval_kind': INTERVAL_KIND,
              'calibrated_coverage': False, 'coverage_probability': None, 'future_labels_used': False,
              'parameter_fitting': False, 'scenario_definitions': definitions,
              'point_rounding_decimals': 4, 'negative_perturbed_thickness': 'clip_to_zero',
              'envelope': 'minimum and maximum over declared case scenarios, extended to include the rounded point',
              'percentiles': 'linear empirical 10th/90th percentiles over scenario predictions; not future-thickness quantiles',
              'weights': 'Each applicable named scenario contributes once; no estimated scenario probabilities',
              'scope': 'Only final history/cold-prior sensitivity with frozen upstream; not full-model or future-error uncertainty',
              'excluded_uncertainty': ['upstream training variation', 'unknown future process changes', 'unmeasured chemistry',
                                       'instrument errors outside the declared scenarios', 'case-specific bias not represented by donor variation'],
              'case_donor_levels': {'case_1': None, 'case_2': donor},
              'case_scenario_counts': {case: len(samples[case]) for case in CASES},
              'causal_ingestion': ingestion,
              'source_forecast_sha256': {f'{case}_base.csv': hashlib.sha256((source_dir/f'{case}_base.csv').read_bytes()).hexdigest() for case in CASES},
              'raw_input_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in raw.source_files.values()}}
    return result, method, pd.concat(long_frames, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='Directory for new uncertainty sidecars; existing result.csv and other outputs are preserved')
    parser.add_argument('--source-dir', type=Path, default=SRC, help='Frozen or natively replayed upstream forecast directory')
    args = parser.parse_args()
    owned = ('uncertainty.csv', 'uncertainty_method.json', 'scenario_predictions.csv.gz')
    if any((args.output / name).exists() for name in owned):
        raise SystemExit('Refusing to overwrite existing uncertainty sidecars')
    if args.output.exists() and not args.output.is_dir():
        raise SystemExit('Output must be a directory')
    frame, method, scenarios = build_uncertainty(load_data(ROOT/'data'), source_dir=args.source_dir)
    args.output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output/'uncertainty.csv', index=False)
    scenarios.to_csv(args.output/'scenario_predictions.csv.gz', index=False)
    (args.output/'uncertainty_method.json').write_text(json.dumps(method, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf8')
    print(f'Saved conditional scenario envelopes for {len(frame)} segments to {args.output}', flush=True)
    print('No calibrated coverage probability is claimed; point submission is unchanged.', flush=True)


if __name__ == '__main__':
    main()
