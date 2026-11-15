"""Verified CPU reconstruction of the final two-case submission."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_data
from .predictor import predict_cases, predict_development, to_submission, publish_result
from .recipe import ROOT, SRC
from .validation import align_forecast, score
from .reproducibility import configure


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--source-dir', type=Path, default=SRC,
                        help='Frozen upstream predictions or output of python -m pipetwin.upstream')
    parser.add_argument('--output', type=Path, default=ROOT / 'artifacts/submission')
    parser.add_argument('--publish', action='store_true', help='Atomically publish verified root result.csv')
    args = parser.parse_args()
    randomness = configure()
    if args.output.exists():
        raise SystemExit('Choose a new --output directory to preserve earlier evidence')
    raw = load_data(args.data_dir)
    development = predict_development(raw, source_dir=args.source_dir)
    cases = predict_cases(raw, source_dir=args.source_dir)
    result = to_submission(cases)
    reference = pd.read_csv(ROOT / 'evidence/development_predictions.csv.gz', dtype={'id':str, 'example_id':str})
    reference = align_forecast(reference, development)
    delta = float(np.max(np.abs(reference.prediction_mm.to_numpy()-development.prediction_mm.to_numpy())))
    tolerance = 1e-12 if args.source_dir.resolve() == SRC.resolve() else 1e-7
    if delta > tolerance or not np.array_equal(reference.prediction_mm.round(4), development.prediction_mm.round(4)):
        raise ValueError('This fixed-case release must reproduce its registered development predictions')
    expected = pd.read_csv(ROOT / 'result.csv', dtype={'id':str})
    if not result.equals(expected):
        raise ValueError('Candidate differs from the registered 2000-row submission; no publication')
    args.output.mkdir(parents=True)
    development.to_csv(args.output / 'development_predictions.csv.gz', index=False)
    for name, frame in cases.items(): frame.to_csv(args.output / f'{name}.csv', index=False)
    publish_result(result, args.output / 'result.csv')
    report = {'scope':'Fixed-case inference; upstream models frozen; no hyperparameter selection',
              'development_max_delta_mm':delta, 'tolerance_mm':tolerance, 'randomness':randomness,
              'submission_values_exact':True,
              'metrics':score(development),
              'inputs_sha256':{p.name:sha(p) for p in raw.source_files.values()},
              'upstream_sha256':{p.name:sha(p) for p in args.source_dir.iterdir() if p.suffix in ('.csv','.gz')},
              'history_diagnostics':development.attrs['history_diagnostics'],
              'publication':{'published':False,'reason':'isolated_build'}}
    if args.publish: report['publication'] = publish_result(result, ROOT / 'result.csv')
    (args.output / 'verification.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(f'Reproduced 2000 predictions. Development MAE: {report["metrics"]["macro"]["mae"]:.12f} mm')
    print(f'CSV: {args.output.resolve() / "result.csv"}')
    print('Actual case labels are unavailable; the development score is not their measured accuracy.')


if __name__ == '__main__':
    main()
