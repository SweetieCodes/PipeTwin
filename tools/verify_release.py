"""Verify byte identity, submission support and deterministic priority lists."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pipetwin.data import load_data
from pipetwin.predictor import _submission_frame
from pipetwin.priority import priorities


def main():
    manifest=json.loads((ROOT/'evidence/release_manifest.json').read_text(encoding='utf8'))
    for name,expected in manifest['files'].items():
        path=(ROOT/name).resolve()
        if ROOT not in path.parents or not path.is_file():
            raise ValueError('Missing or invalid release path: '+name)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError('Release bytes changed: '+name)
    result=pd.read_csv(ROOT/'result.csv',dtype={'id':str})
    _submission_frame(result)
    expected=priorities(result,load_data(ROOT/'data').passport)
    for name,frame in expected.items():
        actual=pd.read_csv(ROOT/name,dtype={'id':str})
        if list(frame.columns)!=list(actual.columns): raise ValueError('Priority columns differ')
        for column in frame:
            if frame[column].dtype.kind in 'iuf':
                np.testing.assert_allclose(frame[column],actual[column],atol=5.1e-9,rtol=0)
            else:
                np.testing.assert_array_equal(frame[column].astype(str),actual[column].astype(str))
    ranges=pd.read_csv(ROOT/'uncertainty.csv',dtype={'id':str})
    if len(ranges)!=2000 or ranges.duplicated(['id','segment_id']).any():
        raise ValueError('Uncertainty must cover all 2000 distinct segments')
    joined=result.merge(ranges,on=['id','segment_id'],validate='one_to_one')
    np.testing.assert_array_equal(joined.thickness_pred,joined.prediction_mm)
    values=joined[['lower_mm','upper_mm','scenario_p10_mm','scenario_p90_mm']].to_numpy(float)
    if (not np.isfinite(values).all() or (joined.lower_mm>joined.prediction_mm).any()
        or (joined.upper_mm<joined.prediction_mm).any() or (joined.lower_mm<0).any()
        or (joined.scenario_p10_mm>joined.scenario_p90_mm).any()
        or not joined.interval_kind.eq('scenario_envelope_not_calibrated').all()):
        raise ValueError('Invalid forecast range')
    print(f'PASS: {len(manifest["files"])} hashes, 2000 predictions/ranges, global200 and per-case53/148 priorities')


if __name__=='__main__': main()
