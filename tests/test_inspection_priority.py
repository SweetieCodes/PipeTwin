import numpy as np
import pandas as pd
from pipetwin.data import load_data
from pipetwin.priority import priorities
from pipetwin.recipe import ROOT


def test_priority_is_exact_budget_complete_geometry_and_only_submitted_values():
    source=pd.read_csv(ROOT/'result.csv',dtype={'id':str})
    raw=load_data(ROOT/'data')
    files=priorities(source,raw.passport)
    assert [len(v) for v in files.values()]==[200,53,148]
    for name,frame in files.items():
        assert not frame.duplicated(['id','segment_id']).any()
        assert (frame.end_m>frame.start_m).all()
        assert (frame.end_m-frame.start_m<=10+1e-8).all()
        merged=frame.merge(source,on=['id','segment_id'],suffixes=('','_source'),validate='one_to_one')
        np.testing.assert_array_equal(merged.thickness_pred,merged.thickness_pred_source)
        assert frame.remaining_wall_fraction.is_monotonic_increasing
    reordered=priorities(source.sample(frac=1,random_state=9),raw.passport)
    for name in files:
        pd.testing.assert_frame_equal(files[name].reset_index(drop=True),reordered[name].reset_index(drop=True))
