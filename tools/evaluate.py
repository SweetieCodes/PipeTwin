"""Observed-only evaluation with explicit units and forecast horizons."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pipetwin.data import load_data
from pipetwin.ingest import stable_history
from pipetwin.validation import score,align_forecast


def main():
    raw=load_data(ROOT/'data')
    reference=pd.read_csv(ROOT/'evidence/development_predictions.csv.gz',dtype={'id':str,'example_id':str})
    persistence=reference.copy()
    nominal=reference.copy()
    walls=raw.passport.set_index('id').nominal_wall_mm
    horizons=[]
    for example,indices in reference.groupby('example_id',sort=False).indices.items():
        part=reference.iloc[indices]; pid=part.id.iloc[0]; target=pd.Timestamp(part.target_date.iloc[0])
        past,_=stable_history(raw.vtd,raw.passport,target)
        past=past.loc[past.id.eq(pid)]; origin=past.date.max()
        previous=past.loc[past.date.eq(origin)].set_index('segment_id')
        values=previous.min_mm.reindex(part.segment_id).fillna(walls.loc[pid]).to_numpy()
        persistence.iloc[indices,persistence.columns.get_loc('prediction_mm')]=values
        nominal.iloc[indices,nominal.columns.get_loc('prediction_mm')]=walls.loc[pid]
        horizons.append({'id':pid,'target_date':part.target_date.iloc[0],
                         'origin_date':str(origin.date()),'horizon_days':int((target-origin).days),
                         'horizon_years':float((target-origin).days/365.25)})
    methods={'Nominal wall':nominal,'Last observed segment minimum':persistence}
    for version,name in [(2,'Hybrid + residual shape'),(3,'Level calibrated hybrid'),(4,'Spatial reconstruction')]:
        methods[name]=align_forecast(pd.read_csv(ROOT/f'models/predictions/base_v{version}.csv.gz',dtype={'id':str,'example_id':str}),reference)
    methods['PipeTwin final']=reference
    scores={name:score(frame) for name,frame in methods.items()}
    pd.DataFrame([{'method':name,**value['macro']} for name,value in scores.items()]).to_csv(ROOT/'evidence/model_comparison.csv',index=False)
    units=pd.DataFrame(scores['PipeTwin final']['per_pipe_date']).merge(pd.DataFrame(horizons),on=['id','target_date'],validate='one_to_one')
    units.to_csv(ROOT/'evidence/metrics_by_horizon.csv',index=False)
    columns=['mae','mse','rmse','pearson_r2','r2','thin10_mae','lowest10_recall']
    grouped=units.groupby(['horizon_days','horizon_years'],as_index=False)[columns].mean()
    grouped.to_csv(ROOT/'evidence/horizon_summary.csv',index=False)
    (ROOT/'evidence/evaluation.json').write_text(json.dumps({'methods':scores,'definition':'Equal pipes within date, then equal dates. Observed labels only. Thin MAE: actual <= tenth quantile including ties; recall: ceil(0.1*N), segment-id tie-break.'},indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(grouped.to_string(index=False))
    print(pd.DataFrame([{'method':n,'mae':s['macro']['mae'],'pearson_r2':s['macro']['pearson_r2']} for n,s in scores.items()]).to_string(index=False))


if __name__=='__main__': main()
