"""Distributional descriptors of the past available inspection only."""
import numpy as np
import pandas as pd


QUANTILES=(0.,.1,.25,.5,.75,.9,1.)
OBSERVATION_FEATURES = [f"obs_q{int(q*100):02d}_mm" for q in QUANTILES] + [
    "obs_mean_mm","obs_std_mm","obs_records","obs_cluster_fraction",
    "obs_internal_fraction","obs_external_fraction","obs_angle_bottom_fraction",
    "obs_depth_mean_fraction","obs_depth_max_fraction","obs_missing",
]


def add_observation_features(snapshot, assigned):
    result=snapshot.copy()
    for name in OBSERVATION_FEATURES:result[name]=np.nan
    result['obs_records']=0.;result['obs_missing']=1.
    if result['case'].iloc[0]=='cold_start':return result
    origin,target=result.origin_date.iloc[0],result.target_date.iloc[0]
    past=assigned.loc[assigned.id.eq(result.id.iloc[0]) & assigned.inspection_at.eq(origin)
                      & assigned.inspection_at.lt(target) & assigned.available_at.le(target)].copy()
    for segment,group in past.groupby('segment_id'):
        selected=result.segment_id.eq(segment)
        if not selected.any():continue
        y=group.label_mm.to_numpy(float);y=y[np.isfinite(y)]
        if not len(y):continue
        for q in QUANTILES:result.loc[selected,f'obs_q{int(q*100):02d}_mm']=np.quantile(y,q)
        result.loc[selected,'obs_mean_mm']=y.mean()
        result.loc[selected,'obs_std_mm']=y.std()
        result.loc[selected,'obs_records']=len(y)
        result.loc[selected,'obs_missing']=0.
        result.loc[selected,'obs_cluster_fraction']=group.is_cluster.mean()
        text=(group.description.fillna('')+' '+group.defect_type.fillna('')).str.lower()
        result.loc[selected,'obs_internal_fraction']=text.str.contains('внутр|internal',regex=True).mean()
        result.loc[selected,'obs_external_fraction']=text.str.contains('наруж|external',regex=True).mean()
        angle=pd.to_numeric(group.angle_deg,errors='coerce')
        result.loc[selected,'obs_angle_bottom_fraction']=angle.between(135,225).mean()
        wall=group.wall_mm.to_numpy(float);values=group.label_mm.to_numpy(float)
        mask=np.isfinite(wall)&(wall>0)&np.isfinite(values)
        loss=np.clip(1-values[mask]/wall[mask],0,1)
        if len(loss):
            result.loc[selected,'obs_depth_mean_fraction']=loss.mean()
            result.loc[selected,'obs_depth_max_fraction']=loss.max()
    return result
