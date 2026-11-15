"""Inspection priorities derived only from the submitted predictions."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from .data import load_data, make_segment_grid
from .predictor import CASES, _submission_frame
from .recipe import ROOT


def priorities(submission, passport):
    submission = _submission_frame(submission)
    grid = make_segment_grid(passport, 10)
    grid['id'] = grid.id.astype(str)
    columns = ['id', 'segment_id', 'start_m', 'end_m', 'nominal_wall_mm']
    table = submission.merge(grid[columns], on=['id','segment_id'], how='left', validate='one_to_one')
    if table[columns[2:]].isna().any().any():
        raise ValueError('A submitted segment lacks physical coordinates or wall reference')
    table['remaining_wall_fraction'] = table.thickness_pred / table.nominal_wall_mm
    table['estimated_loss_pct'] = 100 * (1 - table.remaining_wall_fraction)
    table['target_date'] = table.id.map({v[0]:v[1] for v in CASES.values()})
    table['recommended_action'] = 'Priority field thickness verification'
    outputs = {}
    global_rank = table.sort_values(['remaining_wall_fraction','id','segment_id'], kind='stable').head(int(np.ceil(.1*len(table)))).copy()
    global_rank.insert(0,'priority_rank',np.arange(1,len(global_rank)+1))
    global_rank['ranking_basis'] = 'ascending predicted thickness / nominal wall across both cases'
    outputs['inspection_priority.csv'] = global_rank
    for case,(pid,_,_,_) in CASES.items():
        part = table.loc[table.id.eq(pid)].sort_values(['thickness_pred','segment_id'],kind='stable')
        part = part.head(int(np.ceil(.1*len(part)))).copy()
        part.insert(0,'priority_rank',np.arange(1,len(part)+1))
        part['ranking_basis'] = 'ascending submitted thickness within this case'
        outputs[f'inspection_priority_{case}.csv'] = part
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result',type=Path,default=ROOT/'result.csv')
    parser.add_argument('--output',type=Path,default=ROOT)
    args=parser.parse_args()
    raw=load_data(ROOT/'data')
    files=priorities(pd.read_csv(args.result,dtype={'id':str}),raw.passport)
    args.output.mkdir(parents=True,exist_ok=True)
    for name,frame in files.items():
        frame.to_csv(args.output/name,index=False,float_format='%.8f')
    summary={'global_budget':200,'case_budgets':{'case_1':53,'case_2':148},
      'quota_rule':'ceil(0.1*N); separate case lists sum to201, global list is exactly200',
      'tie_break':'segment_id within case; id then segment_id across cases',
      'interpretation':'Inspection prioritization proxy, not calibrated failure probability or remaining-life estimate',
      'global_comparability':'Normalized wall fractions compare distinct dates and models; use separate case lists for case-level operations'}
    (args.output/'inspection_priority_method.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    print('Saved global200 and per-case53/148 priority segments')


if __name__=='__main__': main()
