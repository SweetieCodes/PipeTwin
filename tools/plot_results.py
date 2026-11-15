"""Render the published figures solely from evidence/plot_data.json.

Usage: python tools/plot_results.py
No model fitting, label-dependent selection or external services are used.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/figures'
NAVY = '#17324D'
TEAL = '#008C88'
ORANGE = '#D97A36'
MUTED = '#627487'
LIGHT = '#E8EFF3'
PAPER = '#FAFCFD'

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10,
    'text.color': NAVY, 'axes.labelcolor': NAVY, 'axes.edgecolor': LIGHT,
    'xtick.color': MUTED, 'ytick.color': NAVY, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.spines.left': False,
    'axes.titleweight': 'bold', 'axes.titlesize': 12,
    'figure.facecolor': PAPER, 'axes.facecolor': PAPER,
    'savefig.facecolor': PAPER, 'svg.fonttype': 'none',
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ('png', 'svg'):
        options = {'metadata': {'Date': None}} if suffix == 'svg' else {}
        fig.savefig(OUT / f'{name}.{suffix}', dpi=190, bbox_inches='tight', **options)
    plt.close(fig)


def heading(fig, title, subtitle):
    fig.text(.055, .965, 'P I P E T W I N', fontsize=11, color=TEAL, weight='bold')
    fig.text(.055, .912, title, fontsize=23, weight='bold')
    fig.text(.055, .867, subtitle, fontsize=10.5, color=MUTED)


def metrics(data):
    fig, axes = plt.subplots(1, 3, figsize=(14.3, 6.7))
    heading(fig, 'Accuracy with the weakest wall sections in view',
            'Same 614 observed targets · 5 pipe/date units · 2 temporal development windows')
    labels = [row['name'] for row in data['comparisons']]
    colors = [NAVY, '#42657E', '#7C94A8', TEAL]
    for ax, metric, title in zip(axes, ('mae', 'rmse', 'thin10_mae'),
                                  ('MAE, mm', 'Macro RMSE, mm', 'MAE of thinnest 10%, mm')):
        values = np.array([row['macro'][metric] for row in data['comparisons']])
        bars = ax.barh(np.arange(4), values, height=.57, color=colors)
        ax.set_yticks(np.arange(4), labels if ax is axes[0] else [''] * 4)
        ax.invert_yaxis()
        ax.set_xlim(0, values.max() * 1.30)
        ax.set_title(title, loc='left', pad=18)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color=LIGHT)
        ax.tick_params(axis='y', length=0)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        for bar, value in zip(bars, values):
            ax.text(value + values.max() * .025, bar.get_y() + bar.get_height()/2,
                    f'{value:.4f}', va='center', fontsize=11, weight='bold')
    fig.subplots_adjust(left=.19, right=.96, top=.73, bottom=.24, wspace=.18)
    first, last = data['comparisons'][0]['macro'], data['comparisons'][-1]['macro']
    gain = 100 * (first['mae'] - last['mae']) / first['mae']
    fig.text(.055, .145, f'Final MAE {last["mae"]:.4f} mm  ·  {gain:.1f}% below the residual-shape baseline',
             fontsize=13, color=TEAL, weight='bold')
    fig.text(.055, .095, 'All averages give equal weight to pipes within each date, then to dates. Lower is better.',
             fontsize=9.5, color=MUTED)
    fig.text(.055, .057, 'Development windows were reused during design. These are not blind-test scores or guarantees for the two submitted cases.',
             fontsize=9.5, color=MUTED)
    save(fig, 'accuracy')


def case_profiles(data):
    fig, axes = plt.subplots(2, 1, figsize=(14.3, 8.5))
    heading(fig, 'Two complete pipeline forecasts',
            '2,000 ten-metre segments · absolute residual wall thickness · one submission file')
    for ax, case in zip(axes, data['cases']):
        x, y = np.asarray(case['distance_km']), np.asarray(case['forecast_mm'])
        thin = y <= np.quantile(y, .1)
        ax.plot(x, y, color=TEAL, lw=1.35, label='Forecast')
        ax.scatter(x[thin], y[thin], color=ORANGE, s=9, zorder=3, label='Lowest 10% of predicted values')
        ax.set_xlim(0, x.max())
        pad = max(.12, float(np.ptp(y)) * .12)
        ax.set_ylim(y.min() - pad, y.max() + pad)
        ax.set_title(f'{case["name"]}  |  {case["pipe_id"]}  |  {case["date"]}', loc='left', pad=12)
        ax.set_ylabel('Wall thickness, mm')
        ax.set_xlabel('Distance along the pipe, km')
        ax.grid(color=LIGHT, axis='y')
        ax.text(.99, .94, case['description'], transform=ax.transAxes,
                ha='right', va='top', fontsize=9.5, color=MUTED,
                bbox={'facecolor': PAPER, 'edgecolor': 'none', 'alpha': .9})
    axes[0].legend(loc='lower right', frameon=False, ncol=2, fontsize=9)
    fig.subplots_adjust(left=.085, right=.96, top=.76, bottom=.16, hspace=.63)
    fig.text(.055, .085, 'Case labels are unavailable: these curves show forecasts, not demonstrated case accuracy.', fontsize=10, weight='bold')
    fig.text(.055, .048, 'Case 2 has no prior inspection. Its same-wall donor level and weak elevation signal have substantial transfer uncertainty.',
             fontsize=9.5, color=MUTED)
    save(fig, 'case_profiles')


def robustness(data):
    fig, axes = plt.subplots(1, 2, figsize=(14.3, 7.0), gridspec_kw={'width_ratios': [1.35, 1]})
    heading(fig, 'Stable under replay — sensitive to missing information',
            'Fixed stress tests with frozen upstream forecasts; no future labels used to select parameters')
    a, b = axes
    labels = [row['name'] for row in data['semantic_robustness']]
    y = np.arange(len(labels))
    before = np.array([row['before_mm'] for row in data['semantic_robustness']])
    after = np.array([row['after_mm'] for row in data['semantic_robustness']])
    a.barh(y-.13, before, height=.23, color=NAVY, label='Before hardening')
    a.scatter(after, y+.13, color=TEAL, s=40, zorder=5, label='Final: exactly zero')
    for index, value in enumerate(before):
        a.text(value+.0007, index-.13, f'{value:.5f}', va='center', fontsize=10)
        a.text(.0007, index+.13, '0', va='center', fontsize=10, color=TEAL, weight='bold')
    a.set_yticks(y, labels)
    a.invert_yaxis()
    a.set_xlim(-.0006, .032)
    a.set_title('Equivalent input must preserve the forecast', loc='left', pad=20)
    a.set_xlabel('Maximum prediction change on development, mm')
    a.grid(axis='x', color=LIGHT); a.set_axisbelow(True)
    a.legend(loc='lower right', frameon=False, fontsize=9)
    a.tick_params(axis='y', length=0)
    missing = data['block_missingness']
    b.bar(np.arange(3), [row['max_delta_mm'] for row in missing], color=ORANGE, width=.53)
    for index, row in enumerate(missing):
        b.text(index, row['max_delta_mm']+.015, f'{row["max_delta_mm"]:.3f}', ha='center', weight='bold')
    b.set_ylim(0, .72)
    b.set_xticks(np.arange(3), [f'Seed {row["seed"]}' for row in missing])
    b.set_title('Remaining risk: 10% block dropout', loc='left', pad=20)
    b.set_ylabel('Maximum prediction change in case 1, mm')
    b.grid(axis='y', color=LIGHT); b.set_axisbelow(True)
    fig.subplots_adjust(left=.15, right=.96, top=.72, bottom=.27, wspace=.35)
    fig.text(.055, .18, 'Clean forecasts and all measured metrics are unchanged after hardening.',
             fontsize=13, weight='bold', color=TEAL)
    fig.text(.055, .126, 'Replay copies are removed by observation identity. Ambiguous revisions fail explicitly; invalid coordinates are quarantined.',
             fontsize=9.5, color=MUTED)
    retention=[row['lowest10_retention'] for row in missing]
    fig.text(.055, .082, f'After deleting 20 m blocks, case 1 retains {100*min(retention):.1f}–{100*max(retention):.1f}% of its original predicted lowest-decile set.',
             fontsize=9.5, color=MUTED)
    fig.text(.055, .046, 'Rank retention is not recall against ground truth. Robustness to missing defects and measurement bias remains limited.',
             fontsize=9.5, color=MUTED)
    save(fig, 'robustness')


def observed_forecast(data):
    fig, axes = plt.subplots(2, 3, figsize=(14.3, 10.2))
    heading(fig, 'Every observed development segment, shown by pipe and date',
            'No selected examples · identity line = perfect prediction · each panel reports its full observed support')
    unit_metrics={(row['id'], row['target_date']):row for row in data['comparisons'][-1]['per_pipe_date']}
    for ax, unit in zip(axes.flat, data['development_units']):
        observed=np.asarray(unit['observed_mm']); prediction=np.asarray(unit['forecast_mm'])
        limits=[min(observed.min(), prediction.min())-.15, max(observed.max(), prediction.max())+.15]
        ax.plot(limits, limits, ls='--', color=MUTED, lw=1, label='Identity')
        thin=observed <= np.quantile(observed,.1)
        ax.scatter(observed[~thin],prediction[~thin],s=18,alpha=.58,color=TEAL,edgecolors='none')
        ax.scatter(observed[thin],prediction[thin],s=23,alpha=.9,color=ORANGE,edgecolors='none')
        ax.set_xlim(limits);ax.set_ylim(limits);ax.set_aspect('equal',adjustable='box')
        ax.set_title(f'{unit["pipe_id"]}  ·  {unit["date"]}',fontsize=10.5,pad=12,loc='left')
        ax.set_xlabel('Observed wall, mm');ax.set_ylabel('Forecast wall, mm')
        ax.grid(color=LIGHT);ax.set_axisbelow(True)
        metric=unit_metrics[(unit['pipe_id'],unit['date'])]
        ax.text(.04,.96,f'n = {len(observed)}\nMAE = {metric["mae"]:.3f} mm',transform=ax.transAxes,
                va='top',fontsize=10,bbox={'facecolor':PAPER,'edgecolor':'none','alpha':.9})
    last=axes.flat[-1];last.axis('off')
    last.text(.05,.96,'How to read the evidence',fontsize=15,weight='bold',va='top')
    last.text(.05,.82,'Teal: observed segments\nOrange: thinnest observed decile\nDashed line: perfect prediction',fontsize=11,linespacing=1.8,va='top')
    last.text(.05,.51,'The long pipe remains the hardest case.\nAverages on five-point pipes are fragile.\nProfiles use only historical inputs;\nfuture labels are used for scoring.',fontsize=10.5,linespacing=1.7,color=MUTED,va='top')
    last.text(.05,.16,'Development windows were reused.\nNo independent final holdout is available.',fontsize=10.5,weight='bold',linespacing=1.7,color=ORANGE,va='top')
    fig.subplots_adjust(left=.075,right=.96,top=.77,bottom=.10,hspace=.48,wspace=.33)
    fig.text(.055,.035,'Observed-only scoring: missing target segments are not replaced with nominal wall thickness.',fontsize=10,color=MUTED)
    save(fig,'observed_forecast')


def architecture():
    from matplotlib.patches import FancyBboxPatch
    fig,ax=plt.subplots(figsize=(14.3,5.3));ax.axis('off')
    heading(fig,'From historical measurements to one auditable submission',
            'Physical constraints, causal history, bounded residual corrections and deterministic export')
    boxes=[('PAST DATA','Passport + elevation\nEligible inspections\nOperating context'),
           ('STATE + FORECAST','Reconstruct wall state\nConditional corrosion\nLearn residual structure'),
           ('FINAL PROFILE','Warm: blend prior shape\nCold: same-wall donors\nApply physical bounds'),
           ('VALIDATED EXPORT','Identity-aware records\nExact keys + finite values\nAtomic result.csv')]
    for i,(title,body) in enumerate(boxes):
        x=.015+i*.247
        patch=FancyBboxPatch((x,.21),.22,.48,boxstyle='round,pad=0.012,rounding_size=0.025',
                            transform=ax.transAxes,facecolor='white',edgecolor=LIGHT,linewidth=1.4)
        ax.add_patch(patch)
        ax.text(x+.018,.59,title,transform=ax.transAxes,color=TEAL,fontsize=10.5,weight='bold')
        ax.text(x+.018,.49,body,transform=ax.transAxes,color=NAVY,fontsize=11,linespacing=1.8,va='top')
        if i<3:ax.annotate('',xy=(x+.242,.45),xytext=(x+.226,.45),xycoords='axes fraction',arrowprops={'arrowstyle':'->','color':TEAL,'lw':1.8})
    fig.subplots_adjust(left=.04,right=.97,top=.73,bottom=.15)
    fig.text(.055,.083,'Every forecast uses only observations acquired and available before its target date.',fontsize=11,weight='bold')
    fig.text(.055,.037,'Physical assumptions are explicit; this is a hybrid engineering forecast, not a calibrated mechanistic corrosion simulator.',fontsize=10,color=MUTED)
    save(fig,'pipeline')


def priority_map(data):
    """Show actionable per-case budgets; never imply observed defect recall."""
    fig,axes=plt.subplots(2,1,figsize=(14.3,8.5))
    heading(fig,'Where to inspect first within each pipeline',
            'Lowest 10% of predicted wall thickness per case · fixed budget · deterministic tie-breaking')
    choices={item['pipe_id']:item for item in data['inspection_priority']['cases']}
    for ax,case in zip(axes,data['cases']):
        choice=choices[case['pipe_id']]
        x,y=np.asarray(case['distance_km']),np.asarray(case['forecast_mm'])
        selected=np.asarray(choice['segment_ids'],dtype=int)
        expected=np.argsort(y,kind='stable')[:int(np.ceil(.1*len(y)))]
        if not np.array_equal(selected,expected):
            raise ValueError('Priority figure data differs from deterministic per-case ranking')
        ax.plot(x,y,color='#8DA2B3',lw=1.2,label='Full forecast')
        ax.scatter(x[selected],y[selected],color=ORANGE,s=20,zorder=4,label='Priority inspection segment')
        ax.set_xlim(0,x.max())
        pad=max(.12,float(np.ptp(y))*.12)
        ax.set_ylim(y.min()-pad,y.max()+pad)
        ax.set_title(f'{case["name"]}  |  {case["pipe_id"]}  |  {choice["selected_segments"]} of {choice["total_segments"]} segments',
                     loc='left',pad=12)
        ax.set_ylabel('Predicted wall, mm')
        ax.set_xlabel('Distance along the pipe, km')
        ax.grid(color=LIGHT,axis='y')
        ax.text(.99,.94,case['date'],transform=ax.transAxes,ha='right',va='top',color=MUTED,
                bbox={'facecolor':PAPER,'edgecolor':'none','alpha':.9})
    axes[0].legend(loc='lower right',frameon=False,ncol=2,fontsize=9)
    fig.subplots_adjust(left=.085,right=.96,top=.76,bottom=.23,hspace=.63)
    fig.text(.055,.117,'Separate budgets: 53 / 525 and 148 / 1,475 segments (each 10% rounded up).',fontsize=11,weight='bold',color=TEAL)
    fig.text(.055,.079,'The global 200-segment list uses remaining-wall fraction across both pipes; it is a different allocation.',fontsize=9.5,color=MUTED)
    fig.text(.055,.041,'Case labels are unavailable. This is model-based inspection prioritization, not a safety threshold or verified defect detection.',fontsize=9.5,color=MUTED)
    save(fig,'priority_map')


def forecast_range(data):
    fig,axes=plt.subplots(2,1,figsize=(14.3,8.3))
    heading(fig,'Forecast range',
            'Wall-thickness range with measurement noise and missing records')
    intervals={item['pipe_id']:item for item in data['uncertainty']['cases']}
    for ax,case in zip(axes,data['cases']):
        interval=intervals[case['pipe_id']]
        x=np.asarray(case['distance_km'])
        y=np.asarray(interval['prediction_mm'])
        lower,upper=np.asarray(interval['lower_mm']),np.asarray(interval['upper_mm'])
        if len(x)!=len(y) or not (np.isfinite(lower).all() and np.isfinite(upper).all()
                                  and np.all(lower<=y) and np.all(upper>=y)):
            raise ValueError('Invalid forecast range')
        ax.fill_between(x,lower,upper,color=TEAL,alpha=.17,label='Scenario range',linewidth=0)
        ax.plot(x,y,color=TEAL,lw=1.3,label='Final forecast')
        ax.set_xlim(0,x.max())
        pad=max(.1,float(upper.max()-lower.min())*.10)
        ax.set_ylim(lower.min()-pad,upper.max()+pad)
        ax.set_title(f'{case["name"]}  |  {case["pipe_id"]}  |  {case["date"]}',loc='left',pad=12)
        ax.set_ylabel('Wall thickness, mm')
        ax.set_xlabel('Distance along the pipe, km')
        ax.grid(color=LIGHT,axis='y');ax.set_axisbelow(True)
        note=f'{interval["scenario_count"]} fixed scenarios'
        if case['name']=='Case 2':
            note+=' · includes same-wall donor range'
        ax.text(.99,.94,note,transform=ax.transAxes,ha='right',va='top',color=MUTED,fontsize=9.5,
                bbox={'facecolor':PAPER,'edgecolor':'none','alpha':.9})
    axes[0].legend(loc='lower right',frameon=False,ncol=2,fontsize=9)
    fig.subplots_adjust(left=.085,right=.96,top=.76,bottom=.16,hspace=.63)
    fig.text(.055,.057,'Range from fixed test scenarios; not calibrated probability bounds.',fontsize=10,color=MUTED)
    save(fig,'uncertainty')


def main():
    data=json.loads((ROOT/'evidence/plot_data.json').read_text(encoding='utf-8'))
    metrics(data);case_profiles(data);robustness(data);observed_forecast(data);architecture();priority_map(data);forecast_range(data)
    print(f'Rendered seven figure pairs in {OUT}')


if __name__=='__main__':
    main()
