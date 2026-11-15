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
    'svg.hashsalt': 'pipetwin-figures-ru-v1',
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ('png', 'svg'):
        options = {'metadata': {'Date': None}} if suffix == 'svg' else {}
        fig.savefig(OUT / f'{name}.{suffix}', dpi=190, bbox_inches='tight', **options)
    plt.close(fig)


def heading(fig, title, subtitle=None):
    fig.text(.055, .965, 'P I P E T W I N', fontsize=11, color=TEAL, weight='bold')
    fig.text(.055, .912, title, fontsize=23, weight='bold')
    if subtitle:
        fig.text(.055, .855, subtitle, fontsize=10.5, color=MUTED)


def russian_date(value):
    return '.'.join(value.split('-')[::-1])


def case_title(case):
    return f'{case["name"].replace("Case", "Кейс")}  |  {case["pipe_id"]}  |  {russian_date(case["date"])}'


def metrics(data):
    fig, axes = plt.subplots(1, 3, figsize=(14.3, 5.8))
    heading(fig, 'Точность на исторических данных')
    names = {
        'Hybrid + residual shape': 'Гибрид + поправка формы',
        '+ level calibration': '+ калибровка уровня',
        '+ spatial reconstruction': '+ реконструкция профиля',
        'PipeTwin final': 'PipeTwin — итог',
    }
    labels = [names[row['name']] for row in data['comparisons']]
    colors = [NAVY, '#42657E', '#7C94A8', TEAL]
    for ax, metric, title in zip(axes, ('mae', 'rmse', 'thin10_mae'),
                                  ('MAE, мм', 'Средний RMSE, мм', 'MAE тонких 10%, мм')):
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
    fig.subplots_adjust(left=.24, right=.97, top=.74, bottom=.12, wspace=.20)
    save(fig, 'accuracy')


def case_profiles(data):
    fig, axes = plt.subplots(2, 1, figsize=(14.3, 8.5))
    heading(fig, 'Прогноз остаточной толщины')
    for ax, case in zip(axes, data['cases']):
        x, y = np.asarray(case['distance_km']), np.asarray(case['forecast_mm'])
        thin = y <= np.quantile(y, .1)
        ax.plot(x, y, color=TEAL, lw=1.35, label='Прогноз')
        ax.scatter(x[thin], y[thin], color=ORANGE, s=9, zorder=3, label='10% наименьших прогнозов')
        ax.set_xlim(0, x.max())
        pad = max(.12, float(np.ptp(y)) * .12)
        ax.set_ylim(y.min() - pad, y.max() + pad)
        ax.set_title(case_title(case), loc='left', pad=12)
        ax.set_ylabel('Толщина стенки, мм')
        ax.set_xlabel('Расстояние по трубе, км')
        ax.grid(color=LIGHT, axis='y')
    axes[0].legend(loc='lower right', frameon=False, ncol=2, fontsize=9)
    fig.subplots_adjust(left=.085, right=.96, top=.79, bottom=.09, hspace=.58)
    save(fig, 'case_profiles')


def robustness(data):
    fig, axes = plt.subplots(1, 2, figsize=(14.3, 6.4), gridspec_kw={'width_ratios': [1.35, 1]})
    heading(fig, 'Устойчивость к изменениям данных')
    a, b = axes
    names = {'Full replay': 'Повтор всей\nвыгрузки',
             'Selective replay': 'Повтор части\nзаписей',
             'Row permutation': 'Перестановка\nстрок'}
    labels = [names[row['name']] for row in data['semantic_robustness']]
    y = np.arange(len(labels))
    before = np.array([row['before_mm'] for row in data['semantic_robustness']])
    after = np.array([row['after_mm'] for row in data['semantic_robustness']])
    a.barh(y-.13, before, height=.23, color=NAVY, label='До обработки повторов')
    a.scatter(after, y+.13, color=TEAL, s=40, zorder=5, label='Итоговая версия')
    for index, value in enumerate(before):
        a.text(value+.0007, index-.13, f'{value:.5f}', va='center', fontsize=10)
        a.text(.0007, index+.13, '0', va='center', fontsize=10, color=TEAL, weight='bold')
    a.set_yticks(y, labels)
    a.invert_yaxis()
    a.set_xlim(-.0006, .032)
    a.set_title('Повторы и порядок строк', loc='left', pad=20)
    a.set_xlabel('Максимальное изменение на валидации, мм')
    a.grid(axis='x', color=LIGHT); a.set_axisbelow(True)
    a.legend(loc='lower right', frameon=False, fontsize=9)
    a.tick_params(axis='y', length=0)
    missing = data['block_missingness']
    b.bar(np.arange(3), [row['max_delta_mm'] for row in missing], color=ORANGE, width=.53)
    for index, row in enumerate(missing):
        b.text(index, row['max_delta_mm']+.015, f'{row["max_delta_mm"]:.3f}', ha='center', weight='bold')
    b.set_ylim(0, .72)
    b.set_xticks(np.arange(3), [f'Прогон {i + 1}' for i in range(len(missing))])
    b.set_title('Удаление 10% блоков по 20 м', loc='left', pad=20)
    b.set_ylabel('Максимальное изменение в кейсе 1, мм')
    b.grid(axis='y', color=LIGHT); b.set_axisbelow(True)
    fig.subplots_adjust(left=.15, right=.96, top=.74, bottom=.14, wspace=.40)
    save(fig, 'robustness')


def observed_forecast(data):
    fig, axes = plt.subplots(2, 3, figsize=(14.3, 10.2))
    heading(fig, 'Прогноз и измерения', 'Историческая проверка')
    unit_metrics={(row['id'], row['target_date']):row for row in data['comparisons'][-1]['per_pipe_date']}
    for ax, unit in zip(axes.flat, data['development_units']):
        observed=np.asarray(unit['observed_mm']); prediction=np.asarray(unit['forecast_mm'])
        limits=[min(observed.min(), prediction.min())-.15, max(observed.max(), prediction.max())+.15]
        ax.plot(limits, limits, ls='--', color=MUTED, lw=1, label='Точное совпадение')
        thin=observed <= np.quantile(observed,.1)
        ax.scatter(observed[~thin],prediction[~thin],s=18,alpha=.58,color=TEAL,edgecolors='none')
        ax.scatter(observed[thin],prediction[thin],s=23,alpha=.9,color=ORANGE,edgecolors='none')
        ax.set_xlim(limits);ax.set_ylim(limits);ax.set_aspect('equal',adjustable='box')
        ax.set_title(f'{unit["pipe_id"]}  ·  {russian_date(unit["date"])}',fontsize=10.5,pad=12,loc='left')
        ax.set_xlabel('Измеренная толщина, мм');ax.set_ylabel('Прогноз, мм')
        ax.grid(color=LIGHT);ax.set_axisbelow(True)
        metric=unit_metrics[(unit['pipe_id'],unit['date'])]
        ax.text(.04,.96,f'Сегментов: {len(observed)}\nMAE: {metric["mae"]:.3f} мм',transform=ax.transAxes,
                va='top',fontsize=10,bbox={'facecolor':PAPER,'edgecolor':'none','alpha':.9})
    from matplotlib.lines import Line2D
    last=axes.flat[-1]; last.axis('off')
    handles = [Line2D([], [], marker='o', linestyle='', color=TEAL, label='Остальные сегменты'),
               Line2D([], [], marker='o', linestyle='', color=ORANGE, label='10% самых тонких по ВТД'),
               Line2D([], [], linestyle='--', color=MUTED, label='Точное совпадение')]
    last.legend(handles=handles, loc='center left', frameon=False, fontsize=11, labelspacing=1.8)
    fig.subplots_adjust(left=.075, right=.96, top=.77, bottom=.08, hspace=.48, wspace=.33)
    save(fig,'observed_forecast')


def architecture():
    from matplotlib.patches import FancyBboxPatch
    fig,ax=plt.subplots(figsize=(14.3,5.3));ax.axis('off')
    heading(fig, 'Как строится прогноз')
    boxes=[('ДАННЫЕ', 'Паспорт и рельеф\nПрошлая ВТД\nРежим эксплуатации'),
           ('СОСТОЯНИЕ', 'Стенка по ВТД\nФизические признаки\nПоправка модели'),
           ('ПРОГНОЗ', 'Форма по истории\nПеренос с других труб\nГраницы толщины'),
           ('РЕЗУЛЬТАТ', 'Все сегменты\nБез повторов\nФайл result.csv')]
    for i,(title,body) in enumerate(boxes):
        x=.015+i*.247
        patch=FancyBboxPatch((x,.21),.22,.48,boxstyle='round,pad=0.012,rounding_size=0.025',
                            transform=ax.transAxes,facecolor='white',edgecolor=LIGHT,linewidth=1.4)
        ax.add_patch(patch)
        ax.text(x+.018,.59,title,transform=ax.transAxes,color=TEAL,fontsize=10.5,weight='bold')
        ax.text(x+.018,.49,body,transform=ax.transAxes,color=NAVY,fontsize=11,linespacing=1.8,va='top')
        if i<3:ax.annotate('',xy=(x+.242,.45),xytext=(x+.226,.45),xycoords='axes fraction',arrowprops={'arrowstyle':'->','color':TEAL,'lw':1.8})
    fig.subplots_adjust(left=.04, right=.97, top=.80, bottom=.08)
    save(fig,'pipeline')


def priority_map(data):
    """Show actionable per-case budgets; never imply observed defect recall."""
    fig,axes=plt.subplots(2,1,figsize=(14.3,8.5))
    heading(fig, 'Приоритетные сегменты для проверки')
    choices={item['pipe_id']:item for item in data['inspection_priority']['cases']}
    for ax,case in zip(axes,data['cases']):
        choice=choices[case['pipe_id']]
        x,y=np.asarray(case['distance_km']),np.asarray(case['forecast_mm'])
        selected=np.asarray(choice['segment_ids'],dtype=int)
        expected=np.argsort(y,kind='stable')[:int(np.ceil(.1*len(y)))]
        if not np.array_equal(selected,expected):
            raise ValueError('Priority figure data differs from deterministic per-case ranking')
        ax.plot(x,y,color='#8DA2B3',lw=1.2,label='Прогноз')
        ax.scatter(x[selected],y[selected],color=ORANGE,s=20,zorder=4,label='Проверить в первую очередь')
        ax.set_xlim(0,x.max())
        pad=max(.12,float(np.ptp(y))*.12)
        ax.set_ylim(y.min()-pad,y.max()+pad)
        ax.set_title(f'{case["name"].replace("Case", "Кейс")}  |  {case["pipe_id"]}  |  {choice["selected_segments"]} из {choice["total_segments"]} сегментов',
                     loc='left',pad=12)
        ax.set_ylabel('Прогноз толщины, мм')
        ax.set_xlabel('Расстояние по трубе, км')
        ax.grid(color=LIGHT,axis='y')
        ax.text(.99,.94,russian_date(case['date']),transform=ax.transAxes,ha='right',va='top',color=MUTED,
                bbox={'facecolor':PAPER,'edgecolor':'none','alpha':.9})
    axes[0].legend(loc='lower right',frameon=False,ncol=2,fontsize=9)
    fig.subplots_adjust(left=.085, right=.96, top=.79, bottom=.09, hspace=.58)
    save(fig,'priority_map')


def forecast_range(data):
    fig,axes=plt.subplots(2,1,figsize=(14.3,8.3))
    heading(fig, 'Разброс прогноза', 'Шум и пропуски в измерениях')
    intervals={item['pipe_id']:item for item in data['uncertainty']['cases']}
    for ax,case in zip(axes,data['cases']):
        interval=intervals[case['pipe_id']]
        x=np.asarray(case['distance_km'])
        y=np.asarray(interval['prediction_mm'])
        lower,upper=np.asarray(interval['lower_mm']),np.asarray(interval['upper_mm'])
        if len(x)!=len(y) or not (np.isfinite(lower).all() and np.isfinite(upper).all()
                                  and np.all(lower<=y) and np.all(upper>=y)):
            raise ValueError('Invalid forecast range')
        ax.fill_between(x,lower,upper,color=TEAL,alpha=.17,label='Диапазон сценариев',linewidth=0)
        ax.plot(x,y,color=TEAL,lw=1.3,label='Прогноз')
        ax.set_xlim(0,x.max())
        pad=max(.1,float(upper.max()-lower.min())*.10)
        ax.set_ylim(lower.min()-pad,upper.max()+pad)
        ax.set_title(case_title(case), loc='left', pad=12)
        ax.set_ylabel('Толщина стенки, мм')
        ax.set_xlabel('Расстояние по трубе, км')
        ax.grid(color=LIGHT,axis='y');ax.set_axisbelow(True)
    axes[0].legend(loc='lower right',frameon=False,ncol=2,fontsize=9)
    fig.subplots_adjust(left=.085, right=.96, top=.76, bottom=.09, hspace=.58)
    save(fig,'uncertainty')


def main():
    data=json.loads((ROOT/'evidence/plot_data.json').read_text(encoding='utf-8'))
    metrics(data);case_profiles(data);robustness(data);observed_forecast(data);architecture();priority_map(data);forecast_range(data)
    print(f'Rendered seven figure pairs in {OUT}')


if __name__=='__main__':
    main()
