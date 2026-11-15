"""Physical-key validation and observed-only development scoring."""
import numpy as np
import pandas as pd
KEYS = ['example_id', 'id', 'segment_id', 'target_date']
METRICS = ('mae', 'mse', 'rmse', 'thin10_mae', 'signed_pearson_r', 'pearson_r2')

def read_forecast(path):
    return pd.read_csv(path, dtype={'example_id': str, 'id': str})


def normalize_forecast(frame):
    """Canonical physical keys; reject malformed inputs before any comparison."""
    required = KEYS + ['y_true', 'prediction_mm']
    if not set(required).issubset(frame):
        raise ValueError('Forecast lacks full keys, labels or predictions')
    result = frame[required].copy()
    for col in ('id', 'example_id'):
        if result[col].isna().any():
            raise ValueError('Missing physical forecast key')
        result[col] = result[col].astype(str)
    result['target_date'] = pd.to_datetime(result.target_date, errors='raise').dt.strftime('%Y-%m-%d')
    segments = pd.to_numeric(result.segment_id, errors='raise').to_numpy(float)
    if not np.isfinite(segments).all() or not np.equal(segments, np.floor(segments)).all() or (segments < 0).any():
        raise ValueError('Segment IDs must be finite nonnegative integers')
    result['segment_id'] = segments.astype(np.int64)
    if (result[KEYS].isna().any().any() or result.duplicated(KEYS).any()
            or result.duplicated(['id', 'segment_id', 'target_date']).any()):
        raise ValueError('Duplicate or missing forecast keys')
    for col in ('y_true', 'prediction_mm'):
        result[col] = pd.to_numeric(result[col], errors='raise').astype(float)
    if not np.isfinite(result.prediction_mm).all() or np.isinf(result.y_true).any():
        raise ValueError('Nonfinite predictions or infinite target labels')
    return result


def align_forecast(frame, reference):
    """Return frame in reference-key order; labels and observation masks must match."""
    frame, reference = normalize_forecast(frame), normalize_forecast(reference)
    fi, ri = pd.MultiIndex.from_frame(frame[KEYS]), pd.MultiIndex.from_frame(reference[KEYS])
    if len(fi) != len(ri) or len(fi.difference(ri)) or len(ri.difference(fi)):
        raise ValueError('Forecast physical key support differs')
    result = frame.set_index(KEYS).reindex(ri).reset_index()
    if not np.array_equal(result.y_true.to_numpy(), reference.y_true.to_numpy(), equal_nan=True):
        raise ValueError('Forecast labels or observed mask differ')
    return result


def unit_metrics(frame):
    """One row per pipe/date; full grid retained, observed labels scored only."""
    rows = []
    for (date, pid), full in frame.groupby(['target_date', 'id'], sort=True):
        g = full.loc[full.y_true.notna()]
        if g.empty:
            raise ValueError('An audited pipe/date has no observed labels')
        target, prediction = g.y_true.to_numpy(), g.prediction_mm.to_numpy()
        error = prediction - target
        r = (float(np.corrcoef(prediction, target)[0, 1])
             if len(g) > 1 and target.std() > 0 and prediction.std() > 0 else None)
        rows.append({'target_date': date, 'id': pid, 'grid_rows': len(full), 'observed_rows': len(g),
                     'mae': float(np.abs(error).mean()), 'mse': float(np.square(error).mean()),
                     'rmse': float(np.sqrt(np.square(error).mean())),
                     'thin10_mae': float(np.abs(error[target <= np.quantile(target, .1)]).mean()),
                     'signed_pearson_r': r, 'pearson_r2': None if r is None else r * r,
                     'mean_signed_error_mm': float(error.mean())})
    return rows


def macro_metrics(rows):
    """Equal pipes within date, then equal dates; RMSE remains a macro average."""
    frame = pd.DataFrame(rows)
    if frame.empty:
        return None
    result = {}
    # Undefined correlation is kept undefined instead of silently skipping units.
    for metric in METRICS:
        result[metric] = (float(frame.groupby('target_date')[metric].mean().mean())
                          if frame[metric].notna().all() else None)
    result['sqrt_macro_mse'] = float(np.sqrt(result['mse']))
    result['pipe_date_units'] = len(frame)
    result['target_dates'] = int(frame.target_date.nunique())
    return result

def metrics(frame):
    frame = frame.sort_values(['target_date', 'id', 'segment_id'], kind='stable')
    rows = unit_metrics(frame)
    for row in rows:
        part = frame.loc[frame.target_date.eq(row['target_date']) & frame.id.eq(row['id'])]
        part = part.loc[part.y_true.notna()].sort_values('segment_id', kind='stable')
        actual, predicted = part.y_true.to_numpy(), part.prediction_mm.to_numpy()
        count = max(1, int(np.ceil(len(part) / 10)))
        true_top = np.argsort(actual, kind='stable')[:count]
        pred_top = np.argsort(predicted, kind='stable')[:count]
        tail = actual <= np.quantile(actual, .1)
        row['thin10_positive_error_mm'] = float(np.maximum(predicted[tail] - actual[tail], 0).mean())
        row['lowest10_recall'] = len(set(true_top) & set(pred_top)) / count
        row['lowest10_k'] = count
    macro = macro_metrics(rows)
    for name in ('thin10_positive_error_mm', 'lowest10_recall'):
        macro[name] = float(pd.DataFrame(rows).groupby('target_date')[name].mean().mean())
    return {'macro': macro, 'per_pipe_date': rows}

def score(frame):
    result = metrics(frame)
    for row in result['per_pipe_date']:
        part = frame.loc[frame.id.eq(row['id']) & frame.target_date.eq(row['target_date']) & frame.y_true.notna()]
        y, prediction = part.y_true.to_numpy(), part.prediction_mm.to_numpy()
        denominator = np.sum((y - y.mean()) ** 2)
        row['r2'] = float(1 - np.sum((prediction - y) ** 2) / denominator) if denominator > 0 else None
        row['lowest10_hits'] = int(round(row['lowest10_recall'] * row['lowest10_k']))
    unit = pd.DataFrame(result['per_pipe_date'])
    result['macro']['r2'] = float(unit.groupby('target_date').r2.mean().mean()) if unit.r2.notna().all() else None
    return result
