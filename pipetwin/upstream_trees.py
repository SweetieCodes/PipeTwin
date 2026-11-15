"""Load non-executable numerical tree arrays for deterministic inference."""
import json
import numpy as np
import pandas as pd
from .upstream_features import COLUMNS,matrix

def filled(x, fill):
    x = np.asarray(x, float)
    return np.where(np.isfinite(x), x, fill)

class TreeBundle:
    """Frozen numerical trees; never unpickle an estimator to replay inference."""

    def __init__(self, trees, fill, mode='mean', offset=0.0, float32=True):
        self.trees, self.fill = (trees, np.asarray(fill, float))
        self.mode, self.offset, self.float32 = (mode, offset, float32)

    def predict(self, x):
        x = filled(x, self.fill).astype(np.float32 if self.float32 else np.float64)
        total = np.zeros(len(x), float)
        rows = np.arange(len(x))
        for tree in self.trees:
            node = np.zeros(len(x), int)
            while True:
                active = tree['left'][node] >= 0
                if not active.any():
                    break
                use = rows[active]
                current = node[active]
                left = x[use, tree['feature'][current]] <= tree['threshold'][current]
                node[use] = np.where(left, tree['left'][current], tree['right'][current])
            total += tree['value'][node]
        if self.mode == 'mean':
            total /= len(self.trees)
        return total + self.offset

class ShapeForest:

    def __init__(self, kind, seed, columns=None):
        self.kind, self.seed = (kind, seed)
        self.columns = list(COLUMNS if columns is None else columns)
        self.layers, self.diagnostics = ([], {})

    def raw(self, frame):
        x = matrix(frame, self.columns).to_numpy(float)
        first = np.column_stack([m.predict(x) for m in self.layers[0]])
        if len(self.layers) == 1:
            return first.mean(axis=1)
        augmented = np.column_stack([x, first])
        return np.mean([m.predict(augmented) for m in self.layers[1]], axis=0)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as arrays:
            meta = json.loads(str(arrays['metadata']))
            if meta['schema'] != 1 or len(set(meta['columns'])) != len(meta['columns']):
                raise ValueError('Model schema or columns differ')
            model = cls(meta['kind'], meta['seed'], meta['columns'])
            model.diagnostics = meta['diagnostics']
            for li, specs in enumerate(meta['layers']):
                layer = []
                for mi, spec in enumerate(specs):
                    prefix = f'l{li}_m{mi}'
                    trees = [{k: arrays[f'{prefix}_t{ti}_{k}'].copy() for k in ('left', 'right', 'feature', 'threshold', 'value')} for ti in range(spec['n_trees'])]
                    layer.append(TreeBundle(trees, arrays[prefix + '_fill'].copy(), spec['mode'], spec['offset'], spec['float32']))
                model.layers.append(layer)
        return model
