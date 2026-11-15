"""Explicit randomness policy for the released CPU workflow."""
import os
import random

DEFAULT_SEED = 42
ENSEMBLE_SEEDS = (42, 7)


def configure(seed=DEFAULT_SEED):
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    # Model seeds are explicit; hash iteration order does not select samples.
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    os.environ.setdefault('MKL_NUM_THREADS', '2')
    return {'seed': seed, 'ensemble_seeds': list(ENSEMBLE_SEEDS),
            'device': 'cpu', 'selection': 'No tuning at inference'}
