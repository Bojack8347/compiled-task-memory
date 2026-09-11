"""Canonical paired dataset bootstrap used by revision and historical analyses.

Average seeds within each dataset/fold, then folds within each dataset. The
bootstrap samples datasets with equal weight. Inputs are paired AUC differences
in [0, 1] units; returned effects and intervals are percentage points. Intervals
are unadjusted percentile intervals, not equivalence tests.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def dataset_means(frame, metric='test_auc'):
    """Reduce long-form, single-arm observations to one value per dataset."""
    if 'fold' in frame:
        return frame.groupby(['dataset', 'fold'])[metric].mean().groupby('dataset').mean()
    return frame.groupby('dataset')[metric].mean()


def dataset_clusters(delta):
    """Collapse named dataset/fold/seed indices before bootstrap resampling.

    Pair arms before calling this function. Missing or nonfinite differences
    are errors rather than implicitly shrinking the cohort.
    """
    delta = pd.Series(delta, dtype=float)
    if not np.isfinite(delta.to_numpy()).all():
        raise ValueError('Paired differences must all be finite')
    if 'dataset' in delta.index.names:
        if 'fold' in delta.index.names:
            delta = delta.groupby(level=['dataset', 'fold']).mean()
        delta = delta.groupby(level='dataset').mean()
    elif isinstance(delta.index, pd.MultiIndex) or not delta.index.is_unique:
        raise ValueError('Repeated observations require an index named dataset')
    return delta.sort_index()


def bootstrap_delta(delta, resamples=10000, seed=2027):
    """Bootstrap the mean paired effect across independent dataset clusters."""
    delta = dataset_clusters(delta)
    values = delta.to_numpy() * 100
    if len(values) < 2:
        raise ValueError('At least two finite dataset clusters required for an interval')
    if resamples < 1:
        raise ValueError('At least one bootstrap resample required')
    rng = np.random.default_rng(seed)
    boots = values[rng.integers(0, len(values), size=(resamples, len(values)))].mean(axis=1)
    return {'n_datasets': len(values), 'mean_delta_points': float(values.mean()),
            'median_delta_points': float(np.median(values)),
            'ci95_points': [float(x) for x in np.quantile(boots, [.025, .975])],
            'dataset_win_fraction': float(np.mean(values > 0)),
            'per_dataset_delta_points': {str(k): float(v*100) for k, v in delta.items()}}
