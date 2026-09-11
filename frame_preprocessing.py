"""Train-only frame preprocessing, raw-frame bundles, and versioned caches."""
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sklearn.decomposition import PCA

PREPROCESSING_VERSION = "train_only_frames_v1"
DEFAULT_CACHE_ROOT = Path(__file__).resolve().parent / "results" / "review_revision" / "cache"


class FramePreprocessor:
    """Fit ordinal categories, finite medians, and optional PCA on training only.

    Category codes are >=0; unknown categories are -1 and missing categories
    -2. Unused pandas categorical levels are ignored. Numerical infinities are
    missing; all-missing numerical columns use zero. The object is pickleable.
    """
    def __init__(self, max_features: int | None = 100, random_state: int = 2027):
        if max_features is not None and max_features < 1:
            raise ValueError("max_features must be positive or None")
        self.max_features = max_features
        self.random_state = random_state
        self.version = PREPROCESSING_VERSION

    def fit(self, frame: pd.DataFrame) -> "FramePreprocessor":
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise ValueError("fit requires a nonempty pandas DataFrame")
        if not frame.columns.is_unique:
            raise ValueError("duplicate feature names are not supported")
        self.columns_ = tuple(frame.columns)
        self.raw_feature_count = len(self.columns_)
        self.category_maps_, self.medians_ = {}, {}
        for column in self.columns_:
            series = frame[column]
            if is_bool_dtype(series.dtype) or not is_numeric_dtype(series.dtype):
                values = pd.unique(series.dropna().astype(object))
                self.category_maps_[column] = {value: i for i, value in enumerate(values)}
            else:
                values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
                finite = values[np.isfinite(values)]
                self.medians_[column] = float(np.median(finite)) if len(finite) else 0.0
        encoded = self._encode(frame)
        self.pca_ = None
        if self.max_features is not None and encoded.shape[1] > self.max_features:
            self.pca_ = PCA(n_components=min(self.max_features, len(frame), encoded.shape[1]),
                            random_state=self.random_state)
            self.pca_.fit(encoded)
        self.feature_count = encoded.shape[1] if self.pca_ is None else self.pca_.n_components_
        self.categorical_mask = np.asarray(
            [column in self.category_maps_ for column in self.columns_]
            if self.pca_ is None else [False] * self.feature_count, dtype=bool)
        return self

    def _encode(self, frame: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "columns_"):
            raise ValueError("preprocessor has not been fitted")
        if not isinstance(frame, pd.DataFrame) or tuple(frame.columns) != self.columns_:
            raise ValueError("transform columns must match fitted columns in order")
        columns = []
        bound = np.finfo(np.float32).max
        for column in self.columns_:
            series = frame[column]
            if column in self.category_maps_:
                values = series.astype(object).map(self.category_maps_[column]).fillna(-1).to_numpy(np.float64)
                values[pd.isna(series).to_numpy()] = -2
            else:
                values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan).copy()
                values[~np.isfinite(values)] = self.medians_[column]
                values = np.clip(values, -bound, bound)
            columns.append(values)
        return np.ascontiguousarray(np.column_stack(columns), dtype=np.float32)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "pca_"):
            raise ValueError("preprocessor has not been fitted")
        result = self._encode(frame)
        if self.pca_ is not None:
            result = self.pca_.transform(result) if len(result) else np.empty((0, self.feature_count))
        result = np.ascontiguousarray(result, dtype=np.float32)
        if not np.isfinite(result).all():
            raise ValueError("preprocessing produced nonfinite values")
        return result

    def fit_transform(self, frame: pd.DataFrame) -> np.ndarray:
        return self.fit(frame).transform(frame)

    @property
    def state_bytes(self) -> int:
        return len(pickle.dumps(self, protocol=pickle.HIGHEST_PROTOCOL))


def fit_frame_preprocessor(frame, max_features=100, random_state=2027):
    return FramePreprocessor(max_features, random_state).fit(frame)


def make_frame_bundle(name, raw_train, raw_test, y_train, y_test, source,
                      max_features=100, fit_frame=None):
    """Construct a harness bundle, retaining aligned raw frames for inner fits."""
    from benchmark_context_sweep import DatasetBundle
    raw_train = raw_train.reset_index(drop=True).copy()
    raw_test = raw_test.reset_index(drop=True).copy()
    preprocessor = fit_frame_preprocessor(raw_train if fit_frame is None else fit_frame,
                                          max_features=max_features)
    return DatasetBundle(name, preprocessor.transform(raw_train), preprocessor.transform(raw_test),
                         np.ascontiguousarray(y_train), np.ascontiguousarray(y_test), source,
                         raw_X_train=raw_train, raw_X_test=raw_test,
                         preprocessor=preprocessor, preprocessing_version=PREPROCESSING_VERSION)


def refit_bundle(bundle, train_indices, fit_indices=None, test_indices=None, max_features=100):
    """Refit on explicit raw training indices (calibration indices if supplied).

    All indices address the original bundle. train_indices select returned
    training rows; fit_indices select the only rows that fit preprocessing.
    test_indices optionally select original test rows. For inner validation,
    fit FramePreprocessor on raw_X_train.iloc[fit_indices] directly.
    """
    if getattr(bundle, "raw_X_train", None) is None or getattr(bundle, "raw_X_test", None) is None:
        raise ValueError("raw frames required: rebuild using a versioned dataset loader")
    train_indices = np.asarray(train_indices, dtype=int)
    fit_indices = train_indices if fit_indices is None else np.asarray(fit_indices, dtype=int)
    test_indices = np.arange(len(bundle.y_test)) if test_indices is None else np.asarray(test_indices, dtype=int)
    return make_frame_bundle(bundle.name, bundle.raw_X_train.iloc[train_indices],
                             bundle.raw_X_test.iloc[test_indices], bundle.y_train[train_indices],
                             bundle.y_test[test_indices], bundle.source, max_features=max_features,
                             fit_frame=bundle.raw_X_train.iloc[fit_indices])


def processed_cache_dir(kind, *, root=None, **parameters):
    """Parameter- and protocol-addressed cache: legacy bundles are never read."""
    config = {"preprocessing_version": PREPROCESSING_VERSION, **parameters}
    digest = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
    return (DEFAULT_CACHE_ROOT if root is None else Path(root)) / kind / f"{PREPROCESSING_VERSION}_{digest}"


def read_frame_bundle(path):
    bundle = pickle.loads(Path(path).read_bytes())
    if (getattr(bundle, "preprocessing_version", None) != PREPROCESSING_VERSION
            or getattr(bundle, "raw_X_train", None) is None
            or getattr(bundle, "raw_X_test", None) is None):
        raise ValueError(f"stale or incomplete preprocessing cache: {path}")
    return bundle
