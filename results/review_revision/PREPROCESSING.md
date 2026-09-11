# Revised preprocessing protocol

Protocol version: `train_only_frames_v1`.

All changed dataset loaders now split and apply the training-row cap before fitting feature preprocessing. Numerical medians use finite training values only (zero for an all-missing column). Categorical vocabularies use observed training values only; unknown categories map to -1, missing categories to -2. Optional PCA is fitted on the same training rows. Raw frames stay aligned with labels on the returned bundle.

```python
from tabarena_suite import build_tabarena_datasets
from frame_preprocessing import FramePreprocessor, refit_bundle

bundle = build_tabarena_datasets(verbose=False)["APSFailure"]
prep = FramePreprocessor(max_features=100).fit(bundle.raw_X_train.iloc[fit_indices])
X_fit = prep.transform(bundle.raw_X_train.iloc[fit_indices])
X_val = prep.transform(bundle.raw_X_train.iloc[val_indices])
X_test = prep.transform(bundle.raw_X_test)
```

`FramePreprocessor` is pickleable. `feature_count`, `raw_feature_count`, `categorical_mask`, and `state_bytes` expose output shape, category metadata, and serialized state size. PCA output has no categorical features. `fit_frame_preprocessor` is a convenience constructor.

`refit_bundle(bundle, train_indices, fit_indices=None, test_indices=None, max_features=100)` returns a new bundle. All indices refer to the original bundle. Only `fit_indices` fit preprocessing (default: `train_indices`); this supports an initial, fixed calibration partition whose rows are excluded from deletable shards. `make_frame_bundle` constructs bundles from raw frames directly.

The original six positional `DatasetBundle` fields remain compatible. Added optional fields are `raw_X_train`, `raw_X_test`, `preprocessor`, and `preprocessing_version`. Legacy bundles without raw frames cannot be refitted; `refit_bundle` rejects them. `ConditionData` refits preprocessing on its own training pool before transforming its validation/test rows. General legacy `development_split` retains its old four-array interface; new nested-tuning experiments must use the raw-frame API above so validation and test use the same fitted transformer.

Classification, regression, small-task, and large-N processed caches are under `results/review_revision/cache/`, addressed by protocol version and relevant parameters (fold, row/feature caps, class floors, subset, and split seed). Old `results/tabarena_cache*`, `tabarena_reg_cache`, and `large_n_cache` bundles are never reused by these loaders. The Real-35 loader caches only raw OpenML downloads and refits on each call. The 51-task TabArena v0.1 membership is pinned in `tabarena_suite.py`, so the workspace's existing raw OpenML cache suffices offline. A copy of the original raw cache was placed under `.cache/openml`; loaders do not write to the home-directory cache.

The legacy regression pilot (`benchmark_regression_pilot.regression_datasets`) also retains raw frames and fits through `make_frame_bundle`. It now splits before applying its 12,000-row **training** cap, and drops invalid targets only; missing feature values use training-fitted imputation. Historical pilot runs instead capped the whole dataset before splitting, so their row counts and preprocessing are a different protocol. Focused mocked-loader tests exercise held-out/test-only categories, training-cap exclusions and missing values without network or GPU use.

Historical experiment CSVs and paper numbers were not rewritten or relabeled. They remain historical results under the old preprocessing. New experiments must write to `results/review_revision/` and must not resume append-only historical CSVs, which do not carry this protocol version.

Validation:

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_frame_preprocessing.py' -v
```

Seven CPU tests verify test/validation perturbation invariance, train-only PCA and category vocabularies, unseen/missing handling, finite imputation, calibration-only refitting, serialization, schema validation, keyed cache isolation, stale-cache rejection, and official split/cap ordering. Offline smoke/build checks passed for all 35 classification tasks, all 13 regression tasks, all 3 excluded small tasks, Real-35 credit-g, and large-N miniboone (122,064 training rows, 50 features).

Regression pilot loader validation:

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_regression_pilot_loader.py' -v
```
