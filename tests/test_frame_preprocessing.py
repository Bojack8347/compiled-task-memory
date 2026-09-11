"""CPU-only behavioral checks for the revised leakage boundary and caches."""
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from frame_preprocessing import (FramePreprocessor, make_frame_bundle,
                                 processed_cache_dir, read_frame_bundle, refit_bundle)


class FramePreprocessingTests(unittest.TestCase):
    def test_test_values_cannot_change_train_encoding_or_pca(self):
        train = pd.DataFrame({'a': [1., 2., np.nan, 4.],
                              'b': [2., 1., 4., 8.],
                              'c': pd.Categorical(['b', 'a', 'b', None], categories=['a', 'b', 'test_only'])})
        test = train.iloc[:2].copy()
        a = make_frame_bundle('x', train, test, np.arange(4), np.arange(2), 'test', max_features=2)
        test['a'] = [1e6, -1e6]
        test['c'] = ['new', 'test_only']
        b = make_frame_bundle('x', train, test, np.arange(4), np.arange(2), 'test', max_features=2)
        np.testing.assert_array_equal(a.X_train, b.X_train)
        np.testing.assert_array_equal(a.preprocessor.pca_.components_, b.preprocessor.pca_.components_)
        self.assertNotIn('test_only', a.preprocessor.category_maps_['c'])
        self.assertEqual(a.preprocessor.medians_['a'], 2.)

    def test_unseen_missing_categories_and_finite_numeric_imputation(self):
        train = pd.DataFrame({'num': [1., 3., np.inf, np.nan],
                              'empty': [np.nan, np.inf, -np.inf, np.nan],
                              'cat': pd.Categorical(['a', 'b', 'a', None], categories=['a', 'b', 'unused']),
                              'flag': pd.Series([True, False, pd.NA, True], dtype='boolean')})
        p = FramePreprocessor(max_features=None).fit(train)
        test = pd.DataFrame({'num': [np.inf, -np.inf], 'empty': [np.nan, 5.],
                             'cat': ['unused', None], 'flag': [None, True]})
        z = p.transform(test)
        np.testing.assert_array_equal(z, [[2., 0., -1., -2.], [2., 5., -2., 0.]])
        self.assertEqual(z.dtype, np.float32)
        self.assertTrue(z.flags.c_contiguous)
        self.assertTrue(np.isfinite(z).all())
        restored = pickle.loads(pickle.dumps(p))
        np.testing.assert_array_equal(restored.transform(test), z)
        self.assertGreater(p.state_bytes, 0)
        self.assertEqual(p.feature_count, 4)

    def test_calibration_only_refit_excludes_remaining_train_and_test(self):
        train = pd.DataFrame({'a': [1., 3., 1000., np.nan], 'c': ['a', 'b', 'future', 'future']})
        test = pd.DataFrame({'a': [np.nan], 'c': ['future']})
        b = make_frame_bundle('x', train, test, np.array([0, 1, 0, 1]), np.array([0]), 'test')
        r = refit_bundle(b, [2, 3], fit_indices=[0, 1], max_features=None)
        self.assertEqual(r.preprocessor.medians_['a'], 2.)
        self.assertNotIn('future', r.preprocessor.category_maps_['c'])
        np.testing.assert_array_equal(r.X_test, [[2., -1.]])
        np.testing.assert_array_equal(r.y_train, [0, 1])
        self.assertEqual(r.raw_X_train.iloc[0]['a'], 1000.)

    def test_schema_mismatch_is_rejected(self):
        p = FramePreprocessor().fit(pd.DataFrame({'a': [1., 2.], 'b': [2., 3.]}))
        with self.assertRaises(ValueError):
            p.transform(pd.DataFrame({'b': [2.], 'a': [1.]}))

    def test_cache_keys_include_all_protocol_parameters_and_reject_legacy(self):
        config = dict(fold=0, max_train=16000, max_features=100, min_train=600, subset=None)
        baseline = processed_cache_dir('classification', **config)
        for name, value in [('fold', 1), ('max_train', 8000), ('max_features', 20),
                            ('min_train', 0), ('subset', ['example'])]:
            other = {**config, name: value}
            self.assertNotEqual(baseline, processed_cache_dir('classification', **other))
        self.assertEqual(baseline, processed_cache_dir('classification', **dict(reversed(list(config.items())))))
        from benchmark_context_sweep import DatasetBundle
        legacy = DatasetBundle('x', np.zeros((2, 1)), np.zeros((1, 1)), np.zeros(2), np.zeros(1), 'test')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'legacy.pkl'
            path.write_bytes(pickle.dumps(legacy))
            with self.assertRaises(ValueError):
                read_frame_bundle(path)

    def test_condition_data_refits_before_its_validation_split(self):
        from benchmark_latent_context import ConditionData
        from sklearn.model_selection import train_test_split
        import torch
        train = pd.DataFrame({'a': np.arange(20, dtype=float), 'c': ['a', 'b'] * 10})
        y = np.array([0, 1] * 10)
        _, val = train_test_split(np.arange(20), test_size=0.2, stratify=y, random_state=3031)
        test = pd.DataFrame({'a': [np.nan, 0.], 'c': ['new', 'a']})
        class Runtime:
            device = "cpu"
            max_features = 2
            def model_preprocess(self, stacked, stats_rows):
                return stacked
            def encode_rows(self, rows):
                return rows
        a = make_frame_bundle('x', train, test, y, np.array([0, 1]), 'test', max_features=None)
        da = ConditionData(Runtime(), a, 42, 0.2, 512, 512)
        train.loc[val, 'a'] = 100000.
        train.loc[val, 'c'] = 'validation_only'
        b = make_frame_bundle('x', train, test, y, np.array([0, 1]), 'test', max_features=None)
        db = ConditionData(Runtime(), b, 42, 0.2, 512, 512)
        self.assertEqual(da.frame_preprocessor.medians_, db.frame_preprocessor.medians_)
        self.assertNotIn('validation_only', db.frame_preprocessor.category_maps_['c'])
        torch.testing.assert_close(da.pool_tokens, db.pool_tokens, rtol=0, atol=0)
        torch.testing.assert_close(da.test_tokens, db.test_tokens, rtol=0, atol=0)

    def test_tabarena_loader_fits_after_official_split_and_train_cap(self):
        import tabarena_suite
        train_rows = 16
        raw = pd.DataFrame({'num': np.arange(20, dtype=float), 'cat': ['a', 'b'] * 10})
        raw.loc[16:, 'num'] = 1e6
        raw.loc[16:, 'cat'] = 'test_only'
        y = pd.Series([0, 1] * 10)

        class Dataset:
            name = 'toy'
            def get_data(self, **kwargs):
                return raw.copy(), y.copy(), None, None
        class OpenMLClassificationTask:
            target_name = 'target'
            def get_dataset(self):
                return Dataset()
            def get_train_test_split_indices(self, **kwargs):
                return np.arange(train_rows), np.arange(train_rows, 20)
        with tempfile.TemporaryDirectory() as tmp:
            def keyed(kind, **config):
                return processed_cache_dir(kind, root=Path(tmp), **config)
            with patch.object(tabarena_suite, 'TABARENA_V01_TASK_IDS', (1,)), \
                 patch.object(tabarena_suite, 'processed_cache_dir', side_effect=keyed), \
                 patch.object(tabarena_suite, 'configure_openml_cache'), \
                 patch('openml.tasks.get_task', return_value=OpenMLClassificationTask()):
                b = tabarena_suite.build_tabarena_datasets(min_train=0, max_train=8, subset=['toy'], verbose=False)['toy']
                self.assertEqual(len(b.y_train), 8)
                self.assertEqual(b.preprocessor.medians_['num'], b.raw_X_train['num'].median())
                self.assertNotIn('test_only', b.preprocessor.category_maps_['cat'])
                np.testing.assert_array_equal(b.X_test[:, 1], -np.ones(4))
                loaded = tabarena_suite.build_tabarena_datasets(min_train=0, max_train=8, subset=['toy'], verbose=False)['toy']
                np.testing.assert_array_equal(loaded.X_train, b.X_train)


if __name__ == '__main__':
    unittest.main()
