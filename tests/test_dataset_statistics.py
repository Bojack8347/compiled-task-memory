"""Regression tests for the statistical unit identified in the paper review."""
import unittest

import numpy as np
import pandas as pd

from dataset_statistics import bootstrap_delta, dataset_clusters


class DatasetStatisticsTests(unittest.TestCase):
    def test_replication_of_correlated_folds_cannot_narrow_interval(self):
        per_dataset = pd.Series([-.01, -.01, .02, .02],
                                index=pd.Index(list('abcd'), name='dataset'))
        repeated = pd.concat([per_dataset] * 3, keys=[0, 1, 2], names=['fold'])
        self.assertEqual(bootstrap_delta(per_dataset), bootstrap_delta(repeated))

    def test_average_seeds_then_folds_with_equal_dataset_weight(self):
        index = pd.MultiIndex.from_tuples([('a', 0, 1), ('a', 0, 2),
                                          ('a', 1, 1), ('b', 0, 1)],
                                         names=['dataset', 'fold', 'seed'])
        delta = pd.Series([.01, .03, .08, -.02], index=index)
        np.testing.assert_allclose(dataset_clusters(delta), [.05, -.02])
        self.assertAlmostEqual(bootstrap_delta(delta)['mean_delta_points'], 1.5)

    def test_invalid_or_unidentified_repeated_units_are_rejected(self):
        with self.assertRaises(ValueError):
            bootstrap_delta([0., float('nan')])
        with self.assertRaises(ValueError):
            bootstrap_delta(pd.Series([1., 2.], index=['a', 'a']))
        with self.assertRaises(ValueError):
            bootstrap_delta(pd.Series([1.], index=['a']))


if __name__ == '__main__':
    unittest.main()
