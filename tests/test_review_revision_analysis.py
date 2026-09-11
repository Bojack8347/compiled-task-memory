"""Statistical unit and completeness checks; no model execution."""
import hashlib
import itertools
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_review_revision import (MATCHED_ARMS, audit_grid, bootstrap_delta,
                                     dataset_means, matched_summary, paired_summary)


class AnalysisTests(unittest.TestCase):
    def test_dataset_clusters_have_equal_weight_after_seed_and_fold_averaging(self):
        # Dataset a has more seeds in fold 0 than fold 1; neither fold nor a
        # itself may get a larger contribution merely because of replication.
        frame = pd.DataFrame({'dataset': ['a', 'a', 'a', 'b'], 'fold': [0, 0, 1, 0],
                              'seed': [1, 2, 1, 1], 'test_auc': [.2, .4, .9, .1]})
        means = dataset_means(frame)
        np.testing.assert_allclose(means[['a', 'b']], [.6, .1])
        summary = bootstrap_delta(means)
        self.assertAlmostEqual(summary['mean_delta_points'], 35.)
        self.assertEqual(summary['n_datasets'], 2)
        np.testing.assert_allclose(summary['ci95_points'], [10., 60.])

    def test_missing_duplicate_and_nonfinite_cells_prevent_completeness(self):
        expected = {('a', 41), ('a', 42)}
        frame = pd.DataFrame({'dataset': ['a', 'a'], 'seed': [41, 42], 'test_auc': [.7, .8]})
        self.assertTrue(audit_grid(frame, ['dataset', 'seed'], expected)['complete'])
        self.assertFalse(audit_grid(frame.iloc[:1], ['dataset', 'seed'], expected)['complete'])
        self.assertFalse(audit_grid(pd.concat([frame, frame.iloc[:1]]), ['dataset', 'seed'], expected)['complete'])
        frame.loc[1, 'test_auc'] = np.nan
        self.assertFalse(audit_grid(frame, ['dataset', 'seed'], expected)['complete'])

    def test_common_dataset_subset_is_not_used_for_inference(self):
        left = pd.DataFrame({'dataset': ['a', 'b'], 'test_auc': [.7, .8]})
        right = pd.DataFrame({'dataset': ['a'], 'test_auc': [.6]})
        result = paired_summary(left, right, ['a', 'b'], 'difference')
        self.assertEqual(result['status'], 'pending')
        self.assertNotIn('ci95_points', result)

    def test_explicit_complete_matched_grid_and_factorial_interaction(self):
        protocol = {'datasets': ['a', 'b'], 'seeds': [41, 42], 'sizes': [512],
                    'fold': 0, 'include_released': True}
        protocol_id = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16]
        arms = MATCHED_ARMS + ['full_context_cached']
        quality = {'selected_rows': .6, 'feature_ce': .7, 'feature_ce_kl': .71,
                   'embedding_ce': .7, 'embedding_ce_kl': .73,
                   MATCHED_ARMS[-1]: .75, 'full_context_cached': .8}
        rows = [{'protocol_id': protocol_id, 'dataset': dataset, 'fold': 0,
                 'seed': seed, 'arm': arm, 'budget': 1000 if arm == 'full_context_cached' else 512,
                 'test_auc': quality[arm]} for dataset, seed, arm in itertools.product(
                     protocol['datasets'], protocol['seeds'], arms)]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / protocol_id
            directory.mkdir()
            (directory/'protocol.json').write_text(json.dumps(protocol))
            path = directory/'results.csv'
            pd.DataFrame(rows).to_csv(path, index=False)
            result = matched_summary(path)
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(result['expected_cells'], 28)
            interaction = next(c for c in result['comparisons'] if c['comparison'].startswith('KL gain interaction'))
            self.assertAlmostEqual(interaction['mean_delta_points'], 2.)
            incomplete = [r for r in rows if not (r['dataset'] == 'a' and r['seed'] == 41 and r['arm'] == 'embedding_ce_kl')]
            pd.DataFrame(incomplete).to_csv(path, index=False)
            result = matched_summary(path)
            self.assertEqual(result['status'], 'pending')
            self.assertFalse(any(c['comparison'].startswith('KL gain interaction') for c in result['comparisons']))
            self.assertEqual(next(c for c in result['comparisons'] if c['comparison'].startswith('embedding_ce_kl minus embedding_ce'))['status'], 'pending')

    def test_smoke_protocol_cannot_enter_scientific_report(self):
        with self.assertRaises(ValueError):
            matched_summary(Path('results/review_revision/matched_context_smoke/protocol/results.csv'))


if __name__ == '__main__':
    unittest.main()
