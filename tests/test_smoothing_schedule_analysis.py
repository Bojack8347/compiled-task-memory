"""Bounded CPU tests for schedule selection and complete-cohort inference."""
import unittest
import io
import numpy as np
import pandas as pd
from analyze_smoothing_schedule_revision import selected, paired_effect, read_scores
from smoothing_schedule_protocol import require_grid


class ScheduleAnalysisTests(unittest.TestCase):
    def frame(self):
        rows = []
        for dataset in ['a', 'b']:
            for seed in [41, 42, 43]:
                for objective in ['ce', 'ce_kl', 'confidence_matched_ls']:
                    for steps in [25, 100]:
                        for lr in [.01, .03]:
                            rows.append(dict(dataset=dataset, seed=seed, objective=objective,
                                             steps=steps, learning_rate=lr, val_auc=.8,
                                             test_auc=.6 if objective=='ce' else .7))
        return pd.DataFrame(rows)

    def test_selection_uses_validation_and_stable_ties_only(self):
        frame = self.frame()
        best = selected(frame.sample(frac=1, random_state=9), 'validation_selected')
        self.assertTrue((best.steps == 25).all())
        self.assertTrue((best.learning_rate == .01).all())
        frame.test_auc = np.arange(len(frame))[::-1]
        shuffled = selected(frame.sample(frac=1, random_state=12), 'validation_selected')
        pd.testing.assert_frame_equal(best[['steps', 'learning_rate']], shuffled[['steps', 'learning_rate']])
        ix = (frame.dataset == 'a') & (frame.seed == 41) & (frame.objective == 'ce') & (frame.steps == 100) & (frame.learning_rate == .03)
        frame.loc[ix, 'val_auc'] = .9
        chosen = selected(frame, 'validation_selected').loc[('a', 41, 'ce')]
        self.assertEqual((chosen.steps, chosen.learning_rate), (100, .03))

    def test_csv_round_trip_keeps_distinct_validation_scores(self):
        source = io.StringIO("dataset,seed,objective,steps,learning_rate,val_auc,test_auc\n"
                             "a,42,confidence_matched_ls,100,0.01,0.9507936507936507,0.9150647383416887\n"
                             "a,42,confidence_matched_ls,200,0.01,0.9507936507936509,0.9139827604861688\n")
        frame = read_scores(source)
        self.assertGreater(frame.iloc[1].val_auc, frame.iloc[0].val_auc)
        self.assertEqual(selected(frame, 'validation_selected').iloc[0].steps, 200)

    def test_shared_schedule_is_exact(self):
        rows = selected(self.frame(), 'shared')
        self.assertTrue((rows.steps == 100).all())
        self.assertTrue((rows.learning_rate == .03).all())

    def test_duplicate_or_missing_grid_is_rejected(self):
        frame = self.frame()
        args = dict(names=['a', 'b'], seeds=[41, 42, 43], steps=[25, 100], lrs=[.01, .03],
                    extra={'objective': ['ce', 'ce_kl', 'confidence_matched_ls']})
        require_grid(frame, **args)
        with self.assertRaisesRegex(ValueError, 'Grid mismatch'):
            require_grid(frame.iloc[1:], **args)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            require_grid(pd.concat([frame, frame.iloc[:1]], ignore_index=True), **args)
        frame.loc[0, 'dataset'] = 'unexpected'
        with self.assertRaisesRegex(ValueError, 'Grid mismatch'):
            require_grid(frame, **args)

    def test_selection_rejects_missing_shared_and_nonfinite_validation(self):
        frame = self.frame()
        with self.assertRaisesRegex(ValueError, 'Incomplete selection'):
            selected(frame.drop(index=3), 'shared')
        frame.loc[0, 'val_auc'] = np.nan
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            selected(frame, 'validation_selected')

    def test_seed_average_precedes_dataset_bootstrap(self):
        frame = selected(self.frame(), 'shared')
        frame.loc[('a', 41, 'ce_kl'), 'test_auc'] = .9
        result = paired_effect(frame, 'ce_kl', 'ce')
        self.assertEqual(result['n_datasets'], 2)
        self.assertAlmostEqual(result['per_dataset_delta_points']['a'], 50/3)
        self.assertAlmostEqual(result['per_dataset_delta_points']['b'], 10)
        self.assertAlmostEqual(result['mean_delta_points'], 40/3)


if __name__ == '__main__':
    unittest.main()
