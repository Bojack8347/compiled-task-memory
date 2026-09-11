"""CPU-only checks for exact pairing and the smoothing report's inference gate."""
import itertools
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from teacher_uniform_rescoring_analysis import audit_uniform_rescoring, corrected_primary_v1

from analyze_label_smoothing_revision import (
    DATASETS35, FAMILIES, OBJECTIVE, RULE, VERSION, analyze, pair_references,
    paper_dataset_text, paper_text, summarize, summarize_native_sensitivity, summarize_uniform_scoring, validate_control_values, validate_protocol, v1_verification_audit,
)


def protocol():
    return {'version':VERSION, 'expected_cells':840, 'expected_control_cells':420, 'expected_fresh_reference_cells':420, 'fresh_modern_references':True, 'datasets':DATASETS35,
            'families':FAMILIES, 'seeds':[41,42,43], 'fold':0, 'k':512,
            'steps':100, 'alpha_rule':RULE, 'objective':OBJECTIVE}


def inputs():
    control, modern, matched = [], [], []
    for family_index, family in enumerate(FAMILIES):
        reference = matched if family.startswith('v1_') else modern
        prefix = family.removeprefix('v1_')
        for name, seed in itertools.product(DATASETS35, [41,42,43]):
            ce = .55 + .08*family_index + .001*(seed-41)
            common = dict(dataset=name, fold=0, seed=seed, n_train=1000, n_test=200)
            control.append(dict(**common, family=family, arm=family+'_confidence_matched_ls',
                baseline_protocol='matched-id' if family.startswith('v1_') else 'control-id',
                objective='confidence_matched_ls', historical_ce_auc=ce if family.startswith('v1_') else ce-.04,
                historical_ce_kl_auc=ce+.03 if family.startswith('v1_') else ce-.02,
                k=512, steps=100, n_classes=2, alpha=.2, teacher_mean_correct_probability=.8,
                test_auc=ce+.02, test_acc=.7, test_logloss=.3,
                reference_ce_auc=ce, reference_ce_kl_auc=ce+.03))
            for suffix, value in [('ce',ce),('ce_kl',ce+.03)]:
                reference.append(dict(**common, arm=prefix+'_'+suffix, test_auc=value if family.startswith('v1_') else value-(.04 if suffix=='ce' else .05)))
            if not family.startswith('v1_'):
                ls=control[-1]
                for suffix,value in [('ce',ce),('ce_kl',ce+.03)]:
                    control.append({**ls, 'objective':suffix, 'arm':family+'_'+suffix, 'test_auc':value, 'reference_ce_auc':np.nan, 'reference_ce_kl_auc':np.nan})
    return pd.DataFrame(control), pd.DataFrame(modern), pd.DataFrame(matched)


class SmoothingAnalysisTests(unittest.TestCase):
    def test_missing_control_grid_has_no_inference_or_paper_table(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            (root/'protocol.json').write_text(json.dumps(protocol()))
            report=analyze(root/'results.csv')
            self.assertEqual(report['status'],'pending')
            self.assertEqual(report['grid_audit']['missing_cells'],840)
            self.assertEqual(report['rows'],[])
            with self.assertRaises(ValueError): paper_text(report)
            with self.assertRaises(ValueError): paper_dataset_text(report)

    def test_uniform_rescoring_is_mandatory_and_corrects_only_v1(self):
        with tempfile.TemporaryDirectory() as temporary:
            self.assertFalse(audit_uniform_rescoring(Path(temporary),'id','hash',{},pd.DataFrame(),pd.DataFrame())['complete'])
        control,modern,matched=inputs()
        joined=pair_references(control,modern,matched,'matched-id','control-id')
        uniform=[]
        for row in joined[joined.family.str.startswith('v1_')].itertuples():
            for objective,column in [('ce','test_auc_ce'),('ce_kl','test_auc_ce_kl'),('confidence_matched_ls','test_auc')]:
                uniform.append({'dataset':row.dataset,'fold':row.fold,'seed':row.seed,'family':row.family,
                    'objective':objective,'runtime':'common','metric_convention':'raw_fp32',
                    'test_auc':getattr(row,column)+(.001 if objective=='confidence_matched_ls' else 0),
                    'test_acc':.7,'test_logloss':.3})
        corrected=corrected_primary_v1(joined,pd.DataFrame(uniform))
        v1=joined.family.str.startswith('v1_')
        np.testing.assert_allclose(corrected.loc[v1,'test_auc']-joined.loc[v1,'test_auc'],.001)
        np.testing.assert_array_equal(corrected.loc[~v1,'test_auc'],joined.loc[~v1,'test_auc'])
        np.testing.assert_array_equal(corrected.loc[v1,'harness_test_auc'],joined.loc[v1,'test_auc'])

    def test_v1_artifact_checks_are_mandatory_and_duplicates_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            result=v1_verification_audit(root,pd.DataFrame(),'pid','csvsha',{'sha256':'original'})
            self.assertFalse(result['complete'])
            directory=root/'v1_artifact_verification';directory.mkdir()
            (directory/'verification_protocol.json').write_text('{}')
            (directory/'completion.json').write_text('{}')
            duplicate={'dataset':DATASETS35[0], 'fold':0, 'seed':41, 'family':'v1_feature'}
            (directory/'checks.jsonl').write_text((json.dumps(duplicate)+'\n')*210)
            with self.assertRaises(ValueError):
                v1_verification_audit(root,pd.DataFrame(),'pid','csvsha',{'sha256':'original'})

    def test_wrong_recipe_or_cohort_is_rejected(self):
        validate_protocol(protocol())
        for key,value in [('steps',50),('expected_cells',419),('objective','CE only'),('families',FAMILIES[:3])]:
            p=protocol(); p[key]=value
            with self.assertRaises(ValueError): validate_protocol(p)

    def test_alpha_formula_and_finite_quality_are_checked(self):
        control,_,_=inputs()
        validate_control_values(control)
        for field,value in [('alpha',.1),('teacher_mean_correct_probability',np.nan),('test_auc',1.1)]:
            broken=control.copy();broken.loc[0,field]=value
            with self.assertRaises(ValueError):validate_control_values(broken)

    def test_pairs_keep_each_original_pool_and_reference_value(self):
        control,modern,matched=inputs()
        paired=pair_references(control,modern,matched,'matched-id','control-id')
        self.assertEqual(len(paired),420)
        for field,value in [('reference_ce_auc',.1),('n_train',1200),('baseline_protocol','other')]:
            broken=control.copy();broken.loc[0,field]=value
            with self.assertRaises(ValueError):pair_references(broken,modern,matched,'matched-id','control-id')

    def test_modern_comparisons_cannot_fall_back_to_old_optimized_results(self):
        control,modern,matched=inputs()
        broken=control[~((control.family=='tabdpt') & (control.objective=='ce'))]
        with self.assertRaises(ValueError):
            pair_references(broken,modern,matched,'matched-id','control-id')
        broken=control.copy()
        mask=(broken.family=='tabdpt') & (broken.objective=='confidence_matched_ls')
        broken.loc[mask,'reference_ce_auc']=broken.loc[mask,'historical_ce_auc']
        with self.assertRaises(ValueError):
            pair_references(broken,modern,matched,'matched-id','control-id')

    def test_each_family_is_analyzed_separately_over35_datasets(self):
        control,modern,matched=inputs()
        summaries=summarize(pair_references(control,modern,matched,'matched-id','control-id'))
        self.assertEqual(len(summaries),4)
        for i,row in enumerate(summaries):
            self.assertAlmostEqual(row['mean_smoothing_auc'],.571+.08*i)
            self.assertAlmostEqual(row['historical_optimized_drift']['ce'],0 if i<2 else 4.)
            self.assertEqual(row['n_seed_cells'],105)
            for key,value in [('kl_minus_smoothing',1.),('smoothing_minus_ce',2.)]:
                c=row['comparisons'][key]
                self.assertEqual(c['n_datasets'],35)
                self.assertAlmostEqual(c['mean_delta_points'],value)
                np.testing.assert_allclose(c['ci95_points'],[value,value],atol=1e-12)
        text=paper_text({'status':'complete','rows':summaries})
        self.assertIn('\\label{tab:teacher-control}',text)
        self.assertNotIn('\\subsection',text)
        self.assertIn('retains one aggregate OOF',text)
        paired=pair_references(control,modern,matched,'matched-id','control-id')
        native=[]
        for row in paired[paired.family.str.startswith('v1_')].itertuples():
            for objective,column in [('ce','test_auc_ce'),('ce_kl','test_auc_ce_kl'),('confidence_matched_ls','test_auc')]:
                value=getattr(row,column)
                native.append({'dataset':row.dataset,'fold':row.fold,'seed':row.seed,'family':row.family,
                    'objective':objective,'test_auc':value+(.002 if objective=='confidence_matched_ls' else 0),
                    'common_test_auc':value})
        native=pd.DataFrame(native)
        sensitivity=summarize_native_sensitivity(native,paired)
        self.assertTrue(sensitivity['all_four_interval_directions_unchanged'])
        self.assertAlmostEqual(sensitivity['max_absolute_mean_effect_difference_points'],.2)
        for row in sensitivity['rows']:
            self.assertAlmostEqual(row['comparisons']['kl_minus_smoothing']['native']['mean_delta_points'],.8)
            self.assertAlmostEqual(row['comparisons']['smoothing_minus_ce']['native']['mean_delta_points'],2.2)
        with self.assertRaises(ValueError):summarize_native_sensitivity(native.iloc[1:],paired)
        report={'status':'complete','rows':summaries,'native_sensitivity':sensitivity,
                'v1_artifact_verification':{'max_native_common_auc_absolute_difference':.002,
                    'max_full_test_native_probability_difference':.003,
                    'native_128_diagnostic_failures':0,'native_128_matched_diagnostic_failures':0,
                    'native_128_failure_details':[],'native_128_matched_failure_details':[]}}
        uniform=[]
        for row in native.itertuples():
            for runtime in ['common','native']:
                for convention in ['raw_fp32','modern_normalized']:
                    value=row.common_test_auc if runtime=='common' else row.test_auc
                    uniform.append({'dataset':row.dataset,'fold':row.fold,'seed':row.seed,'family':row.family,
                        'objective':row.objective,'runtime':runtime,'metric_convention':convention,
                        'test_auc':value+(.001 if convention=='modern_normalized' else 0),
                        'test_acc':.7,'test_logloss':.3})
        uniform=pd.DataFrame(uniform)
        report['uniform_scoring_sensitivity']=summarize_uniform_scoring(uniform)
        report['uniform_rescoring']={}
        self.assertTrue(report['uniform_scoring_sensitivity']['all_common_interval_directions_unchanged'])
        self.assertAlmostEqual(report['uniform_scoring_sensitivity']['max_absolute_mean_effect_difference_points'],0)
        dataset_text=paper_dataset_text(report)
        self.assertIn(r'\label{app:teacher-per-dataset}',dataset_text)
        self.assertEqual(dataset_text.count(' & +1.00 & +1.00 & +1.00 & +1.00'),36)
        summaries[0]['per_dataset'].pop(DATASETS35[0])
        with self.assertRaises(ValueError):
            paper_dataset_text(report)


if __name__ == '__main__':
    unittest.main()
