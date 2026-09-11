"""Render the new appendix only after complete, independently audited results."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def signed(value):
    # A fixed formatting rule avoids concealing a nonzero endpoint at two decimals.
    if 0 < abs(value) < .005:
        return f'{value:+.4f}' if abs(value) >= .00005 else f'{value:+.2e}'
    return f'{value:+.2f}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    report = json.loads((run/'analysis/analysis.json').read_text())
    independent = json.loads(Path(__file__).with_name('smoothing_independent_audit.json').read_text())
    completion = json.loads((run/'analysis/completion_audit.json').read_text())
    assert completion['protocol_id'] == run.name
    assert completion['control_results_sha256'] == hashlib.sha256((run/'results.csv').read_bytes()).hexdigest()
    assert completion['analysis_artifacts']['analysis/analysis.json'] == hashlib.sha256((run/'analysis/analysis.json').read_bytes()).hexdigest()
    assert report['n_datasets'] == 35 and report['audit']['control_rows'] == 1575
    assert independent['passed'] and independent['protocol_id'] == report['protocol_id'] == run.name
    assert independent['results_sha256'] == hashlib.sha256((run/'results.csv').read_bytes()).hexdigest()
    mapping = {'teacher_minus_ls': 'KL_minus_LS', 'ls_minus_ce': 'LS_minus_CE', 'teacher_minus_ce': 'KL_minus_CE'}
    for mode, contrasts in report['contrasts'].items():
        for name, values in contrasts.items():
            other = independent['contrasts'][mode+'_'+mapping[name]]
            np.testing.assert_allclose(values['mean_delta_points'], other['mean_auc_points'], atol=1e-12, rtol=0)
            np.testing.assert_allclose(values['ci95_points'], other['ci95_auc_points'], atol=1e-12, rtol=0)
            assert round(values['dataset_win_fraction']*35) == other['dataset_wins']
    for mode in ['shared', 'validation_selected']:
        for name, other in [('ce', 'CE'), ('ce_kl', 'KL'), ('confidence_matched_ls', 'LS')]:
            np.testing.assert_allclose(report['mean_test_auc'][mode][name], independent['mean_test_auc'][mode][other], atol=1e-12, rtol=0)

    lines = [r'\subsection{Confidence-matched smoothing after schedule selection}',
             r'\label{app:smoothing-schedule}', '',
             r'The preceding sweep compares CE and CE+KL. This extension tests the teacher-minus-smoothing contrast directly in \emph{TabPFN v1 embedding space}, using the same 35 fold-0 tasks, seeds 41--43, $K=512$, checkpoint, 85/15 partition, preprocessing, cached OOF teacher, initialization and minibatch stream. It adds 1,575 LS fits: steps 25/50/100/200/400 crossed with learning rates 0.01/0.03/0.1 for all 105 dataset--seed cells. The matched CE and CE+KL references contribute 3,150 existing embedding fits; none is selected or rerun according to the new test outcomes.', '',
             r'\textbf{Selection and scoring.} The LS coefficient remains the training-only OOF confidence aggregate in Eq.~\ref{eq:smoothing}. Every objective separately selects the recipe with highest validation AUC; ties choose the lower learning rate, then fewer steps. Test labels never select a recipe. Scoring passes raw FP32 probabilities from the common runtime at temperature 0.8, matching the original sweep and the primary uniformly rescored TabPFN v1 smoothing comparison. Paired differences average the three seeds within a dataset before 10,000 dataset-bootstrap resamples (seed 2027).', '',
             r'\begin{table}[h]', r'\centering\small',
             r'\caption{TabPFN v1 embedding contrasts before and after independent schedule selection. AUC points; paired 95\% dataset-bootstrap intervals. LS is confidence-matched uniform smoothing.}',
             r'\label{tab:smoothing-schedule}',
             r'\begin{tabular}{@{}llrrr@{}}\toprule',
             r'Comparison & Schedule & Mean & 95\% CI & Wins \\\midrule']
    titles = {'teacher_minus_ls': r'CE+KL $-$ LS', 'ls_minus_ce': r'LS $-$ CE', 'teacher_minus_ce': r'CE+KL $-$ CE'}
    for name in ['teacher_minus_ls', 'ls_minus_ce', 'teacher_minus_ce']:
        for mode, label in [('shared', '100 steps, lr 0.03'), ('validation_selected', 'Each selected')]:
            row = report['contrasts'][mode][name]
            lo, hi = row['ci95_points']
            wins = round(row['dataset_win_fraction']*35)
            lines.append(f"{titles[name]} & {label} & ${signed(row['mean_delta_points'])}$ & "
                         f"$[{signed(lo)},{signed(hi)}]$ & {wins}/35 " + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '',
              r'\begin{table}[h]', r'\centering\small',
              r'\caption{Mean test AUC over the same 35 datasets. Selected recipes use validation scores only.}',
              r'\label{tab:smoothing-schedule-means}', r'\begin{tabular}{@{}lrr@{}}\toprule',
              r'Objective & Shared recipe & Validation-selected \\\midrule']
    for objective, title in [('ce', 'CE'), ('ce_kl', 'CE+KL'), ('confidence_matched_ls', 'LS')]:
        lines.append(f"{title} & {report['mean_test_auc']['shared'][objective]:.4f} & "
                     f"{report['mean_test_auc']['validation_selected'][objective]:.4f} " + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    row = report['contrasts']['validation_selected']['teacher_minus_ls']
    lower, upper = row['ci95_points']
    if lower > 0:
        interpretation = 'The teacher advantage over this confidence-matched LS control remains positive after both objectives select their own schedules.'
    elif upper < 0:
        interpretation = 'The selected LS control outperforms the selected teacher objective in this comparison; the shared-schedule teacher advantage does not survive this control.'
    else:
        interpretation = 'The teacher-minus-LS interval includes zero after separate schedule selection. This does not establish either a remaining teacher advantage or equivalence.'
    continuity = report['uniform_v1_continuity']['by_objective']['confidence_matched_ls']
    continuity_text = (r'\textbf{Continuity with the primary control.} The shared teacher-minus-LS contrast rounds to 2.43 points both here and in the earlier uniformly rescored TabPFN v1 comparison. Across the 105 LS dataset--seed cells, the maximum absolute AUC drift is '
                       + f"{100*continuity['max_abs_auc_difference']:.5f}" + ' points and the mean drift is '
                       + f"{continuity['mean_auc_difference_points']:+.5f}" + ' points. Numerical continuity does not imply bitwise optimizer replay.')
    lines += [r'\textbf{Interpretation and scope.} '+interpretation+
              ' This tests steps and learning rate for one embedding interface. It does not sweep feature-space LS, the modern backbones, the confidence-matching rule or the slot budget. For binary tasks, teacher targets remain algebraically equivalent to example-specific smoothing; the comparison does not establish a unique teacher mechanism.', '',
              r'\textbf{Verification.} All 1,575 expected fits are present once with finite validation/test metrics. Source, checkpoint, split, preprocessing, teacher and initialization identities are recorded; original ledgers remain unchanged. Independent checks recompute the smoothing coefficients from the original teacher and training labels, all 9,450 validation/test metrics from 3,150 saved prediction sets, validation-based selections and the dataset-bootstrap contrasts. Preliminary binary and multiclass checks verify the gradient identity and reproduce four original CE/CE+KL recipe metrics to numerical precision. The experiment uses the unchanged optimizer loop; the explicit alternative objective is numerically close rather than bitwise identical after Adam.', '',
              continuity_text, '',
              r'\textbf{Artifacts.} Entry points are \nolinkurl{benchmark_smoothing_schedule_revision.py} and \nolinkurl{analyze_smoothing_schedule_revision.py}. The protocol, raw ledger, predictions, selection counts and per-dataset contrasts are under \nolinkurl{results/review_revision/smoothing_schedule/'+run.name+r'}. The independent audit is \nolinkurl{paper/revision_2026_09_08_comments/smoothing_independent_audit.json}.']
    target = ROOT/'paper/smoothing_schedule_results.tex'
    target.write_text('\n'.join(lines)+'\n')
    print(target)
    print('Selected teacher-minus-LS:', row['mean_delta_points'], row['ci95_points'])


if __name__ == '__main__':
    main()
