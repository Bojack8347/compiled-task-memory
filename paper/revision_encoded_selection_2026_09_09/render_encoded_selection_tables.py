#!/usr/bin/env python3
"""Render manuscript tables only from complete paired quality and cost summaries."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
ORDER = [('original', 'iid', 'Eight / IID'),
         ('original', 'classsorted', 'Eight / sorted'),
         ('natural', 'groupediid', 'Four / matched IID'),
         ('natural', 'grouped', 'Four / grouped')]
OBJECTIVES = ('encoded_selected', 'compiled_kl')
MODES = ('root512', 'full_union')
END = r' \\'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve(); analysis = run / 'analysis'
    quality = json.loads((analysis / 'quality_summary.json').read_text())
    cost = json.loads((analysis / 'cost_summary.json').read_text())
    audit = json.loads((run / 'independent_cpu_audit.json').read_text())
    assert quality['quality_cells'] == 2880
    assert cost['serving_completion']['passed']
    # The independent auditor controls the pass flag's precise envelope.
    assert audit.get('passed', audit.get('complete', audit.get('status') == 'passed'))
    means = {(r['cohort'], r['order'], r['state_key'], r['objective'], r['mode']): r for r in quality['means']}
    costs = {(r['cohort'], r['order'], r['state_key'], r['objective'], r['mode']): r for r in cost['rows']}
    effects = {(r['cohort'], r['order'], r['state_key'], r['mode']): r for r in quality['contrasts'] if r['comparison'] == 'compiled_minus_encoded'}
    def values(cohort, order, state, mode):
        prefix = (cohort, order, state)
        return ([means[prefix + (objective, mode)] for objective in OBJECTIVES],
                [costs[prefix + (objective, mode)] for objective in OBJECTIVES])
    def paired_ms(rows, field):
        return '/'.join(f"{row[field]*1000:.2f}" for row in rows)
    main_lines = [r'\begin{table}[t]', r'\centering\footnotesize\setlength{\tabcolsep}{3pt}',
        r'\caption{Frozen TabDPT: matched encoded selection (E) and compiled memory (C), after four arrivals. AUC averages three seeds within each of eight or four datasets; tensor/encoder bytes and raw-query latency are medians. Both retain zero raw feature rows, and share calibration, initialization labels, shard structure and serving code. Latency covers 1,000 raw queries; the union serves 2,048 slots. These are fresh paired fits.}',
        r'\label{tab:encoded-selection}',
        r'\begin{tabular}{@{}llrrrr@{}}\toprule',
        r'Cohort / order & Context & AUC E & AUC C & State (MB) & Latency E/C (ms)' + END,
        r'\midrule']
    for cohort, order, label in ORDER:
        for mode in MODES:
            mm, cc = values(cohort, order, 'arrival_3', mode)
            assert cc[0]['total_task_state_bytes'] == cc[1]['total_task_state_bytes']
            name = 'Root 512' if mode == 'root512' else 'Union 2,048'
            main_lines.append(f"{label if mode == 'root512' else ''} & {name} & {mm[0]['auc']:.4f} & {mm[1]['auc']:.4f} & {cc[0]['total_task_state_bytes']/1e6:.3f} & {paired_ms(cc, 'batch1000_seconds')}" + END)
    main_lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    (PAPER / 'encoded_selection_table.tex').write_text('\n'.join(main_lines) + '\n')

    lines = [r'\section{Matched encoded-selection deployment control}',
             r'\label{app:encoded-selection}',
        r'This follow-up reuses the original eight-task and four-task cohorts, partitions, seeds 41--43, held-out panels and the exact saved fixed calibration encoders. It fits 288 fresh compiled leaves and evaluates 2,880 held-out cells: 72 conditions, five states, two objectives, and three root prefixes plus full union. No original optimized leaf is reused. A separate calibration refit is a timing/checking reference only; it does not replace the serving encoder or enter update times.',
        r'\textbf{Matched retained information.} For each shard, the encoded control independently runs the fixed FP32 encoder on the full shard, uses the optimizer\textquotesingle s exact class-aware 512-row selection and fixed labels, and owns a compact copy of those vectors. The full encoding batch matches the optimizer initialization\textquotesingle s numerical shape; its entire cost is paid by the control. An observer verifies exact equality with the actual initialization used by the unchanged 100-step CE+KL nested optimizer, then releases the temporary pool. Encoded selection performs no teacher inference or optimization. Both objectives share root lineage, labels, leaf IDs, merge seeds, calibration and raw-query processing. Selection is per shard; it differs from the original globally reselected raw-row baseline.',
        r'\textbf{Representation and removal.} Root serving retains all leaves and a separate 512-slot cached root, even at smaller prediction prefixes. Union serving owns one contiguous array of all surviving leaf slots, their labels and scalar shard offsets, without a duplicate root. Removing batch-0 either rebuilds the root or allocates compact surviving union arrays; survivor values remain unchanged. Both representations retain fitted calibration and derived vectors, and satisfy the same no-raw-feature-frame contract. This does not establish privacy, individual-row unlearning or retraining equivalence.',
        r'\textbf{Analysis.} Table~\ref{tab:encoded-selection-endpoints} reports every primary optimization contrast, including removal. Seeds are averaged within datasets before paired inference. The eight-task cohort uses 10,000 dataset-bootstrap resamples with seed 2027; the four-task cohort enumerates all $4^4$ equally weighted bootstrap samples. Intervals are unadjusted 95\% percentile intervals. Earlier arrivals and prefixes are secondary; their full cells and dataset effects are retained in the numerical ledger.',
        r'\begin{table}[ht]', r'\centering\scriptsize\setlength{\tabcolsep}{3pt}',
        r'\caption{Compiled minus encoded selection at the two primary endpoint states. AUC means and effects use datasets as units after averaging three seeds. Union context is 2,048 slots at the fourth arrival and 1,536 after removal. Wins count positive dataset-mean effects.}',
        r'\label{tab:encoded-selection-endpoints}',
        r'\begin{tabular}{@{}lllrrrr@{}}\toprule',
        r'Cohort / order & State & Context & Encoded & Compiled & Difference (points, 95\% CI) & Wins' + END,
        r'\midrule']
    for cohort, order, label in ORDER:
        for state in ('arrival_3', 'delete_batch0'):
            for mode in MODES:
                mm, _ = values(cohort, order, state, mode)
                effect = effects[cohort, order, state, mode]
                context = 'Root512' if mode == 'root512' else 'Union'
                state_name = 'Arrival4' if state == 'arrival_3' else 'Removal'
                lines.append(fr"{label} & {state_name} & {context} & {mm[0]['auc']:.4f} & {mm[1]['auc']:.4f} & ${effect['mean_pp']:+.2f}\ [{effect['ci_low_pp']:+.2f},{effect['ci_high_pp']:+.2f}]$ & {effect['wins']}/{effect['n_datasets']}" + END)
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}',
        r'\begin{figure}[ht]', r'\centering\includegraphics[width=0.95\linewidth]{figures/encoded_optimization_trajectory.pdf}',
        r'\caption{Compiled minus encoded-selection AUC through all four arrivals and first-shard removal. Lines use dataset means after seed averaging; shaded bands are paired 95\% dataset-bootstrap intervals. Root and union have identical 512-slot context at the first arrival. The union thereafter preserves every live leaf.}',
        r'\label{fig:encoded-trajectory}', r'\end{figure}',
        r'\textbf{Cost measurement.} Preparation is a single synchronized standalone pass for each leaf plus root rebuild or operational union allocation. The initial control pays for full-shard encoding, selection and its compact copy, independently of compilation. Serving/removal uses a separate process loading only saved artifacts, the pinned shared checkpoint and separate held-out raw-query fixtures, with two warmups and five synchronized repeats and rotating arm order. Ten CPU threads and the unchanged BF16 transformer path run on the GB10 without competing benchmark work. Table~\ref{tab:encoded-selection-cost} reports medians over condition-level medians for serving/removal; preparation remains single-pass. Backbone loading, durable commits and inference workspace are outside retained state and warm timings. Logical state counts context tensors, labels and the serialized fitted encoder; scalar structure metadata is included in the separately recorded serialized artifact sizes. Individual timing samples, full leaf stage costs, and calibration-reference costs are retained in the ledger.',
        r'\begin{table}[ht]', r'\centering\scriptsize\setlength{\tabcolsep}{3pt}',
        r'\caption{Paired costs, encoded/compiled. Ready time includes standalone leaf construction plus the indicated representation\textquotesingle s assembly at the fourth arrival. Removal is measured from that fourth-arrival state. State is the same for both objectives within a representation; raw feature-frame bytes are zero. All times are milliseconds.}',
        r'\label{tab:encoded-selection-cost}',
        r'\begin{tabular}{@{}llrrrrr@{}}\toprule',
        r'Cohort / order & Context & State (MB) & Arrival ready E/C & Remove E/C & Batch1 E/C & Batch1,000 E/C' + END,
        r'\midrule']
    for cohort, order, label in ORDER:
        for mode in MODES:
            _, cc = values(cohort, order, 'arrival_3', mode)
            lines.append(f"{label} & {'Root512' if mode == 'root512' else 'Union'} & {cc[0]['total_task_state_bytes']/1e6:.3f} & {paired_ms(cc, 'update_seconds')} & {paired_ms(cc, 'repeated_removal_seconds')} & {paired_ms(cc, 'batch1_seconds')} & {paired_ms(cc, 'batch1000_seconds')}" + END)
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}',
        r'\textbf{Artifact verification.} Independent CPU checks reconstruct every partition, initialization identity, retained tensor/label array, root lineage, union offset, and surviving-leaf state. Tensor storage is compact, owning and allowlisted; benchmark fixtures are separate from serving artifacts. Saved test and prequential predictions are independently rescored. A fresh process verifies all 2,880 state/prefix probes and 576 removal/reconstruction probes; numerical errors are recorded rather than inferred from training seeds. The supplementary report contains the exact pass counts and maximum errors.',
        r'\textbf{Provenance.} The experiment is implemented in \nolinkurl{benchmark_encoded_selection_revision.py} and \nolinkurl{encoded_selection_revision.py}, with the unchanged deployment optimizer/root and operational union implementation. The new protocol, source snapshots, checkpoint identity, preparation arrays, per-leaf initializations, per-state artifacts, raw predictions and ledgers are under \nolinkurl{results/review_revision/encoded_selection/primary/}. The CPU auditor, independent serving pass, statistical analysis and table renderer are under \nolinkurl{paper/revision_encoded_selection_2026_09_09/}. Separate three-step smoke runs are excluded from every reported quality mean.',
        r'\begin{table}[ht]', r'\centering\scriptsize\setlength{\tabcolsep}{3pt}',
        r'\caption{Per-dataset compiled-minus-encoded AUC differences in points, averaging three seeds. Endpoint effects are shown for both matched representations.}',
        r'\label{tab:encoded-selection-per-dataset}',
        r'\begin{tabular}{@{}llrrrr@{}}\toprule',
        r'Dataset & Order & Arrival root & Arrival union & Removed root & Removed union' + END,
        r'\midrule']
    units = pd.read_csv(analysis / 'dataset_means.csv', float_precision='round_trip')
    aliases = {'Amazon_employee_access': 'Amazon employee access',
               'Bank_Customer_Churn': 'Bank Customer Churn', 'E-CommereShippingData': 'E-CommereShippingData',
               'HR_Analytics_Job_Change_of_Data_Scientis': 'HR Analytics',
               'online_shoppers_intention': 'Online shopping',
               'students_dropout_and_academic_success': 'Students dropout'}
    for cohort, order, label in ORDER:
        group = units[(units['cohort'] == cohort) & (units['order'] == order)]
        for dataset in sorted(group['dataset'].unique()):
            vals = [effects[cohort, order, state, mode]['dataset_differences_pp'][dataset]
                    for state in ('arrival_3', 'delete_batch0') for mode in MODES]
            name = aliases.get(dataset, dataset).replace('_', r'\_')
            lines.append(name + ' & ' + {'iid': 'IID', 'classsorted': 'Sorted', 'groupediid': 'Matched IID', 'grouped': 'Grouped'}[order]
                         + ' & ' + ' & '.join(f'${v:+.2f}$' for v in vals) + END)
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    (PAPER / 'encoded_selection_details.tex').write_text('\n'.join(lines).replace('\n\\textbf', '\n\n\\textbf') + '\n')
    shutil.copy2(analysis / 'optimization_trajectory.pdf', PAPER / 'figures/encoded_optimization_trajectory.pdf')
    print('Rendered encoded_selection_table.tex and encoded_selection_details.tex from complete audited results.')


if __name__ == '__main__':
    main()
