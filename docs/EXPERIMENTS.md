# Paper-to-code and evidence map

This map connects each experiment to its implementation and released numerical evidence.

All result paths below are relative to `results/review_revision/`. The package includes numerical ledgers and compact protocols/reports; large binary execution artifacts are excluded. Campaign-specific code now lives in `experiments/`; original path identities are recorded in `release_provenance.json`.

| Evidence | Entry points | Released numerical records |
| --- | --- | --- |
| Teacher: modern quality | `benchmark_clean_revision.py`, `analyze_review_revision.py` | `clean_models_raw.csv`, `clean_trees_raw.csv` |
| Teacher: matched TabPFN v1 | `benchmark_matched_context_revision.py`, `tunetables_matched_runtime.py` | `matched_context/da511c696d054bb4/results.csv` |
| Teacher: independently selected CE/teacher recipes | `benchmark_recipe_sweep_revision.py`, `analyze_recipe_sweep_revision.py` | `recipe_sweep/49781e07e6aa1028/results_shard*.csv` |
| Teacher: confidence-matched smoothing | `benchmark_label_smoothing_revision.py`, `benchmark_smoothing_schedule_revision.py`, corresponding analyses | `label_smoothing/`, `teacher_control_analysis/`, `smoothing_schedule/815bc0dfe2a7989b/` |
| Deployment: matched encoded selection | `benchmark_encoded_selection_revision.py`, `experiments/revision_encoded_selection_2026_09_09/` | `encoded_selection/primary/results.csv`, `analysis/`, `serving/timing_raw.csv` |
| Deployment: original operational references | `benchmark_deployment_revision.py`, `analyze_deployment_revision.py` | `deployment_combined/`, `deployment_natural_groups/`, `deployment_large_table/` |
| Deployment: root versus full union | `benchmark_merge_diagnostic_revision.py`, `analyze_merge_diagnostic_revision.py`, `experiments/revision_2026_09_08_comments/` | `merge_diagnostic/` and the saved serving reports |
| Deployment: failed learned-composition pilots | `benchmark_learned_merge_revision.py`, `benchmark_composition_leaf_revision.py`, corresponding analyses | `learned_merge_pilot/` and independent statistical audits |
| Coverage: objective/rate controls and substitutions | `benchmark_failure_mechanism.py`, `experiments/failure_mechanism_2026_09_09/` | `failure_mechanism/primary/`, `failure_mechanism/interactions/primary/` |
| Coverage: original support intervention | `experiments/failure_mechanism_2026_09_09/coverage_intervention.py` | `failure_mechanism/coverage_intervention/primary/` |
| Coverage: twenty-task support expansion | `experiments/support_expansion_2026_09_10/prepare_expansion.py`, `run_expansion.py`, `audit_expansion.py` | `support_expansion/primary/independent_analysis/` |
| Coverage: prospective six-task replication | `experiments/revision_mechanism_2026_09_09/prepare_confirmation.py`, `benchmark_mechanism_confirmation.py`, `analyze_confirmation.py` | `mechanism_confirmation/primary/paper_analysis/`, `independent_analysis/` |
| Coverage: regression support | `experiments/regression_support_2026_09_10/prepare_regression.py`, `run_primary.py`, `audit_primary.py`, `analyze_primary.py` | `regression_support/analysis/` |

Binary coverage eligibility and exclusions are documented in `experiments/support_expansion_2026_09_10/DATASET_ELIGIBILITY.md`. Regression feasibility is in `experiments/regression_support_2026_09_10/DATASET_FEASIBILITY.md`, and prospective selection/decision rules are in `experiments/revision_mechanism_2026_09_09/CONFIRMATION_PROTOCOL.md`. Their numerical outcomes remain in the corresponding result directories.
