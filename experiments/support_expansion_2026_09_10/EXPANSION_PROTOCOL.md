# Fixed-protocol expansion of the training-support intervention

Declared on 10 September 2026 before training the additional intervention conditions. This is a breadth extension on the already evaluated 35-task quality benchmark, not a new untouched-task confirmation. The original eight-task intervention and separate six-task prospective replication remain immutable. The latter's prespecified tests are not replaced or pooled with this expansion.

## Universe and outcome-independent eligibility

Audit every dataset in the fixed 35-task benchmark using official fold-0 membership, the existing 16,000-training-row cap and original factorized labels. Reproduce the deployment partition exactly: 512 stratified calibration rows with split seed 2027, excluded from every shard; class-sorted arrival with source-seed random jitter; four equally sized shards; the original stratified 2,000-test-row cap. Fit preprocessing and normalization only on the calibration partition, using the pinned TabDPT 128-feature interface. Do not reuse the static quality benchmark's full-training-pool fitted preprocessing.

The original deployment cohort selected tasks with at least 4,000 capped training rows; this breadth extension instead includes every benchmark task that supports the same four-shard/512-slot intervention. Require binary labels, an all-class-0 first shard, 512 distinct first-shard initialization members, and sufficient non-initializer outgoing rows and class-1 donors for positive, distinct nested 1% and 5% swap counts. Require eligibility for all three source seeds (41, 42, 43); do not reseed, relabel, shrink the slot budget, resample a favorable partition, or replace a task after examining results. Record every exclusion and its structural reason. The metadata audit identifies 20 eligible tasks (the original eight plus 12 additions), seven multiclass exclusions, and eight binary exclusions with insufficient rows. Two eligible additions, churn (3,333 training rows) and polish_companies_bankruptcy (3,940), fall below the historical cohort selection cutoff but support the unchanged training protocol. The final eligibility ledger and every numeric fixture are sealed before GPU training. Previously completed original-eight conditions are reused for compatible aggregate summaries; run all additional eligible tasks.

## Four fixed arms per condition

1. `original`: a fresh 100-step first-shard fit with its ordinary 512-slot initializer.
2. `enrich01_sameinit`: nested 1% training support enrichment, preserving every original initializer token and label.
3. `enrich05_sameinit`: nested 5% enrichment with that same original initializer.
4. `enrich05_newinit`: the same 5% enriched pool and teacher, with class-aware 512-slot initialization and its own measured encoded baseline.

Swaps use the original seed rule `10000 * source_seed + 23001`, exclude every first-shard initializer member, and exchange whole feature/label/source-position records with class-1 donors in later training shards. Preserve all four shard sizes and the full training-pool multiset. Actual integer counts are capped by available outgoing/donor rows and recorded. These are offline counterfactual interventions on feature, label and teacher support jointly; they are not an online arrival policy or a claim of an isolated label effect.

Reuse the immutable `benchmark_mechanism_confirmation.fit` optimizer and `benchmark_failure_mechanism.teacher_for`/`schedule` helpers: pinned frozen TabDPT, two-half local OOF teacher, CE + KL with equal weights, Adam learning rate .03, 100-step cosine decay to .0015, gradient clipping at 1, positional query minibatches of up to 512 sampled with replacement, and uniform prefixes 128/256/512. All arms use compile seed `10000 * source_seed`; paired 5% arms share the exact teacher, pool and draws. There is no hyperparameter search or outcome-based arm selection.

Save checkpoints 0, 25 and 100, complete held-out log probabilities, fixed positional local probes of up to 512 training rows, teacher probabilities/folds, initial/final tokens and labels, source identities, query/prefix schedules, losses and elapsed timings. Local probes are in-sample diagnostics and can change row content after swaps; keep them separate from the original eight-task full-local panels. Checkpoint 25 is an observation on the fixed 100-step schedule, not a selected shorter fit.

## Analysis declared before execution

The main score is binary AUC ranked by float64 log odds from saved log probabilities. Also report probability-based AUC, direct NLL and class-conditional NLL. At each checkpoint report every arm; prioritize final effects at 100 steps:

- 1% and 5% shared-initializer final AUC minus the fresh original final AUC (support intervention effects).
- Each arm's final AUC minus its own encoded step-0 baseline (optimization gains).
- Class-aware versus shared 5% encoded baselines, final performance, and optimization gains separately.

Average the three paired seeds within each dataset first, then weight tasks equally and compute 10,000 dataset-bootstrap percentile intervals with seed 2027. These are unadjusted descriptive intervals; report all task effects and positive/zero/negative counts. Do not treat seeds, test examples, arms or checkpoints as independent datasets. Report original eight and added tasks separately, and their compatible pooled benchmark subset with the original-eight reuse disclosed. Also report a fixed sensitivity summary for the 18 tasks meeting the historical 4,000-row cohort cutoff, excluding churn and polish_companies_bankruptcy regardless of their outcomes, and leave-one-task-out mean ranges for the central 5% support effect and class-aware optimization gain. Keep the six prospective tasks and their already declared sign/Holm decisions separate. Do not use a larger support cohort to claim validation of the peer-context effect, which is not rerun here.

## Integrity and execution

CPU preparation uses source-bound official data and produces plain numeric NPZ/JSON; no model or CUDA is loaded. Seal source code, raw data/split provenance, protocol, checkpoint identity and fixtures. An independent CPU preparation audit reconstructs the eligibility, selections and swaps before production. A separate smoke run uses the alphabetically first added task at source seed 41, three steps and checkpoints 0/1/3. Smoke predictions cannot change the cohort or recipe; correct implementation errors before the production seal and retain provenance.

The GPU runner requires a passed preparation audit. All four arms must complete for every declared condition; every failure is retained and reported without substitution. Require exact original-initializer preservation and step-0 prediction equality across shared-initializer arms, exact 5% teacher/pool equality, paired schedules, unchanged frozen parameters/fixed labels, and exactly zero final artifact-reconstruction log-probability error. Resume only source-bound completed conditions. Independently recompute metrics and task-level summaries from saved predictions before changing the paper. Existing results and source files remain unchanged.
