# Controlled first-shard class-support intervention

Declared before GPU results from this intervention, after the prior exploratory coalition and target/prefix/rate experiments. The missing-class gate did not establish a general deployment remedy. This follow-up asks whether changing the training/teacher support of the first single-class shard changes its optimization behavior, while holding its initialization fixed. It is an exploratory intervention on the eight already inspected tasks, not independent confirmation.

## Fixed grid and four arms

Use all 24 original class-sorted conditions: eight tasks and source seeds 41, 42, 43. Every original first shard contains only class 0. For each condition run four fresh 100-step fits:

1. `original`: unchanged first shard and exact original 512-slot initializer, replaying the original CE+KL nested recipe.
2. `enrich01_sameinit`: replace approximately 1% of first-shard class-0 training queries with class-1 rows from the other three shards, preserving the exact original initializer and its class-0 labels.
3. `enrich05_sameinit`: approximately 5% replacement using a superset of the 1% swaps, preserving the same exact original initializer and labels.
4. `enrich05_newinit`: the identical 5% enriched shard, with the usual class-aware 512-slot initializer and its own encoded-selection baseline at step 0.

This is 96 fresh fits. The unchanged arm measures replay behavior in the same run; it is not replaced with a favorable historical realization. There is no hyperparameter or arm selection from test outcomes.

## Deterministic training-only swaps

Let compile seed be `source_seed * 10000`, and use NumPy `default_rng(compile_seed + 23001)` to permute (i) eligible class-0 positions in the first shard and (ii) class-1 donor positions pooled from the other three shards. Eligible first-shard positions exclude every original initializer index. For target fraction `f`, use `desired = max(1, int(round(f * n_first)))` and `q = min(desired, eligible_class0_count, available_class1_count)`. Use the first `q` members of the same two permutations for each fraction. Record the actual integer count, fraction, donor identities and source class counts. Require positive counts, `q05 > q01`, and exact nesting for this cohort.

Each swap exchanges entire normalized-feature/label/source-position records between the first shard and its donor shard. It preserves all four shard sizes, the total training-pool multiset, first-shard row order outside the replaced positions, and every original initialization row and index. CPU preparation verifies those invariants explicitly. Calibration and test positions are never swap candidates. The exact fixed calibration map is reused without fitting. The enriched first shard retains its original batch shape during FP32 encoding, and GPU execution must verify that encoded values at all original initializer positions equal the saved original tokens exactly.

This is an offline counterfactual partition intervention. It assumes access to later training shards to construct the comparison, so it is **not a deployable arrival policy**, a prediction-time operation, or a claim about chronology. Swapping class membership also changes feature support; it identifies the effect of this class-enrichment intervention, not an abstract class-label effect divorced from covariates.

## Training, observations and integrity

Reuse the pinned TabDPT runtime and the immutable helper functions `teacher_for`, `schedule`, `metrics` and `geom` in `benchmark_failure_mechanism.py`; do not edit that file. Generate the two-fold local teacher separately for each first-shard variant, using the same positional partition seed. Use CE + KL with equal weights, Adam, learning rate .03, 100-step cosine decay to .0015, gradient clipping at 1, and uniformly sampled nested prefixes 128/256/512. Every arm uses the same positional minibatch and prefix draws from the original compile seed. The two 5% arms have exactly the same training pool, teacher and draws; only the slot initialization and fixed labels differ.

At steps 0, 25 and 100, save all original held-out test log probabilities and all first-shard training log probabilities. These training observations are in-sample diagnostics, not validation. Save the complete local-teacher log probabilities and class-conditional summaries, mixed CE/KL target statistics, all training draws, original/enriched positions, initial token/label arrays, final tokens/labels, optimization loss history and frozen-parameter checks. The teacher is fixed across steps; its statistics are recorded alongside each checkpoint for clarity. At the final step, reconstruct from the saved numeric arrays and require exactly zero test-log-probability difference. The model remains frozen and each arm's slot labels remain fixed during optimization.

The first three step-0 encoded baselines must be exactly equal to the historical original encoded prediction, and the shared 5% and new-initializer 5% teachers must agree exactly. The new-initializer 5% arm has its own observed step-0 baseline; an improvement present before optimization cannot be credited to compilation. BF16 training replay need not be bitwise identical, so report the fresh-original minus historical-original difference along with intervention effects.

## Interpretation and reporting

Report every arm and checkpoint. Primary comparisons at step 100 are 1% and 5% shared-initializer compiled predictions versus fresh original, and each arm's optimization gain over its own step-0 encoded baseline. Compare the two 5% arms both in final quality and in optimization gain; their initializer contrast changes both initial token selection and context-label coverage, deliberately exposing that alternative mechanism. Summarize test AUC, stable log-odds AUC, log loss, class-conditional NLL, confidence and positive probabilities, together with the corresponding in-sample diagnostics and teacher statistics.

Average three seeds within each dataset before computing paired differences and 10,000 dataset-bootstrap draws with seed 2027. Intervals are unadjusted exploratory intervals. This design can test whether support enrichment helps or worsens the observed first-leaf failure. It does not by itself identify a deployment remedy, explain all natural-group losses, establish composition equivalence, or validate a general mechanism on untouched tasks.

## Execution

`coverage_intervention.py prepare` runs CPU-only preparation and seals input/source hashes before GPU results. `fit --smoke` uses a separate output directory, the first APSFailure seed-41 condition, and three steps with observations at 0, 1 and 3. `fit` runs the complete locked 96-fit grid. GPU execution must be coordinated by the root agent after review; preparation does not load a model or call CUDA.
