# Fixed eight-task regression target-support experiment

Declared after the technical preflight and before any 100-step regression fit. This is a locked extension on benchmark-seen tasks, not an untouched-task prospective confirmation. Run all eight eligible tasks and all seeds 41/42/43, with four arms each: 96 fits. No task, dose, initializer, precision or objective may be selected using primary performance. Three-step diamonds smoke results do not change the cohort or recipe.

## Data, precision and arms

Use exactly the separately audited fixtures described by PREFLIGHT_PROTOCOL.md: official fold 0; train cap 16,000; 512 calibration rows excluded from four target-sorted shards; a fixed uniform 2,000-test-row panel; 512 distinct initializer slots; nested 1% and 5% whole-record swaps protecting the original initializer; strict higher-target donors balanced across later source quartiles; a stronger initializer that represents local rank deciles and donor provenance. All original source rows, target values, identities and partition rules are preserved. Keep every eligible task, including wine_quality, which has an ordinal-valued regression target. Original numeric float64 targets are used for target moments and evaluation; standardized context labels are fixed float32 scalars.

The pinned TabDPT 1.2.0 checkpoint, fitted calibration feature transform and calibration target mean/sample-SD-plus-1e-6 are common across paired arms. Regression executes in FP32 with TF32 disabled, the math attention backend, strict deterministic algorithms, and CUBLAS_WORKSPACE_CONFIG=:4096:8 because BF16 failed the predeclared distribution-equivalence tolerance before any optimization. Native FP32 and token forward, plus the public wrapper, matched exactly in the checked cases. Preserve the failed BF16 evidence and disclose this precision difference from the classification intervention. Never refit target scale per arm, teacher half, prefix or test panel.

Run original, enrich01_sameinit, enrich05_sameinit and enrich05_quantileinit. The first three share exact initializer tokens and scalar labels. The two 5% arms share the complete altered pool and two-half OOF teacher. All paired arms share positional query draws and prefix choices. This intervenes jointly on features, target values and local teacher support; it does not isolate a label-only effect or implement an online arrival policy.

## Training and saved evidence

Fix equal native bin-CE + local OOF-teacher KL, Adam learning rate .03, 100 steps, cosine decay to .0015, gradient clipping 1, positional 512-query samples with replacement, and uniform nested 128/256/512 prefixes. The compile seed is source_seed*10000. Teacher half permutation uses compile_seed+1234. Evaluate steps 0/25/100, with step 100 primary. Checkpoint 25 is an observation on the 100-step schedule, not a selected shorter fit. No tuning or temperature scaling.

The generalized fitter must reproduce all arrays from the four-arm three-step smoke exactly before production. Save initial/final tokens and labels, all teacher distributions and half assignments, paired draws, loss histories, test/local-probe distributions at every declared checkpoint, and FP32 student distributions for every training step. Save the latter as a separate uncompressed numeric NPY trace (approximately 400 MiB per fit) to permit independent loss recomputation without compression overhead. Allocate approximately 50 GiB for the full campaign including checkpoint/teacher arrays; check available space before launch. Model loading and offline test evaluation are not deployment latency measurements.

Require finite probabilities/losses/gradients, unchanged frozen state and scalar labels, exact shared initial predictions, exact paired 5% teachers/schedules, and zero saved-artifact prediction replay error. Source-bind all inputs and code, snapshot the sources, and resume only fully completed conditions whose checksums match. Retain and disclose every failure; do not substitute a dataset or seed. Independently reconstruct all metrics and all 9,600 CE/KL loss pairs from saved FP32 arrays before changing paper claims.

## Declared analysis

Average paired seed effects within each dataset first, then weight all eight datasets equally. Primary contrasts in raw R² units are:

1. The 5% shared-initializer final R² minus the original final R² (support effect).
2. The stronger 5% initializer's final R² minus its own encoded step-0 R² (optimization beyond stronger initialization).

Report the two-sided 95% percentile intervals from 10,000 dataset bootstrap resamples, NumPy default_rng seed 2027. These intervals are descriptive and unadjusted. For each primary contrast, also perform a one-sided exact task sign test against probability .5 of a positive task effect, excluding exact-zero task effects. Apply Holm correction across these two tests at .05. The sign tests address task-sign tendency, not the mean-effect null; do not equate them with the bootstrap intervals. Report all task effects, task/seed win counts, medians and leave-one-task-out means. Eight tasks, not 24 seeds or test rows, are the cross-task statistical units.

Report every arm's final score and gain over its own encoded baseline, the 1% support effect, the stronger initializer's step-0 advantage and final difference relative to shared initialization. Secondary metrics are MAE divided by fixed calibration target scale, raw MAE/RMSE and clipped-bin NLL. R² and test-standardized RMSE are not independent confirmations. Count targets outside the native bin range; compute point errors against unclipped test values. Report the full eight-task analysis and a predeclared seven-task sensitivity excluding wine_quality because its training target has only seven unique values. This exclusion is based on metadata, not performance. Keep classification and regression metric aggregations separate.

A favorable result supports a controlled target-range intervention on this cohort. It cannot establish ordinary thirteen-task regression quality, general unseen-task performance or successful merging of four learned leaves. Historical regression scores remain excluded; the six-task prospective classification results retain their original interpretation. Any manuscript update must retain these limits and report failures of the two declared primary tests.
