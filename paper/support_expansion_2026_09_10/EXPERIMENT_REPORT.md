# Training-support intervention expanded from eight to twenty benchmark tasks

The completed expansion supports the original training-support finding on twelve additional datasets and retains a smaller positive AUC gain over class-aware encoded initialization. All 144 new fits completed and passed independent auditing. The twenty-task aggregate reuses the original 96 fits and adds these 144 fits; it does not count seeds as independent datasets.

| Audited contrast, AUC points | Added twelve | Combined twenty |
|---|---:|---:|
| 5% shared-initializer enriched final minus trained original final | +13.91 [10.08, 18.35] | +12.17 [8.94, 15.62] |
| 5% shared-initializer optimization minus its own encoded baseline | +12.49 [8.65, 17.08] | +10.95 [7.74, 14.37] |
| Class-aware optimization minus its own encoded baseline | +2.07 [0.73, 3.65] | +2.02 [0.94, 3.30] |

Intervals are unadjusted 95% dataset-bootstrap intervals after averaging three paired seeds within each task. The support comparison is positive on all twelve additions and 19/20 combined task means. Class-aware optimization is positive on 11/12 additions and 18/20 combined task means (43/60 combined seed conditions). E-CommereShippingData remains negative on the support comparison; it and JM1 remain negative for class-aware optimization.

Class-aware initialization itself contributes +8.94 AUC points [5.84, 12.24] on the combined twenty. The subsequent +2.02-point gain is the relevant added value of optimization under that stronger baseline. It does not establish an NLL gain: combined test NLL changes by −0.0023 nats [−0.0374, 0.0280]. The large shared-initializer recovery must not be presented as the optimization gain over the stronger available initialization.

## Why twenty rather than thirty-five

We checked every task in the existing 35-task quality benchmark before training. Twenty support the unchanged binary four-shard intervention: eight original and twelve additional tasks. Seven targets are multiclass; eight binary tasks have insufficient rows for four distinct 512-slot initializers after reserving 512 calibration rows. Initializer preservation also requires outgoing rows outside the initializer for both support doses. The full inclusion/exclusion ledger is [DATASET_ELIGIBILITY.md](DATASET_ELIGIBILITY.md), with a source-bound appendix table.

The additions are bank-marketing, churn, coil2000_insurance_policies, credit_card_clients_default, customer_satisfaction_in_airline, heloc, in_vehicle_coupon_recommendation, jm1, kddcup09_appetency, online_shoppers_intention, polish_companies_bankruptcy, and taiwanese_bankruptcy_prediction.

Churn and polish_companies_bankruptcy fit the intervention but fall below the historical 4,000-row cohort cutoff. The prespecified eighteen-task sensitivity excludes them: the support effect remains +12.08 [8.47, 15.91] and the class-aware optimization gain +2.15 [0.97, 3.57]. Leaving any one of the twenty tasks out gives support means of +11.21 to +12.84 and class-aware optimization means of +1.65 to +2.17. These latter ranges are sensitivity means, not confidence intervals.

## What was held fixed

All additions use official fold 0, the original training/test caps and split seeds, calibration-only preprocessing, the pinned TabDPT checkpoint, three optimizer seeds, and the original four arms: original, 1% and 5% support enrichment preserving every initializer token/label, and 5% with class-aware initialization. Every fit runs 100 steps of the existing CE+KL nested-prefix recipe. The protocol and eligibility were sealed before GPU outcomes; there was no arm, dataset or schedule selection from results.

The original eight were independently reconstructed from official raw sources, with 480 exact array comparisons across 24 conditions. Their global test protocol is compatible with the additions. Added in-sample diagnostic panels contain at most 512 rows whereas the original intervention recorded all local rows; those local summaries are kept separate.

These are new intervention outcomes on benchmark-seen datasets. The six-task prospective replication remains a separate cohort with its original failed sign/Holm decisions. Figure 3 still distinguishes its +12.06 own-initialization contrast from its primary +13.51 final-versus-final support contrast. This expansion strengthens breadth of the local support evidence; it does not rerun peer-context interventions, introduce another backbone or recipe, or demonstrate an online support source or combined-memory repair.

## Verification and manuscript changes

- Independent preparation audit: 426 hashes and 4,697 array checks, including raw split reconstruction, calibration, selectors and nested full-record swaps.
- Independent completed-fit audit: 144 fits, 864 prediction panels, 43,812 numeric fields, 396 expected undefined fields and 711 hashes. Maximum ordinary numerical discrepancy was 2.98e−8; teacher reduction discrepancy was 1.41e−7.
- All 144 saved-token round trips reproduced final test log probabilities exactly; fixed-label and frozen-model execution checks passed. The independent CPU audit verifies saved evidence and calculations, rather than independently repeating GPU training.
- The initial smoke stopped before fitting because the default model-cache path differed from the pinned workspace path. Using the archived local cache resolved that identity check without changing the model, recipe or source code. The failure log was preserved.

The abstract, contribution statement, methods and main support results now reflect twenty tasks. Figure 3 shows the twenty-task benchmark aggregate beside the separate prospective six. The appendix adds cohort summaries, every task's four-arm optimization gains, a per-task support/stronger-baseline plot, the complete eligibility ledger, sensitivity checks and reproduction details. Exact historical eight-task results remain labeled as the original study.

Evidence: `results/review_revision/support_expansion/primary/independent_analysis/summary.json` and `independent_cpu_audit.json`. Reproducible preparation, runner, audit, rendering scripts and the declared protocol are in this report's directory. The finalized paper/build hashes and layout checks are recorded in `final_manifest.json`.
