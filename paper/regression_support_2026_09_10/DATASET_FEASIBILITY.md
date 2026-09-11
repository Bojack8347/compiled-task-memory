# Regression support-intervention feasibility

**Eight of the fixed thirteen TabArena regression datasets support the existing resource structure:** 512 calibration rows, four shards with at least 512 rows each, distinct 512-row first-shard initialization, and complete rounded 1% and 5% target-range swaps excluding every initializer member. Five datasets are too small. All thirteen official raw Parquet files and repeat-0/fold-0 split files are cached locally; no download, pickle loading, model execution, or performance-based selection was needed.

The eight eligible tasks are **Food_Delivery_Time, QSAR-TID-11, diamonds, houses, miami_housing, physiochemical_protein, superconductivity, and wine_quality**. With three source seeds and the four corresponding fixed arms, this would require 24 conditions and 96 fits, after the regression protocol is fixed and its implementation passes the required preflight checks. This feasibility inventory does not itself launch or seal a training protocol.

## Inventory method and official split identity

The thirteen-task universe is the regression membership of the pinned `TABARENA_V01_TASK_IDS` used by `benchmark_grand_reg.py`, cross-checked against the clean regression cache's JSON `build_status.json` (13 datasets, no build errors). Each source is identified by official data/task ID, target column, Parquet checksum, task XML checksum, and split ARFF checksum in the accompanying numeric metadata. Only raw target columns and split metadata were read. Original target parsing is retained: numeric conversion, exclusion of nonfinite values, and float32 targets. No source has a removed nonfinite target, and all remain finite after conversion to float32.

Training membership follows the official repeat-0/fold-0/sample-0 indices. Training pools above 16,000 rows use the original quantile-stratified cap with seed 2027. For feasibility, 512 calibration rows are selected by the existing quantile-bin rule and stratified seed 2027; all other training rows form four target-rank shards. The proposed ordering uses the raw target as its primary key and seeded random tie-breaking (41–43). Additive classification jitter is inappropriate here because it can reorder unequal continuous targets. Calibration rows never enter a shard. These provisional partition rules must be fixed in the regression experiment protocol before fitting.

The existing loader defaults to the first 4,000 official held-out rows, despite the file header mentioning 2,000; the actual grand regression and regression-KL campaign loops use the first 2,000 rows. Both limits and the uncapped official test size are recorded below/in the metadata. A new experiment should declare its exact evaluation rule rather than silently importing the loader default.

| Dataset | Data ID / task ID | Capped train | Official test | Smallest shard | 1% / 5% swaps | Feasibility |
|---|---:|---:|---:|---:|---:|---|
| Another-Dataset-on-used-Fiat-500 | 46907 / 363615 | 1,025 | 513 | 128 | — | Too few rows after calibration |
| Food_Delivery_Time | 46928 / 363672 | 16,000 | 15,151 | 3,872 | 39 / 194 | Eligible |
| QSAR-TID-11 | 46953 / 363697 | 3,828 | 1,914 | 829 | 8 / 41 | Eligible |
| QSAR_fish_toxicity | 46954 / 363698 | 604 | 303 | 23 | — | Too few rows after calibration |
| airfoil_self_noise | 46904 / 363612 | 1,002 | 501 | 122 | — | Too few rows after calibration |
| concrete_compressive_strength | 46917 / 363625 | 686 | 344 | 43 | — | Too few rows after calibration |
| diamonds | 46923 / 363631 | 16,000 | 17,980 | 3,872 | 39 / 194 | Eligible |
| healthcare_insurance_expenses | 46931 / 363675 | 892 | 446 | 95 | — | Too few rows after calibration |
| houses | 46934 / 363678 | 13,760 | 6,880 | 3,312 | 33 / 166 | Eligible |
| miami_housing | 46942 / 363686 | 9,184 | 4,592 | 2,168 | 22 / 108 | Eligible |
| physiochemical_protein | 46949 / 363693 | 16,000 | 15,244 | 3,872 | 39 / 194 | Eligible |
| superconductivity | 46961 / 363705 | 14,175 | 7,088 | 3,415 | 34 / 171 | Eligible |
| wine_quality | 46964 / 363708 | 4,331 | 2,166 | 954 | 10 / 48 | Eligible |

Training counts include calibration. The table's shard size is after removing its 512 rows. Eligible doses can be supplied in full, without truncating the requested count or repeating initialization rows, for every source seed. QSAR-TID-11 is the smallest eligible training pool (3,828 rows), giving 829 rows per shard, 317 outgoing non-initializer positions, and full eight-/41-row doses. No arbitrary 4,000-row filter is needed for the unchanged memory budget.

## Target ties and strictly new range support

A regression analogue must define the missing support by target range rather than class identity. This inventory counts donors from later shards only when their target is **strictly greater than the maximum target in the original first shard**. Equal-target boundary ties are excluded; swapping such rows would not guarantee expansion of the target range. The first shard has nonconstant targets in every eligible task.

| Eligible dataset | Unique training / first-shard targets | Later boundary ties | Strict donors from Q2 / Q3 / Q4 | Non-initializer outgoing rows |
|---|---:|---:|---:|---:|
| Food_Delivery_Time | 45 / 10 | 370 | 3,502 / 3,872 / 3,872 | 3,360 |
| QSAR-TID-11 | 1,104 / 166 | 31 | 798 / 829 / 829 | 317 |
| diamonds | 6,631 / 556 | 1 | 3,871 / 3,872 / 3,872 | 3,360 |
| houses | 3,521 / 744 | 3 | 3,309 / 3,312 / 3,312 | 2,800 |
| miami_housing | 1,703 / 342 | 46 | 2,122 / 2,168 / 2,168 | 1,656 |
| physiochemical_protein | 9,534 / 1,408 | 0 | 3,872 / 3,872 / 3,872 | 3,360 |
| superconductivity | 2,573 / 782 | 0 | 3,416 / 3,416 / 3,415 | 2,904 |
| wine_quality | 7 / 3 | 469 | 486 / 955 / 954 | 443 |

All counts in this table hold for seeds 41–43. Every later source quartile supplies more than enough strict donors for an evenly interleaved donor stream: each exceeds `ceil(round(0.05 * n_first) / 3)`. Thus balancing donor provenance across Q2/Q3/Q4 is feasible without adaptation or omitting tasks. A single predeclared donor stream can make the 1% intervention a prefix of the 5% intervention while excluding all 512 original initialization members.

Wine quality has only seven unique training targets and three within its first shard; food delivery has 45 and ten. Their 469 and 370 later-shard boundary ties show why rank membership alone does not establish new target-range support. A strengthened initializer based only on quantile bins of the enriched target can also miss donors when bins contain ties. Stratifying by original source-quartile provenance can explicitly preserve representation of injected support; that is a design choice to specify before outcomes, not a result of this feasibility study.

## Calibration scale and regression-bin feasibility

As a training-only diagnostic, targets were standardized with the calibration mean and calibration sample standard deviation plus `1e-6`. Every eligible calibration scale is positive. Across all capped training rows of all eight eligible tasks, **zero standardized targets fall outside [-10, 10]**, the current regression-head bin range. The following extrema use float64 diagnostic reductions on the float32 source targets; final native-runtime normalization must be separately checked and fixed for every arm, teacher and inverse transformation.

| Eligible dataset | Minimum standardized train target | Maximum standardized train target | Outside-bin training rows |
|---|---:|---:|---:|
| Food_Delivery_Time | -1.708 | 2.909 | 0 |
| QSAR-TID-11 | -1.763 | 3.094 | 0 |
| diamonds | -0.901 | 3.704 | 0 |
| houses | -4.123 | 1.834 | 0 |
| miami_housing | -1.101 | 7.754 | 0 |
| physiochemical_protein | -1.254 | 2.158 | 0 |
| superconductivity | -0.999 | 4.297 | 0 |
| wine_quality | -3.295 | 3.661 | 0 |

These are target-distribution checks, not predictive-quality results. The old regression benchmark fitted other transformations and used a separate 80% learning pool, so this prospective calibration-only support study would not be numerically interchangeable with its reported static scores. The binary AUC/class-coverage hypothesis also cannot be transferred literally: regression needs fixed target units, an explicit regression loss/teacher distribution, continuous-output metrics, and a range-support hypothesis. The structural inventory establishes that the required data and budgets exist.

## Evidence

- Numeric metadata: `paper/regression_support_2026_09_10/dataset_feasibility_metadata.json`, including every source path/checksum, official task/data identity, target finiteness, split identity hashes, calibration summaries, all three seed partitions, and strict donor counts.
- Reviewed source: `benchmark_grand_reg.py`, `benchmark_grand_reg_kl.py`, `benchmark_regression_pilot.py`, and `tabarena_suite.py`; their checksums are recorded in the metadata.
- Historical performance CSVs and model prediction arrays were not read for this inventory. Existing sources/results were not modified, and no training was launched.

Numeric metadata SHA256: `2254a5ff6b4fbe26c2bd73c88ee7a4a41f5944babb939df477cb5ec2e6b9b9b6`.
