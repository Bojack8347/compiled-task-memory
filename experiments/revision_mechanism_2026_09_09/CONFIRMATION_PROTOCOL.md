# Prospective replication of two mechanism predictions

Declared 9 September 2026 before any predictions or fitted results on the selected datasets. This study follows the exploratory eight-task diagnosis. It tests a local-support prediction and a conditional leaf-utility prediction, using the existing frozen TabDPT recipe; it is not a search for a favorable policy. All outcomes, including failures of either prediction, will be reported.

## Metadata-only selection and dataset scope

The metadata candidate universe consists of the OpenML families mushroom (24), sylva_agnostic (1036), mozilla4 (1046), musk (1116), MagicTelescope (1120), eeg-eye-state (1471), nomao (1486), and adult (1590). Require an active, binary dataset with enough rows for a capped training pool of at least4,000 and four shards of at least512 after calibration. Check prior dataset names, identifiers and family aliases against the project experiment inventory without inspecting outcomes. Order verified OpenML dataset IDs ascending and select the first six eligible families. The inactive sylva dataset is excluded by metadata status; adult is a reserve beyond the first six. The selected IDs are **24,1046,1116,1120,1471,1486**. Identification-only metadata queries with incorrect tentative IDs are preserved but supply no experiment data.

The separate selection manifest binds prior-use inventory, official metadata, candidate order and exclusion reasons before raw data preparation and fitting. Untouched means absent from this project's recorded evaluated datasets, not guaranteed absent from the pretrained model's training distribution or all earlier human knowledge.

For each source, remove officially marked row identifiers/ignored columns. Make one fixed stratified80/20 train/test split with seed2027, then class-preserving caps of16,000 training and2,000 test examples with seed2027. All optimizer seeds use this same split. Map the majority class in the capped training pool to0 and the other to1, with a lexical tie rule, using training labels only. This controlled split differs from the original TabArena fold protocol; it supports within-study comparisons rather than pooled leaderboard claims.

For seeds41,42,43, choose512 nondeletable calibration rows using the immutable class-aware selector and seed; fit preprocessing and normalization on that partition alone. Exclude calibration from learning. Stably sort remaining training indices by class, retaining source-index order within class, and split into four shards with NumPy array_split. Before fitting, verify each shard has at least512 rows, the first shard contains class0 only, and exactly one shard contains both classes. Any structural eligibility failure is recorded and reported; do not re-seed or replace a task after seeing outcomes. No test metric selects data, transformations, arms or checkpoints.

## Fixed fits and shared information

Use the same pinned TabDPT checkpoint, FP32 row encoding and BF16 predictor runtime as the original diagnosis. The default leaf fit is CE + KL with equal weights, a two-half local teacher,512 fixed-label slots,100 Adam steps, learning rate.03 with cosine decay to.0015, clipping at1, query batches sampled with replacement, and nested prefixes128/256/512 uniformly sampled. Leaf i uses seed10000*s+i; teacher halves use that seed+1234. Global output class count remains2 even for pure-class contexts.

For each of18 dataset/seed conditions run seven fits:

1. Each of the four original shards, with its exact ordinary encoded initializer (four fits).
2. The first shard after5% support enrichment, retaining its exact original initializer and all512 class0 slot labels (one fit).
3. The same enriched pool and teacher, with a freshly selected class-aware initializer and its own encoded baseline (one fit).
4. An identical repeat of the original first-leaf fit, to measure BF16 training replay variability (one fit). This repeat is never substituted into the primary original memory based on outcomes.

Total: **126 fresh100-step fits**. Save checkpoints0,25,100, full held-out predictions and up to512 fixed in-sample training probes, complete teacher probabilities, initial/final tokens and fixed labels, sampled query indices/prefixes, and per-step losses. Checkpoint25 is descriptive and is not an independently shortened schedule. The local panels use identical positional samples; after enrichment their content can differ, so across-arm local metrics do not isolate a prediction effect.

Support enrichment swaps q=min(round(.05*n_first), eligible_class0, available_class1) whole training records between the first shard and later shards using a fixed RNG(seed10000*s+23001). Eligible outgoing positions exclude every original FIRST-SHARD initialization member. Donors are class1 records in the remaining three shards; other shards' initializer rows may be donors because those altered shards are not fitted or composed in this intervention. Preserve all four shard sizes, source-ID multiset, features and labels globally. The two enriched fits share pool, teacher and positional query/prefix draws; only their initializer differs. This is an offline counterfactual partition, not access to future rows during a real arrival policy. It changes feature and label support and teacher supervision together.

## Exhaustive original-leaf substitution

Use the four original shard fits and their encoded initializers to evaluate every mask0..15 at the fourth arrival, both as the deterministic512-slot root and as the full2,048-slot union. Bit i selects optimized versus encoded values for leaf i. Labels, source indices, union ordering and root lineage stay identical across masks. Serve each original leaf alone at encoded and optimized states against the same held-out test set. This gives18*(16*2+4*2)=**720 prediction cells**; standalone values can be reused from the saved original fit checkpoints with an explicit identity check. There is no best-mask selection, no enriched four-leaf mixture, and no new timing claim.

## Prespecified predictions and statistical decisions

The primary score is binary AUC computed by ranking float64 log-odds from saved log probabilities. Also report the original probability-based macro AUC, direct NLL, class-conditional NLL and confidence descriptively. Average three seeds within each dataset before any inference. Leaves, masks, conditions and individual test examples are repeated measurements, not independent datasets.

**Prediction1 (support):** the5% enriched first leaf with the preserved initializer has higher final held-out AUC than the fresh original first leaf. Positive dataset effect is the predicted direction. Also report both arms' optimization gains against the exact same encoded baseline. The ordinary class-aware enriched arm's gain over ITS OWN encoded baseline is a prespecified secondary result and the appropriate stronger-baseline comparison for a positive optimization claim.

**Prediction2 (context):** optimizing the mixed-class leaf has a less favorable effect when served with encoded peers than when served alone. For the unique mixed-class leaf j, the primary effect is

`[AUC(root with only j optimized) - AUC(all-encoded root)] - [AUC(j optimized alone) - AUC(j encoded alone)]`.

Negative dataset effect is the predicted direction. The identical full-union contrast is secondary, separating this question from loss due to root subsampling. Also report incomplete-leaf marginal effects in encoded/compiled backgrounds and querywise log-odds interaction residuals as diagnostics.

For each prediction, use a one-sided exact sign test of consistency in the predicted direction across the six dataset means; exact zero effects are ties and reduce the sign-test sample size. This tests directional consistency rather than a population mean. Apply Holm correction jointly to the two primary p-values at family alpha.05. Report the raw/adjusted p-values, signs and magnitudes regardless of outcome; do not replace a failed prespecified test with a favorable secondary endpoint. Six of six predicted signs give one-sided p=.015625; five of six give p=.109375. Do not pool seeds to improve these values.

For effect-size uncertainty, enumerate all6^6 equally weighted dataset bootstrap resamples and report descriptive95% percentile intervals. These intervals are unadjusted and do not override the prespecified sign/Holm result. Keep the new cohort separate from the exploratory eight-task results. Report all task means and replay differences; no equivalence is inferred from an interval crossing zero.

## Integrity and execution

CPU preparation produces plain numeric NPZ and JSON records with raw-source, split, calibration and pool identities. No unrestricted legacy pickle loading is needed. The GPU runner seals its own and imported source hashes, checkpoint identity, this protocol and every fixture before smoke or production. A separate smoke on the first selected dataset/seed uses3steps and checkpoints0,1,3, and is not included in scientific means. Smoke outcomes cannot change the protocol or cohort; only identifiable implementation errors may be fixed with versioned provenance before production.

Require exact equality of preserved-initializer tokens/labels, shared enriched teachers and query schedules; preserve source/slot labels; verify frozen backbone parameter versions; and reconstruct final predictions from saved token arrays with zero log-probability error. Independent CPU auditing reconstructs selections/swaps, scoring, context identities, all task-level effects and statistical decisions. The single GPU runs sequentially. All prior experimental sources and logs remain immutable.

The study can support or weaken the two empirical predictions. It cannot establish an online support source, chronological validity, row-level unlearning, a generally superior deployment algorithm, a unique attention mechanism, or coverage of all natural-group failures.
