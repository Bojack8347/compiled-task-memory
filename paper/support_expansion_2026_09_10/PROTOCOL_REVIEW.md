**Independent protocol advice — support expansion, 2026-09-10**

Use a fixed extension of the original four-arm first-leaf intervention. Enumerate every structurally eligible task from the already used 35-task benchmark before predictions; show all exclusions and reasons. Retain the binary output space, official fold 0, 16,000 training cap, seeds 41–43, 512 calibration rows, four sorted shards, and 512 slots. The agreed expansion uses actual structural feasibility across all 35 benchmark tasks rather than the original 4,000-row cohort-selection threshold. This yields 20 eligible tasks, including churn and polish_companies_bankruptcy below 4,000 training rows; disclose that inclusion-rule change explicitly. Do not make small tasks eligible by duplicating slots, changing shard count, remapping labels, or changing splits. Those would be different experiments. An eligibility check for exactly one mixed later shard is unnecessary for a support-only first-leaf experiment; it was needed for the prior mixed-leaf context contrast.

The immutable benchmark uses factorized source labels and a class sort with seed-dependent random tie breaking. Its calibration split uses random state 2027, shared across source seeds; source seeds change within-class ordering and initialization. Preserve these details. The six-task prospective replication instead uses a new 80/20 row split, majority-to-zero remapping, source-row tie breaking, and seed-dependent calibration. Those six tasks cannot be silently pooled into the benchmark extension as if they followed the same protocol.

**Fixed arms and implementation**

1. `original`: fresh unchanged first-leaf CE+KL optimization.
2. `enrich01_sameinit`: nested 1% whole-record swaps, exact original tokens/labels.
3. `enrich05_sameinit`: nested 5% swaps, exact original tokens/labels.
4. `enrich05_newinit`: the identical 5% pool and teacher, with the ordinary class-aware initializer and its own encoded baseline.

Keep 100 Adam steps, learning rate 0.03, cosine floor 0.0015, norm-1 clipping, and sampled prefixes 128/256/512. The fit budget is 12 fits per new dataset. Report a predefined 18-task sensitivity excluding churn and polish_companies_bankruptcy regardless of results; this requires no additional fits. A fresh original belongs in every newly executed four-arm block; a favorable historical original must never substitute for it. Previously completed old-eight four-arm blocks can be retained as historical compatible results if their exact fixtures and protocols remain bound, but label fresh and reused fits explicitly.

Fit preprocessing only on the frozen calibration rows, using the TabDPT 128-feature deployment path. The static 35-task experiment's full-pool preprocessing and its 100-feature frame pipeline are not the support experiment's encoder. Preserve the capped official held-out test panel with seed 4040. Accessing training labels for structural eligibility and swaps is permitted; model test scores must not select tasks, swaps, arm parameters, or checkpoints.

Check that the first shard is pure class 0, every original initializer record is protected, enough eligible first-shard records and class-1 donors exist for both swap fractions, swaps are positive and nested, and all four shard sizes plus the entire training-record multiset are preserved. Report requested and actual swap counts/fractions. Do not call a clipped donor-limited swap exactly 5%. The two 5% arms must share pool, teacher, and draws exactly. All same-initializer encoded baselines must match each other exactly. Fresh GPU encoding must verify preserved initializer tokens, since CPU feature equality alone does not establish token equality.

Reusing `benchmark_mechanism_confirmation.fit` is suitable if its optimizer/source hash is pinned. It evaluates a fixed local panel of at most 512 training rows; the old four-arm intervention evaluated the complete local pool. Therefore global test contrasts are comparable under matched fixtures, but local NLL summaries across those campaigns are different estimands. Keep them separate and describe local observations as in-sample diagnostics. This change must not be presented as exact historical replay.

**Minimum analysis**

For each dataset/seed retain every arm's step-0 and step-100 test AUC and NLL, plus declared step-25 diagnostics. Let E denote each arm's encoded AUC and F its final AUC. Report:

- Support effects F(1%, same) − F(original) and F(5%, same) − F(original).
- Each arm's optimization gain F − E, especially F(5%, new) − E(5%, new).
- Initializer advantage E(5%, new) − E(original), final initializer contrast F(5%, new) − F(5%, same), and the 5%-minus-1% dose contrast.
- Test and class-conditional NLL changes, full per-task effects, task/seed wins, and max/median original replay drift when fresh old-eight fits exist. Teacher/confidence and local-panel diagnostics remain secondary.

Average seeds within each dataset before equal-task means and paired 10,000-resample percentile bootstraps (seed 2027). Seeds, checkpoints, rows, and arms do not increase the independent task count. Report old eight, added benchmark tasks, and their protocol-compatible combined set separately. Keep the prospective six as its own already reported cohort and preserve its original failed sign/Holm decisions. Do not repeatedly extend a sign-test cohort until significance is reached. If new sign tests are desired, prespecify their family before outcomes; otherwise present the extension's unadjusted intervals and signs as descriptive robustness evidence. Include task points and a leave-one-task-out mean range for the two central 5% contrasts to expose concentration of gains.

This is a prospectively fixed intervention on benchmark-seen tasks, not confirmation on untouched task families. It estimates the bundled effect of altered features, labels, and teacher support. It still does not separate teacher support from supervised support, test an enriched four-leaf memory, establish an online policy, or resolve entity/chronological generalization. A zero-crossing optimization interval is nondetection, not proof of no benefit; a failed directional-consistency test does not disprove a positive average effect.

**Audit boundary**

Before primary fitting, independently reconstruct calibration, shard identities, selectors, deterministic swap permutations, protected rows, and fixture hashes from training-only inputs. After fitting, independently rank saved float64 log-odds for binary AUC, recompute NLL and cohort contrasts, verify completion and source/fixture hashes, and check schedules, labels, paired teachers/draws, baseline identities, and final-token serialization. A CPU audit can verify stored identities and reported round-trip assertions; it cannot independently verify GPU prediction or frozen-weight execution merely by reading a success flag.
