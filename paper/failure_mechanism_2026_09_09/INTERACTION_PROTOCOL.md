# Exhaustive saved-leaf interaction diagnostic

This is an exploratory follow-up declared after the original coverage-gate
intervention failed. On the inspected eight-task class-sorted cohort, keeping
encoded slots on class-incomplete leaves and compiling only complete leaves
lost approximately 4.29 AUC points for the fourth-arrival root and 5.36 for the
union, relative to all encoded leaves. These observations motivate testing
nonadditive interactions; they do not establish their explanation in advance.

No new fitting, calibration, labels, partition, or slot selection is performed.
Use all 48 original-eight conditions: eight datasets, IID/class-sorted orders,
and seeds 41--43. Each condition has four saved pairs of exactly matched encoded
initializations and optimized leaves. All 16 choices of encoded/compiled state
are evaluated at the fourth arrival, both as the existing root512 and as the
full 2048-slot union. Independently serve each of the four leaves alone, both
encoded and compiled, against the same full capped global test panel. This is
48 x (16 x 2 + 4 x 2) = 1,920 prediction cells. The smoke grid uses the two
APSFailure seed-41 orders, in a separate directory, for 80 cells.

Mask integers range from 0 through 15; bit i is one exactly when leaf i uses
compiled tokens. Labels, root lineage, root label counts, and union ordering
remain identical across masks. Save all test log probabilities, labels, masks,
and root lineage. Exact reproduction checks cover the prior all-encoded and
all-compiled fourth-arrival root/union results, first-leaf-alone results, and
all four previously evaluated fourth-arrival coalitions. Abort on a nonzero
prediction discrepancy; do not silently relax a tolerance or retry a result.

For each dataset/seed/order and representation, report the effect of toggling
each leaf when the other leaves are all encoded and when they are all compiled.
Also retain all eight possible-background marginals per leaf and their exact
Shapley average, and all pairwise second differences in all four backgrounds.
Compute the unique Boolean-lattice Moebius decomposition of all 16 scores: its
singleton terms are effects in the all-encoded background, and terms of order
two through four quantify nonadditivity of the observed metric. The sum of all
nonconstant terms must equal the all-compiled minus all-encoded difference.
The residual after singleton terms must equal the sum of terms of order two
through four. These are exact descriptive identities, not an assumption that
leaf effects add. AUC itself is nonlinear, so a nonzero AUC interaction does
not by itself identify an attention or representation mechanism.

Compute these decompositions for normalized-probability macro AUC, binary
log-odds AUC, and direct NLL from log probabilities. Standalone effects use the
same three metrics. The shared primitive metric implementation also reports
confidence, class-conditional NLL and score spread; an independent auditor will
recompute metrics from saved arrays. For task-level inference, average seeds
within dataset before aggregation, retain IID/class-sorted separation, and
label any intervals exploratory and unadjusted. Leaves and masks are repeated
measurements within a condition, not additional independent datasets.

The complete saved-artifact sweep has no selected best mask and establishes no
deployable mask-selection policy. Querying all masks on test data is diagnostic;
no test-derived mask may be presented as a validated improvement. The same
previously inspected cohort cannot provide unseen-task confirmation. Original
sources and results remain unchanged. A CPU preparation command freezes this
document, evaluator and imported implementation hashes, pinned checkpoint,
fixture completion, every fixture, and both prior prediction sources before a
separate GPU command executes. Resume requires all locked identities to match.
