# Reproducing the matched encoded-selection experiment

Run commands from `.` using `.venv/bin/python`. The locked scientific scope is [PROTOCOL.md](PROTOCOL.md). The new fitting implementation is `benchmark_encoded_selection_revision.py`, with helpers in `encoded_selection_revision.py`; original runtime and experiment sources remain unchanged.

The production protocol is `b08d581bf3d1c334`, under `results/review_revision/encoded_selection/primary`. It contains 72 conditions: the original eight tasks with IID/class-sorted arrivals and the four fixed natural-group tasks with grouped/matched-IID arrivals, each at seeds 41–43. Four paired leaves per condition give 288 fresh 100-step compiles. Both objectives are evaluated at root prefixes 128/256/512 and the complete surviving-leaf union after four arrivals and removal of batch-0, giving 2,880 held-out quality cells.

## Commands

CPU preparation creates the exact source/partition/checkpoint manifest and source snapshot before model execution. Preparation uses existing local versioned caches and never fetches datasets.

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python benchmark_encoded_selection_revision.py prepare
CUDA_VISIBLE_DEVICES='' .venv/bin/python paper/revision_encoded_selection_2026_09_09/audit_encoded_selection.py --run-dir results/review_revision/encoded_selection/primary --preparation-only
```

Run GPU commands sequentially, with no competing GPU benchmark. The environment fixes the Hugging Face workspace cache and disables downloads. The runtime factory checks the actual opened checkpoint path and SHA256, not only the configured cache.

```bash
HF_HOME=./.cache/huggingface HF_HUB_OFFLINE=1 OMP_NUM_THREADS=10 OPENBLAS_NUM_THREADS=10 MKL_NUM_THREADS=10 .venv/bin/python -u benchmark_encoded_selection_revision.py run >> results/review_revision/encoded_selection/primary_run.log 2>&1
```

The pinned checkpoint is `tabdpt1_2.safetensors`, SHA256 `06680220fd66c4524051706b98c1c659a674d19d3a766cd0bb276505e99faccd`. The protocol records its exact workspace path. The loader calls the original `TabDPTLatentRuntime`, then checks `runtime.estimator.path` against that path and hash.

After fitting finishes, audit all artifacts and reconstruct quality metrics independently on CPU:

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python paper/revision_encoded_selection_2026_09_09/audit_encoded_selection.py --run-dir results/review_revision/encoded_selection/primary
```

Serving and removal measurements run in a separate GPU process from saved artifacts. This pass checks every saved probe in all five states, but measures serving latency only at the two primary endpoint states, root512/full union, both objectives, batches 1/1,000. It records two warmups and five synchronized repeats, with removal starting from the fourth-arrival state.

```bash
HF_HOME=./.cache/huggingface HF_HUB_OFFLINE=1 OMP_NUM_THREADS=10 OPENBLAS_NUM_THREADS=10 MKL_NUM_THREADS=10 .venv/bin/python -u paper/revision_encoded_selection_2026_09_09/measure_encoded_selection.py --run-dir results/review_revision/encoded_selection/primary
CUDA_VISIBLE_DEVICES='' .venv/bin/python paper/revision_encoded_selection_2026_09_09/analyze_encoded_selection.py --run-dir results/review_revision/encoded_selection/primary
```

`--quality-only` on the analysis command produces quality outputs before the separate cost pass is complete. It does not change or replace any fitting results. Resume uses only complete conditions with matching protocol/artifact identities; conditions, rather than individual fits, are the commit unit. Never change the locked fitting files, runtime sources, or protocol during a campaign.

## Smoke evidence and its limits

The separate smoke protocol is `b5582ebecf3d0ec5`, under `results/review_revision/encoded_selection/smoke`. It uses exactly `APSFailure--s41--classsorted` and `students_dropout_and_academic_success--s41--grouped`, three optimization steps, and a 128-row test cap. It tests a missing-class binary arrival and a naturally grouped multiclass workload. These results are validation evidence, not production quality observations.

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python benchmark_encoded_selection_revision.py prepare --smoke
HF_HOME=./.cache/huggingface HF_HUB_OFFLINE=1 OMP_NUM_THREADS=10 OPENBLAS_NUM_THREADS=10 MKL_NUM_THREADS=10 .venv/bin/python -u benchmark_encoded_selection_revision.py run --smoke
CUDA_VISIBLE_DEVICES='' .venv/bin/python paper/revision_encoded_selection_2026_09_09/audit_encoded_selection.py --run-dir results/review_revision/encoded_selection/smoke
HF_HOME=./.cache/huggingface HF_HUB_OFFLINE=1 OMP_NUM_THREADS=10 OPENBLAS_NUM_THREADS=10 MKL_NUM_THREADS=10 .venv/bin/python -u paper/revision_encoded_selection_2026_09_09/measure_encoded_selection.py --run-dir results/review_revision/encoded_selection/smoke
```

The completed smoke independently checked 80 test cells, 48 prequential cells, and 40 compact serving artifacts. All eight selected leaves exactly matched the independently encoded initialization of their paired compiles. Labels, root lineage, reconstructed root tokens/labels, first-arrival root512/union equality, and unchanged surviving leaves after removal passed. The fresh GPU process passed 80 prediction-probe and 16 removal-probe checks with zero maximum log-probability difference. Evidence is in `smoke/independent_cpu_audit.json`, `smoke/serving/completion.json`, and their corresponding logs/condition files.

Two directories named `smoke_cpu_preflight_*` retain earlier CPU-only preparation snapshots before checkpoint/calibration wording was finalized. They contain no GPU fitting campaign and are not the canonical smoke. The retained `smoke/independent_cpu_audit_failure.json` records an auditor-development JSON-list versus pickle-tuple comparison issue; the corrected independent audit passed without changing benchmark outputs.

## State, fixture, and timing boundaries

- `preparation/KEY.npz` records calibration, quarantine, test, shard positions, and exact local/global warm-start positions. Its JSON companion contains hashes, original cache identities, and partition provenance.
- `leaves/KEY/batch-I.initial.npz` records the exact initial token/label arrays and local/global source positions. Selected and compiled leaf files contain only the original `LeafMemory` fields: compact tokens, labels, leaf identifier, source-row count, and seed. Initial fixtures are research evidence and are not part of a serving artifact.
- `artifacts/KEY/STATE/*.root.pkl` contains the fixed original calibration encoder, all surviving compact leaves, the cached 512-slot root, labels, and lineage. Prefix128/256 serving still retains the complete 512-slot root and all leaves. `*.union.pkl` owns one contiguous context and labels plus scalar shard offsets, with no duplicate root or retained raw rows.
- `fixtures/KEY.pkl` contains only held-out raw test values and labels, so fresh serving verification does not load training data. Future-shard raw frames and labels used only for prequential evaluation are isolated in `prequential_fixtures/KEY.pkl`.
- `predictions/KEY/STATE.npz` preserves full FP32 log probabilities and scoring labels. `probes/KEY/STATE.npz` preserves each objective/root-prefix/union output on the first 32 held-out rows. Quality scoring follows the unchanged deployment convention: float32 exponentiation, row normalization, and mean AUC over evaluable one-versus-rest classes.
- `conditions/KEY.json` records every state, standalone construction components, assembly time, complete raw-shard-to-ready update time, exact artifact sizes, logical retained bytes, and correctness checks. `results.csv` is the complete-row ledger; `completion.json` seals its hash and the condition hashes.

Selected construction independently encodes the full source shard, selects the exact ordered 512-row initialization, and copies compact tokens. This full batch shape guarantees exact equality with the separately executed compile's initialization; its full cost is counted. Encoded selection performs no teacher or optimizer work and receives no free shared encoded pool. The compile observer retains its pool only long enough to assert equality, then releases it.

Both objectives reuse the exact original fixed calibration encoder. A separately timed CPU refit is only a reference check: `calibration_refit_reference_seconds` is excluded from scientific state and update cost. The original encoder's complete serialized hash, normalized-calibration equality, and refit serialization equality are recorded. A refit serialization difference does not substitute a different serving encoder.

Preparation/fitting timings are synchronized single-run measurements during the coordinated fitting pass; repeated serving/removal costs come only from the separate saved-artifact pass. Shared checkpoint weights and transient inference workspace are separate from retained task state. Whole-shard removal is conditional on the fixed nondeletable calibration state and does not establish privacy or individual-row unlearning.

## Production fitting completion

The fitting campaign completed all 72 conditions, 288 fresh compiled leaves, and 2,880 held-out quality cells with no fitting errors. The runner's final source-immutability verification passed. The sealed `primary/results.csv` SHA256 is `adc133bf0254c03fd58cc94e9fb7f103a88320c9ffd348037fa5d7079f61702b`; `primary/completion.json` also records every condition hash. Independent full CPU audit, saved-artifact serving/removal measurements, and inferential analysis have separate completion evidence in their respective output files; fitting completion alone does not certify those later passes.

## Completed audit and paper outputs

The full independent CPU audit passed 72 conditions, 288 paired leaves, 1,440 serving artifacts, 2,880 test cells and 1,728 prequential cells (18,432 scalar metric fields). AUC differed from the original scorer by at most 3.33e-16; accuracy and log loss matched exactly. The independent report audit verified all 160 aggregate means, 120 contrasts (32 primary) and 32 cost summaries.

The separate serving pass completed 5,760 serving calls and 1,440 removal calls. All 2,880 fresh-process prediction probes and 576 removal/reconstruction probes have exactly zero log-probability error. Certificates are `primary/independent_cpu_audit.json`, `primary/independent_reports_audit.json`, and `primary/serving/completion.json`. The serving protocol SHA256 is `9abb2aba8a506acf5e518d7462ab3cc7ca8b1fcf326c8f76116600be09439636`.

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python paper/revision_encoded_selection_2026_09_09/audit_encoded_selection_reports.py --run-dir results/review_revision/encoded_selection/primary
CUDA_VISIBLE_DEVICES='' .venv/bin/python paper/revision_encoded_selection_2026_09_09/render_encoded_selection_tables.py --run-dir results/review_revision/encoded_selection/primary
```

The renderer writes the main quality/state/latency table and the detailed appendix, using the audited summaries. `paper/encoded_selection_main_results.tex` contains the reviewed interpretation and cost paragraph; `paper/main.tex` contains the revised abstract, contribution bullets, protocol and conclusion. The original trajectory figure and prior root/union diagnostic remain in the appendix. The built `paper/main.pdf` has nine scientific main-text pages and 37 total pages. The final manifest records source, PDF, build, protocol, ledger and audit hashes.
