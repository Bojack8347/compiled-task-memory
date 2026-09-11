# Paired saved-state root versus union study

This study adds serving and storage measurements to the completed same-leaf diagnostic. It does not refit leaves, change the checkpoint/runtime, or replace any original quality result. The original diagnostic is quality-only and explicitly permitted concurrent GPU work, so it supplies **AUC but no latency evidence**.

## Locked inputs

- Original diagnostic: `results/review_revision/merge_diagnostic/`, protocol `9b0b6705dfae2887`, 8 tasks × 3 seeds × 2 orders = 48 fourth-arrival states.
- Quality: each condition's saved 512-root and 2,048-union AUC, paired through the same four leaves and fixed calibration.
- Full raw held-out query frames: extracted on CPU from the same existing versioned cache and the same deterministic capped test selection used by the diagnostic. Every condition's first 32 rows must exactly equal its saved raw probe frame. The GPU process loads only the exported states and separate held-out query/probe fixtures.
- Source code, original states, union states, condition manifests, diagnostic CSV, probe files, complete query frames, and test selection positions are SHA-256 recorded in `root_union_serving/protocol.json`.

## Operational representations

The original root-serving artifact retains four independent 512-slot leaf arrays, a separate 512-slot root array, labels, and the fixed preprocessing/normalization encoder. Its prediction context is 512 slots, while its retained tensor state contains 2,560 slots.

The new `root_union_memory.py` adapter stores **one contiguous 2,048-slot array**, labels, the same encoder, and scalar per-shard offsets/IDs. It contains no duplicate root, second full-size leaf copy, raw training frame, or model checkpoint. Slots remain bitwise equal to the original four leaves in sorted leaf order. There is no per-query concatenation; the already contiguous stored arrays are passed directly to the unchanged `forward_tokens` runtime.

For whole-shard removal, the union constructs compact arrays from the surviving shard ranges and updates their offsets. Simply retaining a view over the old allocation would leave deleted-shard bytes in underlying storage, so removal intentionally copies survivors. The CPU check over all 48 artifacts verifies fingerprints, exact surviving values, and underlying storage sizes after removing `batch-0`.

The root uses the unmodified `DeploymentMemory.delete/rebuild` implementation. Both representations retain only optimized slots, labels, fixed preprocessing, and metadata after training frames are discarded. This supports two feasible serving choices under the stated no-raw-frame condition; it does not establish uniqueness, privacy, individual-row unlearning, or equivalence to joint recompilation.

## Storage accounting

Decimal MB are used. The task-state measure follows the existing paper's accounting: tensor element bytes plus the serialized encoder size, excluding scalar/container overhead and the shared model. Actual serialized file sizes are separately recorded and include pickle/container/provenance overhead.

Across all 48 conditions:

| Metric | Root + retained leaves | Operational union only |
|---|---:|---:|
| Leaf/union tensor bytes | 4,202,496 | 4,202,496 |
| Additional cached root tensor bytes | 1,050,624 | 0 |
| Median encoder bytes | 8,087 | 8,087 |
| Median retained task-state bytes | 5,261,207 | 4,210,583 |
| Median actual serialized file bytes | 5,269,659.5 | 4,211,761 |
| Raw training-frame bytes | 0 | 0 |

The storage difference is the omitted cached root. It is a comparison of these explicit representations, not a theorem that union serving inherently requires fewer bytes than every possible root implementation. The original quality diagnostic used a shared artifact containing both leaves and root and temporarily concatenated leaves for inference; it did **not** itself measure the smaller union-only artifact created here.

## Fresh timing and removal protocol

Run only in the coordinated exclusive GPU window. The program measures the original root and the newly exported union in a fresh process using the same frozen runtime, FP32 stored slot arrays, BF16 FlashAttention forwards, and query chunk size 1,024. Each saved probe's root/union outputs must reproduce within `1e-6` before timing proceeds.

For each condition, B1 is the first row of the original capped test frame; B1000 is its first 1,000 rows. If a test frame is shorter, modulo repetition is applied identically to both modes, following the original deployment convention. Every timed call starts from a raw DataFrame and includes fixed preprocessing, normalization, device transfer/encoding, and prediction. Raw query construction, model loading, artifact loading, and durable commits are outside timing. There are two warmups and five synchronized `perf_counter` repetitions per arm and batch size, with alternating paired arm order. No original-run timings are mixed into these comparisons.

Removal uses two warmups and five repetitions from fresh in-memory clones; clone preparation is outside timing. Timing includes compact-array allocation/copy or root rebuilding and synchronization. The study records incremental peak CUDA allocated bytes above the pre-deletion baseline. This is transient allocator-tracked workspace, **not total device RSS**, and does not redefine retained task-state bytes. Surviving fingerprints and both reconstructed predictions must match exactly after removal.

The quality summary averages three seeds within each dataset and weights eight datasets equally. Latency/state summaries take medians of the 24 per-condition medians for each order, matching the paper's deployment summaries. AUC intervals bootstrap eight paired dataset means, 10,000 resamples, seed 2027. Each raw timing repetition is retained in the new output directory.

## Commands and integration

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python paper/revision_2026_09_08_comments/measure_root_union_tradeoff.py prepare
.venv/bin/python paper/revision_2026_09_08_comments/measure_root_union_tradeoff.py measure
CUDA_VISIBLE_DEVICES='' .venv/bin/python paper/revision_2026_09_08_comments/measure_root_union_tradeoff.py analyze
```

Preparation is complete and immutable once the protocol exists. The analysis refuses to publish a table unless all 48 timing and parity/removal conditions pass. It creates `paper/root_union_tradeoff_results.tex`, `root_union_serving/summary.json`, `summary.csv`, and a repetition-level `timing_raw.csv`.

Recommended main-paper integration: replace the existing root/union quality table with the compact root/union artifact table, and retain joint/full diagnostic AUC comparisons in the adjacent prose or appendix. This makes the newly measured tradeoff visible without assigning old-run latency values to fresh diagnostic reference fits. Existing joint/full quality remains 0.814682/0.838394 IID and 0.815410/0.837932 class-sorted.
