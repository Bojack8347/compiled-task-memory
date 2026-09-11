# Prospective confirmation data preparation

The six families were selected from an eight-family candidate list using identifiers, official metadata, and prior-use searches before downloading their row data or computing any predictions. The project inventory found 101 historical dataset names; none of the six selected families occurred in the historical result names or candidate-family text search over 6,609 source/result/paper files. This establishes previously unused tasks in this project, not absence from foundation-model pretraining or all prior human knowledge.

The verified-ID ordering was mushroom (24), sylva_agnostic (1036), mozilla4 (1046), musk (1116), MagicTelescope (1120), eeg-eye-state (1471), nomao (1486), adult (1590). Sylva was excluded because OpenML marks that version deactivated. Adult is an eligible reserve beyond the first six active eligible datasets. Tentative, incorrect MAGIC IDs were resolved against official descriptions before the selection seal; those metadata probes supplied no experiment rows. No dataset was replaced after model outcomes.

| Dataset | OpenML ID | Predictor columns | Capped training | Held-out test | 5% swapped rows |
|---|---:|---:|---:|---:|---:|
| mushroom | 24 | 22 | 6,499 | 1,625 | 75 |
| mozilla4 | 1046 | 5 | 12,436 | 2,000 | 149 |
| musk | 1116 | 167 | 5,278 | 1,320 | 60 |
| MagicTelescope | 1120 | 10 | 15,216 | 2,000 | 184 |
| eeg-eye-state | 1471 | 14 | 11,984 | 2,000 | 143 |
| nomao | 1486 | 118 | 16,000 | 2,000 | 194 |

All three seeds share one fixed stratified 80/20 split with seed 2027 and class-preserving train/test caps. The majority training label maps to zero; the mapping never uses held-out performance. Each seed selects 512 calibration rows and fits the existing calibration encoder only on those rows. All 18 conditions meet the prespecified structural requirements: four shards of at least 512 rows, a pure-class-zero first shard, and exactly one mixed-class shard. The enriched class-aware initializer has 486 class-zero and 26 class-one slots in every condition.

Officially declared ignored or row-ID columns are dropped. Musk drops ID and conformation_name; molecule_name remains a predictor under the official metadata. Its random row split can share molecular identities across train and test. EEG rows come from a temporal recording. These experiments test the fixed row-level protocol and do not establish generalization to unseen entities or future recording periods.

Five-percent enrichment exchanges complete feature/label/source-ID records with later training shards, preserves all four shard sizes and the global record multiset, and excludes every original first-shard initializer row. Its preserved initializer is exactly unchanged. This is an offline diagnostic partition intervention, not an online policy for accessing future arrivals.

## Evidence and reproduction

The base directory is `results/review_revision/mechanism_confirmation/`.

- `selection_manifest.json`: sealed metadata selection, SHA256 `0bda931e75525c2fc486d0814ac68b86e82760107a2ff46fc66ea63db7161d40`.
- `metadata/`: official OpenML descriptions, feature roles, and qualities; only size/class/status metadata enters selection.
- `raw/`: downloaded official Parquet files and URL/hash/timestamp records.
- `splits/`: fixed train/test global source positions, labels, mappings, and dropped feature names.
- `calibration_state/`: plain JSON and numeric NPZ preprocessing states; no pickle reading.
- `prepared/`: 18 condition NPZ/JSON pairs, 37 numeric arrays each, exact round-trip checks, global source positions, original and counterfactual shards, selected initializer indices, and swapped donor indices.
- `prepared/completion.json`: SHA256 `3ffea86a0ce1bafa514ef6b65533ac23d1a0ff6fee117adfba31446ea3e69116`; all 18 conditions eligible and complete. No model predictions were computed during preparation.
- `preparation_protocol.json` and `preparation_sources/`: source hashes and snapshots sealed before fixture generation.

Run `CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=10 OPENBLAS_NUM_THREADS=10 MKL_NUM_THREADS=10 .venv/bin/python paper/revision_mechanism_2026_09_09/prepare_confirmation.py` from the project root. Existing sealed fixtures are verified before reuse; source/metadata changes fail their checks. The independent auditor separately checks preparation before scientific interpretation.
