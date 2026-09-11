# Repository scope

This repository contains experiment code, numerical results, protocols, tests and reproduction instructions. Manuscript PDFs, LaTeX sources, bibliographies, conference templates, presentation figures, archived drafts and document-build scripts are excluded.

| Location | Contents |
| --- | --- |
| Root Python modules | Model adapters, preprocessing, compilers, benchmark entry points and statistical analyses |
| `experiments/` | Campaign preparation, fitting, independent audits and scientific protocols |
| `results/review_revision/` | Numerical ledgers, dataset effects, timing records and historical execution reports |
| `scripts/` | Manifest verification and aggregate statistical reproduction |
| `tests/` | Existing CPU checks |
| `docs/` | Installation, experiment mapping and validation |

Campaign directories formerly located under `paper/` now live under `experiments/`, with the same directory names and depth. Runtime imports and source-path references use the new locations. Historical protocols and machine-readable execution records can retain original `paper/...` paths and source hashes; these describe the original experiment and are not assertions that those paths still exist in this release. `release_provenance.json` records the current path, original path and corresponding hashes.

The shared quality-input validator is `quality_result_validation.py`, extracted without changing its validation functions from the former table-generation utility. The teacher-control analyzer produces JSON/Markdown by default; its optional LaTeX exports require explicit output paths. The root/union serving analyzer produces numerical CSV/JSON summaries.

Pretrained weights, dataset caches, raw frames, saved context tensors and per-example prediction arrays are excluded. Obtain upstream data and models to run fresh experiments. Full original-artifact audits require those omitted artifacts and the original source identities; aggregate reproduction uses only this repository's included ledgers.
