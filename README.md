# Compiled Task Memory

Anonymous review repository for **Compiled Task Memory: Local Support and Context Interactions in Frozen Tabular Foundation Models**.

- [Main paper](paper/main_paper.pdf): 32 pages total, including nine pages of scientific text, statements/references, essential Appendices A–C and dataset-level results in Appendices D–F.
- [Supplementary material](paper/supplementary.pdf): 11 pages of extended protocols, aggregate secondary workloads and numerical diagnostics in Sections S1–S3.
- [Reproduction guide](docs/REPRODUCING.md).
- [Experiment and result map](docs/EXPERIMENTS.md).
- [Archive and release scope](paper/experiment_archive/README.md).

The paper studies teacher guidance for compact contexts, optimization relative to the same unoptimized batch memories, and the effects of training-data coverage and combining memories. This is a controlled empirical study; context optimization, distillation and chunk concatenation are established techniques.

The released evidence retains the stronger-initializer controls, the regression result with no reliable additional optimization gain, both unsuccessful prospective consistency tests, and failed learned-composition development screens. Historical experiments with different preprocessing or timing boundaries are not primary evidence.

## Recompute the headline statistics

This path needs no GPU, model weights, dataset download, service account or private credentials. It uses the included numerical result ledgers.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python scripts/verify_release.py
python scripts/reproduce_headlines.py
```

The final command recomputes validation-based schedule selection, all 16 matched deployment endpoint contrasts, the 20-task binary support results, the six-task prospective sign/Holm decisions and the eight-task regression contrasts. It writes `reproduced/headlines.json` and checks agreement with the reported precision. Numerical ledger verification does not rerun GPU training or rescore omitted per-example predictions.

## Code and training

The repository includes the experiment entry points, model adapters, preprocessing, analysis code, scientific protocols and numerical result ledgers. [REPRODUCING.md](docs/REPRODUCING.md) distinguishes aggregate reproduction from fresh GPU runs and full original-artifact audits. The latter require regenerated data/model artifacts that are not bundled here.

Pretrained weights, downloaded dataset caches, raw training/test frames, learned context tensors, virtual environments, credentials and private development notes are excluded. Dataset loaders obtain public source data; models must be obtained from their original providers. Installation and use of those assets remain subject to their upstream terms.

## Build the documents

Install Tectonic, then run:

```bash
python scripts/build_documents.py
```

The builder uses canonical `paper/main.tex` to produce `paper/main_paper.pdf` (also saved as `paper/main.pdf`), compiles `paper/supplementary.tex`, refreshes cross-document references, and checks the nine-page scientific-text limit. Keep the two PDFs together for cross-document links. Main-paper appendices are A–F; detailed dataset results and cohort records are in D–F. Separate supplement sections, tables and figures use S-prefixed numbers.

## Release identity

This repository starts with one anonymous commit and contains no original Git history or remote. `release_manifest.json` verifies the distributed files. `release_provenance.json` records original and exported source/ledger hashes, including anonymity and portability edits. Historical protocol hashes are preserved as historical evidence, not rewritten to claim that modified files were the original executed sources.

No new general-purpose license is asserted for the authors' code in this review snapshot. Third-party notices and existing license statements are retained; see [THIRD_PARTY.md](docs/THIRD_PARTY.md).
