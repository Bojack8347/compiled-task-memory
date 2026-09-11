# Compiled Task Memory

Code and numerical evidence for **Compiled Task Memory: Local Support and Context Interactions in Frozen Tabular Foundation Models**.

- [Reproduction guide](docs/REPRODUCING.md)
- [Experiment and result map](docs/EXPERIMENTS.md)
- [Repository scope and layout](docs/SCOPE.md)
- [Validation](docs/VALIDATION.md)

## Recompute the headline statistics

This path needs no GPU, model weights, dataset download or service account. It uses the included numerical result ledgers.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python scripts/verify_release.py
python scripts/reproduce_headlines.py
```

The final command recomputes validation-based schedule selection, all 16 matched deployment endpoint contrasts, the 20-task binary support results, the six-task prospective sign/Holm decisions and the eight-task regression contrasts. It writes `reproduced/headlines.json` and checks agreement with the reported precision. It does not rerun GPU training or rescore omitted per-example predictions.

## Run experiments

Root-level modules provide the model adapters, preprocessing and benchmark entry points. `experiments/` contains campaign-specific preparation, fitting, audit code and protocols. `results/` contains numerical ledgers, and `tests/` contains CPU checks. See [REPRODUCING.md](docs/REPRODUCING.md) for installation, data/model requirements and fresh-run examples.

The released evidence retains the stronger-initializer controls, unsuccessful prospective consistency tests, regression result with no reliable additional optimization gain, and failed learned-composition screens. Experiments with different preprocessing or timing boundaries remain historical evidence.

## Release records

`release_manifest.json` verifies the current files. `release_provenance.json` maps them to original source/ledger hashes and records portability and layout changes. Historical execution hashes are retained as historical evidence. Commits use an anonymous author identity.

Third-party notices remain in [THIRD_PARTY.md](docs/THIRD_PARTY.md). No new general-purpose license is asserted for the authors' code in this review snapshot.
