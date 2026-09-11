# Reproduction guide

## 1. Included numerical evidence

Follow the CPU instructions in the root README. `scripts/reproduce_headlines.py` reads the included condition-level score ledgers and reconstructs the reported headline contrasts. It averages paired seeds within datasets, weights datasets equally and uses the stated bootstrap/sign-test rules. The prospective tests remain unsuccessful; they are not replaced with tests of a different null hypothesis.

The primary sources are identified in [EXPERIMENTS.md](EXPERIMENTS.md). Files in historical or development records have their stated evidential status. A historical completion certificate is evidence about that original execution, not a new certificate for this release.

## 2. Environment and fresh training

Use Python 3.12. `requirements-analysis.txt` records the analysis versions; `requirements.txt` adds the modern model and plotting dependencies. `environment.json` records observed versions, including the separate TuneTables environment. The original GPU measurements used an NVIDIA GB10 with ten CPU threads. This package has been checked in the existing recorded environment, rather than installed from scratch on every supported platform.

Example of a **new**, short modern-backbone run, with output separate from the released results:

```bash
python -m pip install -r requirements.txt
mkdir -p reruns
python benchmark_clean_revision.py \
  --families tabdpt --datasets APSFailure --folds 0 --seeds 41 \
  --k 512 --steps 1 --output reruns/tabdpt_one_step.csv
```

This command downloads public dataset/model resources as required and needs CUDA. One step is an installation check, not a paper reproduction. For the original modern-quality grid, omit `--datasets`, use seeds `41 42 43`, set `--steps 100`, and include both `tabdpt tabicl` families. Tree references use `--families trees`. Consult each entry point's `--help` and the corresponding protocol before running the other studies; command-line options differ between harnesses.

The frozen predictor is shared, while preprocessing and task memories are task-specific. Class-sorted partitions change which examples are available to each batch's optimization; the paper does not claim that arbitrarily permuting the same inference context explains the results.

## 3. Matched TabPFN v1 / TuneTables

The matched experiments use TuneTables' bundled TabPFN v1 checkpoint, not a TabPFN v2 API. Obtain TuneTables 0.2 and its released checkpoint from [the upstream project](https://github.com/penfever/TuneTables), respecting its license. The executed environment used compatibility patches in `tunetables_torch_compat.patch`; those change import/loader compatibility, not the scientific recipe. Upstream dependency constraints conflict with some modern packages, so use a separate environment and the recorded versions as the reference. We do not claim that a plain dependency-resolver install reproduces this adapted environment.

The release replaces temporary machine paths with these configurable locations:

- `TUNETABLES_PACKAGE`: directory containing the installed `tunetables` package, if automatic discovery is insufficient.
- `TUNETABLES_CHECKPOINT`: checkpoint file; default is `results/review_revision/assets/prior_diff_real_checkpoint_n_0_epoch_42.cpkt`.
- `TT_SCRATCH`: temporary output directory for the adapted released recipe; default `.cache/tunetables`.

The checkpoint SHA-256 is `3c9aadaeddbf51462af8c0ee4b3ca3c697890f77e92318abbb0821b75261c392`. No checkpoint weights are bundled.

A fresh matched run can use:

```bash
python benchmark_matched_context_revision.py \
  --datasets APSFailure --seeds 41 --steps 1 --no-released \
  --checkpoint "$TUNETABLES_CHECKPOINT" --output-dir reruns/matched_smoke
```

The one-step run checks installation only. The scientific factorial uses 100 steps, three seeds and all 35 tasks; the released-recipe reference is a separate arm with its own stopping recipe.

## 4. Original artifact audits and regeneration

Full original audits verify checkpoint bytes, raw splits, calibration, initializers, teachers, saved contexts and per-example prediction arrays. These large binary artifacts and data caches are **not** part of this compact repository. The audit code and historical reports are included, but those audits cannot be rerun solely from aggregate ledgers.

For a fresh end-to-end experiment, obtain source data and model weights, run the preparation/fit stages named in the experiment map, and audit the newly generated artifacts under their new source/protocol identity. Some extension harnesses intentionally require the exact preceding campaign's artifacts and sealed hashes. Anonymizing machine paths, moving campaign code from `paper/` to `experiments/`, and making the TuneTables adapter portable changes source bytes; the release preserves the original hashes and does not silently disable those checks. Reproducing the complete historical byte-identity chain requires the original binary artifacts; the supported self-contained path here is aggregate statistical reproduction.

BF16 training may vary despite identical seeds. Fixed-artifact replay and independently recomputed statistics are separate from bitwise training repeatability. Regression uses its documented deterministic FP32 configuration.

See [SCOPE.md](SCOPE.md) for the repository layout and historical-path mapping.

## 5. Existing checks

The lightweight statistical tests can be run with:

```bash
python -m unittest discover -s tests -p test_dataset_statistics.py
python -m unittest discover -s tests -p test_review_revision_analysis.py
```

Other tests exercise model adapters or fixture-dependent protocols and may require the full environment or regenerated artifacts. Do not mix smoke outputs into the released scientific ledgers.
