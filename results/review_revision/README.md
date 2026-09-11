# Numerical evidence for the current paper

This directory contains the compact numerical-ledger export for the current three-contribution manuscript. Use the [experiment map](../../docs/EXPERIMENTS.md) and [reproduction guide](../../docs/REPRODUCING.md).

Primary protocols remain separate. Model/data binaries, cached raw frames, saved context tensors, and per-example prediction arrays are omitted. Protocol/completion hashes refer to the original execution; the release manifest separately authenticates the exported files. Anonymized path fields do not change metric values.

Run `python scripts/reproduce_headlines.py` from the repository root to reconstruct the headline statistics without GPU access or external downloads. The unsuccessful prospective and regression optimization outcomes remain included.
