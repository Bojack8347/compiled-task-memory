# Validation

The cleanup removes manuscript and publishing material, relocates campaign code into `experiments/`, updates runtime paths and extracts the shared input validator. Numerical result ledgers are unchanged.

Validation passed:

- All headline statistics reproduce at the reported precision.
- All 29 existing CPU tests pass.
- All 1,098 numerical CSV/JSON result files are unchanged.
- All 104 Python files parse, and 13 relocated dependency paths resolve.
- Encoded-selection, mechanism and support entry points load successfully; relocated regression imports resolve.
- Shared quality-validation functions are unchanged after extraction.
- Reviewer documentation links resolve; no manuscript, figure, conference-template or document-archive files remain in the current tree.

The release manifest and anonymity checks are regenerated for this snapshot. No GPU experiments were rerun.

Historical protocol/completion reports retain their original status and source hashes. They are not new certificates for modified source bytes. See [REPRODUCING.md](REPRODUCING.md) for the difference between aggregate reproduction, fresh training and full original-artifact audits.
