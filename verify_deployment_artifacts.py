#!/usr/bin/env python3
"""Fresh-process artifact audit: no dataset loader or training rows are loaded.

Inputs are exported memories, held-out test probes with expected predictions,
and the shared frozen TabDPT checkpoint. Run after the benchmark finishes.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from deployment_memory_revision import DeploymentMemory
from latent_context_runtime import TabDPTLatentRuntime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    args = parser.parse_args()
    paths = sorted(p for p in args.directory.glob("*.pkl")
                   if not p.name.endswith(".probe.pkl"))
    if not paths:
        raise ValueError("No exported artifacts")
    runtime = TabDPTLatentRuntime()
    records = []
    for path in paths:
        memory = DeploymentMemory.load(path, runtime.device)
        with path.with_suffix(".probe.pkl").open("rb") as f:
            probe = pickle.load(f)
        errors = {}
        for k, expected in probe["expected_log_probs"].items():
            actual = memory.predict(probe["raw_test_frame"], runtime, int(k)).cpu().numpy()
            errors[str(k)] = float(np.max(np.abs(actual-expected)))
        record = {"artifact": str(path), "max_logprob_error": max(errors.values()),
                  "prefix_errors": errors, "fresh_process": True,
                  "loaded_training_dataset": False,
                  "deleted_batch0_absent": "batch-0" not in memory.leaves,
                  "passed": max(errors.values()) <= args.tolerance}
        if not record["deleted_batch0_absent"]:
            record["passed"] = False
        records.append(record)
        print(json.dumps(record), flush=True)
        del memory, probe
        torch.cuda.empty_cache()
    output = args.directory.parent/"fresh_process_verification.jsonl"
    output.write_text("".join(json.dumps(r)+"\n" for r in records))
    return 0 if all(r["passed"] for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
