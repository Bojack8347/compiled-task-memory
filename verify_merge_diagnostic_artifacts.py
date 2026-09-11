#!/usr/bin/env python3
"""Replay all four-leaf diagnostic artifacts in a fresh process.

Loads only exported memory, held-out test probes, condition manifests and the
shared frozen checkpoint. No training dataset loader is imported or called.
"""
import argparse
import hashlib
import itertools
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from deployment_memory_revision import DeploymentMemory
from latent_context_runtime import TabDPTLatentRuntime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--tolerance', type=float, default=1e-6)
    args = parser.parse_args()
    protocol = json.loads((args.directory / 'protocol.json').read_text())
    expected = {f'{d}--s{s}--{o}' for d, s, o in itertools.product(
        protocol['datasets'], protocol['seeds'], protocol['orders'])}
    paths = sorted(p for p in (args.directory / 'artifacts').glob('*.pkl')
                   if not p.name.endswith('.probe.pkl'))
    if {path.stem for path in paths} != expected or len(paths) != len(expected):
        raise ValueError('Missing, duplicate or unexpected artifact condition')
    runtime = TabDPTLatentRuntime()
    records = []
    for path in paths:
        manifest = json.loads((args.directory / 'conditions' / (path.stem + '.json')).read_text())
        if manifest['protocol_id'] != protocol['protocol_id']:
            raise ValueError('Mismatched artifact protocol')
        memory = DeploymentMemory.load(path, runtime.device)
        with path.with_suffix('.probe.pkl').open('rb') as f:
            probe = pickle.load(f)
        leaves = [memory.leaves[k] for k in sorted(memory.leaves)]
        four_leaves = (set(memory.leaves) == {f'batch-{i}' for i in range(4)}
                       and all(len(leaf.tokens) == 512 for leaf in leaves))
        fingerprints = {leaf.leaf_id: leaf.fingerprint() for leaf in leaves}
        fingerprints_match = fingerprints == {leaf['leaf_id']: leaf['leaf_fingerprint']
                                               for leaf in manifest['leaves']}
        union_tokens = torch.cat([leaf.tokens for leaf in leaves])
        union_labels = torch.cat([leaf.labels for leaf in leaves])
        root = memory.predict(probe['raw_test_frame'], runtime, 512).cpu().numpy()
        union = runtime.forward_tokens(union_tokens, union_labels,
            memory.encoder.encode(probe['raw_test_frame'], runtime), memory.n_classes).cpu().numpy()
        errors = {'root': float(np.max(np.abs(root-probe['root_log_probs']))),
                  'union': float(np.max(np.abs(union-probe['union_log_probs'])))}
        finite = bool(np.isfinite(root).all() and np.isfinite(union).all()
                      and np.isfinite(list(errors.values())).all())
        record = {'condition_key': path.stem, 'protocol_id': protocol['protocol_id'],
                  'artifact': str(path), 'artifact_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                  'errors': errors, 'max_logprob_error': max(errors.values()),
                  'four_complete_leaves': four_leaves, 'leaf_fingerprints_match': fingerprints_match,
                  'union_slots': len(union_tokens), 'fresh_process': True,
                  'loaded_training_dataset': False,
                  'passed': finite and four_leaves and fingerprints_match and max(errors.values()) <= args.tolerance}
        records.append(record)
        print(json.dumps(record), flush=True)
        del memory, leaves, probe, union_tokens, union_labels
        torch.cuda.empty_cache()
    output = args.directory / 'fresh_process_verification.jsonl'
    temporary = output.with_suffix('.jsonl.tmp')
    temporary.write_text(''.join(json.dumps(record)+'\n' for record in records))
    temporary.replace(output)
    return 0 if all(record['passed'] for record in records) else 1


if __name__ == '__main__':
    raise SystemExit(main())
