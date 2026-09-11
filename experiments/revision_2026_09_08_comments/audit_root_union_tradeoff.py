#!/usr/bin/env python3
"""Independent CPU audit of saved paired timings, storage, quality, and provenance."""
import csv
import hashlib
import json
import math
import pickle
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'experiments/revision_2026_09_08_comments/root_union_serving'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def element_bytes(tensor):
    return tensor.numel() * tensor.element_size()

p = json.loads((OUT / 'protocol.json').read_text())
s = json.loads((OUT / 'summary.json').read_text())
assert len(p['conditions']) == 48
assert digest(ROOT / p['source_csv']) == p['source_csv_sha256']
for path, sha in p['source_hashes'].items():
    assert digest(ROOT / path) == sha, path
snapshots = json.loads((OUT / 'source_snapshot_manifest.json').read_text())
for record in snapshots:
    assert digest(ROOT / record['preserved']) == record['sha256']

with (ROOT / p['source_csv']).open() as f:
    original = {(r['dataset'], int(r['seed']), r['order'], r['arm']): float(r['auc'])
                for r in csv.DictReader(f)}
with (OUT / 'timing_raw.csv').open() as f:
    raw = list(csv.DictReader(f))
assert len(raw) == 960
calls = defaultdict(list)
for row in raw:
    key = (row['dataset'], int(row['seed']), row['order'], row['arm'], int(row['batch_size']))
    seconds = float(row['seconds'])
    assert math.isfinite(seconds) and seconds > 0
    calls[key].append((int(row['repeat']), seconds, row['raw_query_frame_sha256']))
assert len(calls) == 192
medians = {}
for key, values in calls.items():
    assert sorted(v[0] for v in values) == list(range(5))
    assert len({v[2] for v in values}) == 1
    medians[key] = st.median(v[1] for v in values)

storage = defaultdict(list)
quality = defaultdict(lambda: defaultdict(list))
deletions = defaultdict(list)
parity_errors = []
removal_errors = []
removal_calls = 0
for source in p['conditions']:
    key = source['condition_key']
    result = json.loads((OUT / 'conditions' / (key + '.json')).read_text())
    assert result['passed'] and result['fresh_process'] and not result['loaded_training_dataset']
    assert result['protocol_sha256'] == digest(OUT / 'protocol.json')
    assert result['surviving_leaf_fingerprints_equal']
    parity_errors += list(result['probe_errors'].values())
    removal_errors += list(result['removal_reconstruction_errors'].values())
    order = source['order']
    for prefix, arm in [('root', 'merged_root_512'), ('union', 'concatenated_leaves_2048')]:
        path = ROOT / source[prefix + '_artifact']
        assert digest(path) == source[prefix + '_artifact_sha256']
        assert path.stat().st_size == source[prefix + '_serialized_artifact_bytes']
        with path.open('rb') as f:
            payload = pickle.load(f)
        encoder = len(pickle.dumps(payload['encoder'], protocol=5))
        if prefix == 'root':
            tensors = [t for leaf in payload['leaves'] for t in [leaf.tokens, leaf.labels]]
            tensors += [payload['root_tokens'], payload['root_labels']]
            assert len(payload['leaves']) == 4 and len(payload['root_tokens']) == 512
        else:
            assert set(payload) == {'format', 'encoder', 'n_classes', 'tokens', 'labels', 'shards', 'provenance'}
            tensors = [payload['tokens'], payload['labels']]
            assert len(payload['tokens']) == 2048 and len(payload['shards']) == 4
            assert all(not hasattr(value, 'shape') for shard in payload['shards'] for value in shard.values())
        assert len({t.untyped_storage().data_ptr() for t in tensors}) == len(tensors)
        assert all(t.untyped_storage().nbytes() == element_bytes(t) for t in tensors)
        total = sum(element_bytes(t) for t in tensors) + encoder
        assert total == source[prefix + '_total_task_state_bytes']
        storage[order, arm, 'state'].append(total)
        storage[order, arm, 'file'].append(path.stat().st_size)
        original_auc = original[source['dataset'], source['seed'], order, arm]
        assert original_auc == source['auc'][arm]
        quality[order, arm][source['dataset']].append(original_auc)
        samples = result['deletion'][arm]['samples_seconds']
        assert len(samples) == 5 and all(math.isfinite(v) and v > 0 for v in samples)
        removal_calls += len(samples)
        assert st.median(samples) == result['deletion'][arm]['median_seconds']
        deletions[order, arm].append(st.median(samples))
    for size in [1, 1000]:
        hashes = []
        for arm in ['merged_root_512', 'concatenated_leaves_2048']:
            sample_key = (source['dataset'], source['seed'], order, arm, size)
            hashes.append(calls[sample_key][0][2])
        assert hashes[0] == hashes[1]

assert max(parity_errors) == 0 and max(removal_errors) == 0 and removal_calls == 480
recomputed = []
for published in s['rows']:
    order, arm = published['order'], published['arm']
    row = {'order': order, 'arm': arm,
           'mean_auc': st.mean(st.mean(v) for v in quality[order, arm].values()),
           'median_total_task_state_bytes': st.median(storage[order, arm, 'state']),
           'median_serialized_artifact_bytes': st.median(storage[order, arm, 'file']),
           'median_delete_seconds': st.median(deletions[order, arm])}
    for size in [1, 1000]:
        row['median_batch' + str(size) + '_seconds'] = st.median(value for key, value in medians.items()
            if key[2] == order and key[3] == arm and key[4] == size)
    for name, value in row.items():
        if isinstance(value, float):
            assert math.isclose(value, published[name], rel_tol=1e-14, abs_tol=1e-14), (name, value, published[name])
        else:
            assert value == published[name]
    recomputed.append(row)

report = {'passed': True, 'auditor_source_sha256': digest(Path(__file__)),
          'protocol_sha256': digest(OUT / 'protocol.json'),
          'n_conditions': 48, 'raw_query_calls': len(raw), 'removal_calls': removal_calls,
          'parity_checks': len(parity_errors), 'removal_reconstruction_checks': len(removal_errors),
          'max_probe_error': max(parity_errors), 'max_removal_reconstruction_error': max(removal_errors),
          'original_quality_csv_unchanged': True, 'all_96_artifact_hashes_and_serialized_sizes_match': True,
          'all_retained_arrays_unique_compact_storage': True, 'paired_raw_frame_hashes_match': True,
          'source_and_snapshot_hashes_match': True, 'rows': recomputed}
(OUT / 'independent_audit.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
