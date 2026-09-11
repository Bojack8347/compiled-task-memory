"""Validate primary quality ledgers and format dataset labels for analysis."""
from __future__ import annotations

import hashlib

import io

import itertools

import json

import textwrap

from pathlib import Path

import numpy as np

import pandas as pd

from analyze_review_revision import DATASETS35, MATCHED_ARMS, STATIC_MODEL_ARMS, audit_grid

def read_primary(path, metadata_path):
    if 'smoke' in str(path).lower():
        raise ValueError('Smoke inputs cannot generate confirmatory tables')
    payload = path.read_bytes()
    metadata = json.loads(metadata_path.read_text())
    return pd.read_csv(io.BytesIO(payload)), metadata, {
        'path': str(path.resolve()), 'sha256': hashlib.sha256(payload).hexdigest(),
        'metadata': metadata,
    }

def validate_inputs(modern_path, matched_path):
    modern, mp, ms = read_primary(modern_path, modern_path.with_suffix('.metadata.json'))
    matched, cp, cs = read_primary(matched_path, matched_path.parent/'protocol.json')
    if (mp.get('version') != 'train_only_matched_pool_v1'
            or mp.get('preprocessing_version') != 'train_only_frames_v1'
            or set(mp.get('families', [])) != {'tabdpt', 'tabicl'}
            or mp.get('folds') != [0] or sorted(mp.get('seeds', [])) != [41, 42, 43]
            or mp.get('k') != 512 or mp.get('steps') != 100
            or mp.get('test_cap') != 2000
            or set(mp.get('datasets') or DATASETS35) != set(DATASETS35)
            or set(modern.protocol) != {mp['version']}):
        raise ValueError('Modern input does not match the clean primary protocol')
    if (cp.get('version') != 'tunetables_v1_same_checkpoint_factorial_v1'
            or cp.get('preprocessing_version') != 'train_only_frames_v1'
            or set(cp.get('datasets', [])) != set(DATASETS35)
            or sorted(cp.get('seeds', [])) != [41, 42, 43]
            or cp.get('fold') != 0 or cp.get('sizes') != [512]
            or cp.get('steps') != 100 or cp.get('max_train') != 16000
            or cp.get('test_cap') != 2000 or cp.get('validation_fraction') != .15
            or cp.get('evaluation_temperature') != .8 or not cp.get('include_released')):
        raise ValueError('Matched input does not match the seven-arm primary protocol')
    protocol_id = hashlib.sha256(json.dumps(cp, sort_keys=True).encode()).hexdigest()[:16]
    if set(matched.protocol_id) != {protocol_id}:
        raise ValueError('Matched input rows disagree with their protocol identity')
    modern_audit = audit_grid(modern, ['dataset', 'fold', 'seed', 'arm'],
                             itertools.product(DATASETS35, [0], [41, 42, 43], STATIC_MODEL_ARMS))
    matched = matched.copy()
    matched['_budget'] = np.where(matched.arm == 'full_context_cached', -1, matched.budget)
    expected = [(name, 0, seed, arm, budget)
                for name, seed in itertools.product(DATASETS35, [41, 42, 43])
                for arm, budget in [(a, 512) for a in MATCHED_ARMS] + [('full_context_cached', -1)]]
    matched_audit = audit_grid(matched, ['dataset', 'fold', 'seed', 'arm', '_budget'], expected)
    if not modern_audit['complete'] or not matched_audit['complete']:
        raise ValueError(f'Refusing incomplete or invalid primary grids: {modern_audit}; {matched_audit}')
    for frame in [modern, matched]:
        if not frame.test_auc.between(0, 1).all():
            raise ValueError('AUC outside [0,1]')
        for field in ['n_train', 'n_test']:
            if not (frame.groupby(['dataset', 'seed'])[field].nunique() == 1).all():
                raise ValueError(f'Inconsistent {field} across paired arms')
    if not (modern.k == 512).all():
        raise ValueError('Unexpected modern compact-budget metadata')
    full = matched[matched.arm == 'full_context_cached']
    if not (full.budget == full.n_train).all():
        raise ValueError('Matched full context must use the complete learning pool')
    return modern, matched, {'modern': {**ms, 'grid_audit': modern_audit},
                             'matched': {**cs, 'grid_audit': matched_audit}}

def tex_escape(value):
    replacements = {'&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#', '_': r'\_',
                    '{': r'\{', '}': r'\}'}
    return ''.join(replacements.get(c, c) for c in value)

def dataset_label(name):
    # Preserve complete names; underscores become spaces only for presentation.
    lines = textwrap.wrap(name.replace('_', ' '), width=29, break_long_words=True,
                          break_on_hyphens=False)
    return r'\shortstack[l]{' + r'\\'.join(tex_escape(x) for x in lines) + '}'
