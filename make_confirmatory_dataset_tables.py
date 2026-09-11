#!/usr/bin/env python3
"""Render per-dataset tables from explicit, complete confirmatory CSV inputs."""
from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_review_revision import DATASETS35, MATCHED_ARMS, STATIC_MODEL_ARMS, audit_grid

ROOT = Path(__file__).resolve().parent
MODERN_ARMS = [f'{family}_{arm}' for family in ['tabdpt', 'tabicl']
               for arm in ['rows', 'ce', 'ce_kl', 'full']]
MATCHED_ORDER = ['selected_rows', 'feature_ce', 'feature_ce_kl', 'embedding_ce',
                 'embedding_ce_kl', 'full_context_cached',
                 'tunetables_released_recipe_nc_common_preprocessing']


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


def render_tables(frame, arms, protocol, rows_per_table):
    means = frame.groupby(['dataset', 'arm']).test_auc.mean().unstack('arm').loc[DATASETS35, arms]
    assert np.isfinite(means.to_numpy()).all()
    parts = [DATASETS35[i:i+rows_per_table] for i in range(0, len(DATASETS35), rows_per_table)]
    output = []
    for i, names in enumerate(parts, 1):
        if protocol == 'modern':
            caption = (r'Clean modern-backbone test AUC by dataset (part %d of %d). Each value averages '
                       r'seeds 41--43 on official fold~0; all arms receive the complete outer training pool. '
                       r'Rows, CE and CE+KL use $K=512$; full context uses all training rows. '
                       r'CE and CE+KL use 100 optimization steps.') % (i, len(parts))
            groups = r' & \multicolumn{4}{c}{TabDPT} & \multicolumn{4}{c}{TabICLv2} \\'
            headings = r'Dataset & Rows & CE & CE+KL & Full & Rows & CE & CE+KL & Full \\'
        else:
            caption = (r'Same-checkpoint TabPFN~v1 test AUC by dataset (part %d of %d). Each value averages '
                       r'seeds 41--43 on official fold~0. All seven arms share an 85\%% learning pool; '
                       r'compact arms use $K=512$ and full context uses the entire learning pool. '
                       r'F/E denote feature/embedding contexts. Released NC uses the adapted authors\textquotesingle{} '
                       r'optimization/stopping recipe and prompt-only serving, separately from the four-arm 100-step factorial.') % (i, len(parts))
            groups = None
            headings = r'Dataset & Rows & F: CE & F: CE+KL & E: CE & E: CE+KL & Full & Released NC \\'
        output += [r'\begin{table}[htbp]', r'\centering\scriptsize', r'\setlength{\tabcolsep}{3pt}',
                   r'\renewcommand{\arraystretch}{1.13}', r'\caption{'+caption+'}',
                   r'\label{tab:confirmatory-'+protocol+f'-{i}'+'}',
                   r'\begin{tabular}{@{}l'+'r'*len(arms)+r'@{}}', r'\toprule']
        if groups:
            output += [groups, r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}']
        output += [headings, r'\midrule']
        for name in names:
            output.append(' & '.join([dataset_label(name)] + [f'{means.loc[name, a]:.4f}' for a in arms]) + r' \\')
        if i == len(parts):
            output += [r'\midrule', ' & '.join([r'Mean (all 35 datasets)'] +
                        [f'{means[a].mean():.4f}' for a in arms]) + r' \\']
        output += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    return '\n'.join(output), means


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--modern', type=Path, default=ROOT/'results/review_revision/clean_models_raw.csv')
    p.add_argument('--matched', type=Path, required=True)
    p.add_argument('--output', type=Path, default=ROOT/'paper/confirmatory_per_dataset.tex')
    p.add_argument('--rows-per-table', type=int, default=18)
    args = p.parse_args()
    if not 1 <= args.rows_per_table <= 35:
        p.error('--rows-per-table must be between 1 and 35')
    modern, matched, provenance = validate_inputs(args.modern, args.matched)
    modern_text, modern_means = render_tables(modern, MODERN_ARMS, 'modern', args.rows_per_table)
    matched_text, matched_means = render_tables(matched, MATCHED_ORDER, 'matched', args.rows_per_table)
    heading = r'''% Generated by make_confirmatory_dataset_tables.py from complete primary CSVs.
\section{Per-dataset confirmatory results}
\label{app:confirmatory-per-dataset}
The following tables report separate within-protocol results for all 35 datasets.
The modern-backbone experiment fits preprocessing on the full outer training pool;
the matched-checkpoint experiment fits it on its 85\% learning pool. Test rows
never fit the transformations. The protocols use a 16,000-row outer training cap
and a 2,000-row test cap. Dataset names are shown in full, with underscores
replaced by spaces. The means at the end of each protocol weight datasets equally;
no result is pooled across the two protocols.
'''
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(heading+'\n'+modern_text+'\n'+matched_text)
    provenance.update(rows_per_table=args.rows_per_table,
                      modern_mean_auc={k:float(v) for k,v in modern_means.mean().items()},
                      matched_mean_auc={k:float(v) for k,v in matched_means.mean().items()})
    args.output.with_suffix('.provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    print(f'Generated {args.output}: 840 modern cells, 735 matched cells; {len(MODERN_ARMS)+len(MATCHED_ORDER)} arm means.')


if __name__ == '__main__':
    main()
