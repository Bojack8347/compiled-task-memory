#!/usr/bin/env python3
"""Generate manuscript tables only from completed, hash-bound audited summaries.

The optional one-seed composition summary is explicitly selected on the command
line. Partial grids and smoke results never enter paper tables. No model is
loaded, no metric is fitted, and original ledgers/analyses remain unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
PILOT=ROOT/'results/review_revision/learned_merge_pilot'
ENDPOINTS=(('iid','fourth_arrival'),('iid','after_removal'),
           ('classsorted','fourth_arrival'),('classsorted','after_removal'))
ENDPOINT_LABELS=('IID arrival','IID removal','Class-sorted arrival','Class-sorted removal')
PRIMARY_ARMS=('current_root_512','learned_root_512','historical_checkpoint_flat512',
              'selected_rows_512','joint_recompile_512','cached_full_context','concatenated_leaves')
VARIANT_ARMS=('A00','A01','A10','A11','selected_rows_512','joint_recompile_512','ordinary_union','mapped_union')
ARM_LABELS={'current_root_512':r'Current selection$_{512}$',
    'learned_root_512':r'Synthetic-selected merger$_{512}$',
    'historical_checkpoint_flat512':r'Historical merger$_{512}$ (exploratory)',
    'selected_rows_512':r'Selected rows$_{512}$','joint_recompile_512':r'Joint recompilation$_{512}$',
    'cached_full_context':'Cached full context','concatenated_leaves':'Leaf union (larger budget)',
    'ordinary_union':'Ordinary union (larger budget)','mapped_union':'Mapped union (larger budget)',
    'A00':'A00: ordinary / selection','A01':'A01: ordinary / learned',
    'A10':'A10: mapped / selection','A11':'A11: mapped / learned'}
DATASET_LABELS={'APSFailure':'APSFailure','Amazon_employee_access':'Amazon employee access',
    'Bank_Customer_Churn':'Bank customer churn','Diabetes130US':'Diabetes130US',
    'E-CommereShippingData':'E-commerce shipping','GiveMeSomeCredit':'GiveMeSomeCredit',
    'HR_Analytics_Job_Change_of_Data_Scientis':'HR job change','NATICUSdroid':'NATICUSdroid'}
VARIANT_CONTRASTS=(('merger_on_ordinary_A01_minus_A00',r'Merger on ordinary: $A01-A00$'),
    ('merger_on_mapped_A11_minus_A10',r'Merger on mapped: $A11-A10$'),
    ('leaf_at_current_A10_minus_A00',r'Leaf at selection: $A10-A00$'),
    ('leaf_at_learned_A11_minus_A01',r'Leaf at learned: $A11-A01$'),
    ('interaction_A11_minus_A10_minus_A01_plus_A00',r'Interaction: $A11-A10-A01+A00$'),
    ('net_A11_minus_A00',r'Net: $A11-A00$'))


def need(condition,message):
    if not condition:raise ValueError(message)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def absolute(path):
    path=Path(path)
    return path if path.is_absolute() else ROOT/path


def load_report(path,kind):
    path=Path(path).resolve();report=json.loads(path.read_text());directory=Path(report['input_directory']).resolve()
    need(report['status']=='complete' and report['smoke'] is False,'Paper tables require a complete nonsmoke summary')
    protocol=json.loads((directory/'protocol.json').read_text());pid=report['protocol_id']
    need(report['protocol']==protocol and protocol['protocol_id']==pid,'Summary/protocol identity differs')
    expected_rows,expected_conditions,expected_artifacts=(672,48,96) if kind=='primary' else (256,16,32)
    expected_seeds=[41,42,43] if kind=='primary' else [41]
    arms=PRIMARY_ARMS if kind=='primary' else VARIANT_ARMS
    need(protocol['seeds']==expected_seeds and set(protocol['datasets'])==set(DATASET_LABELS)
         and len(protocol['datasets'])==8 and tuple(protocol['arms'])==arms
         and protocol['orders']==['iid','classsorted'], 'Incorrect complete development stage')
    need(report['audit']['metric_cells']==expected_rows and report['audit']['conditions']==expected_conditions
         and report['audit']['fresh_artifacts']==expected_artifacts,'Audited grid size differs')
    need(report['audit']['experiment_protocol_sha256']==sha(directory/'protocol.json')
         and report['audit']['results_sha256']==sha(directory/'results.csv'),'Audited protocol/results changed')
    completion=json.loads((directory/'completion.json').read_text())
    need(completion['status']=='complete' and completion['protocol_id']==pid and completion['rows']==expected_rows
         and completion['conditions']==expected_conditions and completion['errors']==0
         and completion['results_sha256']==sha(directory/'results.csv'),'Experiment completion differs')
    fresh=json.loads((directory/'fresh_process_completion.json').read_text())
    need(fresh==report['audit']['fresh_verification'] and fresh['status']=='complete' and fresh['all_passed'] is True
         and fresh['verified_artifacts']==expected_artifacts and fresh['exact_condition_state_grid'] is True
         and fresh['protocol_id']==pid and fresh['results_sha256']==sha(directory/'results.csv'),
         'Mandatory fresh-process certificate is absent or stale')
    for key,name in [('checks_jsonl_sha256','fresh_process_verification.jsonl'),
                     ('verification_protocol_sha256','fresh_process_protocol.json'),
                     ('experiment_protocol_sha256','protocol.json')]:
        need(fresh[key]==sha(directory/name),'Fresh verification source changed: '+name)
    analyzer=ROOT/('analyze_learned_merge_revision.py' if kind=='primary' else 'analyze_composition_variant_revision.py')
    need(report['audit']['analyzer_sha256']==sha(analyzer),'Analyzed summary source changed')
    files=[path,directory/'protocol.json',directory/'results.csv',directory/'completion.json',
           directory/'fresh_process_completion.json',directory/'fresh_process_protocol.json',
           directory/'fresh_process_verification.jsonl',analyzer]
    # Separate statistical and probability audits must bind the same final
    # ledger. Their internal source maps are verified where supplied.
    for filename in ['independent_statistics_audit.json','independent_probability_audit.json']:
        audit_path=directory/filename
        need(audit_path.exists(),'Independent manuscript audit is pending: '+filename)
        independent=json.loads(audit_path.read_text())
        need(independent['passed'] is True and independent['protocol_id']==pid
             and independent.get('smoke',False) is False,'Independent audit failed or refers to another run')
        if filename=='independent_statistics_audit.json':
            need(independent['metric_rows']==expected_rows and independent['gates_independently_recomputed'] is True,
                 'Independent statistical audit has incomplete stage or gate scope')
            bound_paths={absolute(name).resolve() for name in independent['sources']}
            need(path in bound_paths and (directory/'results.csv').resolve() in bound_paths,
                 'Independent statistics certificate does not bind the selected summary and result ledger')
        else:
            need(independent['score_rows']==expected_rows and independent['probability_archives']==expected_conditions
                 and len(independent['probability_sha256'])==expected_conditions,
                 'Independent probability audit does not cover the complete grid')
        if 'sources' in independent:
            for name,expected in independent['sources'].items():
                need(sha(absolute(name))==expected,'Independent audit input changed: '+name)
        if 'results_csv_sha256' in independent:
            need(independent['results_csv_sha256']==sha(directory/'results.csv'),'Independent metric audit ledger is stale')
        if 'probability_sha256' in independent:
            for name,expected in independent['probability_sha256'].items():
                need(sha(absolute(name))==expected,'Independently audited probability archive changed: '+name)
        files.append(audit_path)
    means={(r['order'],r['state'],r['arm']):r for r in report['arm_means']}
    need(len(means)==4*len(arms) and set(means)=={(*endpoint,a) for endpoint in ENDPOINTS for a in arms},
         'Audited arm means do not form the complete endpoint grid')
    report['_means']=means
    source={'kind':kind,'summary':str(path),'input_directory':str(directory),'protocol_id':pid,
            'seeds':expected_seeds,'conditions':expected_conditions,'metric_rows':expected_rows,
            'source_sha256':{str(p):sha(p) for p in files}}
    return report,source


def number(value,decimals=2,signed=False):
    value=float(value);need(np.isfinite(value),'Cannot render a nonfinite table entry')
    while value and abs(value)<.5*10**(-decimals) and decimals<10:decimals+=1
    if value==0:value=0.
    return format(value,('+' if signed else '')+'.'+str(decimals)+'f')


def effect(result):
    keys=['mean_delta_points','ci95_low_points','ci95_high_points']
    need(result['datasets']==8 and all(result[k] is not None for k in keys),'Incomplete dataset interval')
    mean,low,high=[number(result[k],signed=True) for k in keys]
    return rf'${mean}\;[{low},{high}]$'


def table(caption,label,headers,rows,*,wide=False):
    lines=[r'\begin{table}[t]',r'\centering\small',r'\caption{'+caption+'}',r'\label{'+label+'}',
           r'\setlength{\tabcolsep}{4pt}']
    if wide:lines.append(r'\resizebox{\textwidth}{!}{%')
    lines += [r'\begin{tabular}{@{}l'+'r'*(len(headers)-1)+r'@{}}',r'\toprule',
              ' & '.join(headers)+r' \\',r'\midrule']
    for row in rows:
        need(len(row)==len(headers),'Table header/row length mismatch')
        lines.append(' & '.join(map(str,row))+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}']
    if wide:lines.append('}')
    lines += [r'\end{table}','']
    return '\n'.join(lines)


def primary_tables(report):
    means=report['_means'];comparisons=report['quality_comparisons']
    quality=[[ARM_LABELS[a]]+[number(means[(*e,a)]['auc'],4) for e in ENDPOINTS] for a in PRIMARY_ARMS]
    output=table(r'Learned-merger pilot: mean AUC across eight development datasets, averaging seeds 41--43 within each dataset. All matched arms use $K=512$. The union has 2048 slots at fourth arrival and 1536 after removing batch-0; full context retains all surviving rows. The historical merger is an exploratory comparator and was not selected by this pilot.',
        'tab:learned-pilot-arms',['Arm',*ENDPOINT_LABELS],quality,wide=True)
    effects=[[ARM_LABELS[a]]+[effect(comparisons[f'{o}/{s}/learned_minus_{a}']) for o,s in ENDPOINTS]
             for a in PRIMARY_ARMS if a!='learned_root_512']
    output+=table(r'Pilot paired differences: synthetic-selected merger minus each reference, in AUC points, with unadjusted 95\% dataset-bootstrap intervals (10,000 resamples; seed 2027). Each dataset first averages its three optimization seeds. Larger-budget and historical comparisons remain descriptive.',
        'tab:learned-pilot-effects',['Reference subtracted',*ENDPOINT_LABELS],effects,wide=True)
    return output


def variant_tables(report):
    means=report['_means'];contrasts=report['factorial_contrasts']
    quality=[[ARM_LABELS[a]]+[number(means[(*e,a)]['auc'],4) for e in ENDPOINTS] for a in VARIANT_ARMS]
    output=table(r'Anchored-leaf factorial diagnostic: mean AUC across the same eight development datasets, seed 41 only. A00/A01 use fresh ordinary leaves and A10/A11 use fresh mapped leaves; each pair shares the same leaf tensors. A00/A10 use stratified selection and A01/A11 use the frozen learned merger. Roots and matched references have $K=512$; unions use 2048/1536 slots. These fresh fits are separate from the three-seed pilot.',
        'tab:composition-variant-arms',['Arm',*ENDPOINT_LABELS],quality,wide=True)
    rows=[[label]+[effect(contrasts[f'{o}/{s}/{name}']) for o,s in ENDPOINTS] for name,label in VARIANT_CONTRASTS]
    for arm,label in [('joint_recompile_512',r'$A11-$ joint$_{512}$'),
                      ('selected_rows_512',r'$A11-$ selected rows$_{512}$'),
                      ('ordinary_union',r'$A11-$ ordinary union'),('mapped_union',r'$A11-$ mapped union')]:
        rows.append([label]+[effect(report['reference_contrasts'][f'{o}/{s}/A11_minus_{arm}']) for o,s in ENDPOINTS])
    output+=table(r'Composition factorial and reference effects in AUC points, with unadjusted 95\% dataset-bootstrap intervals (10,000 resamples; seed 2027). Only one optimization seed is observed. The compatibility-interaction screening endpoint is the class-sorted fourth arrival; the other interactions and larger-budget union comparisons are descriptive.',
        'tab:composition-variant-effects',['Contrast',*ENDPOINT_LABELS],rows,wide=True)
    return output


def per_dataset_table(primary,variant=None):
    prefix='classsorted/fourth_arrival/'
    p=primary['quality_comparisons']
    current=p[prefix+'learned_minus_current_root_512']['per_dataset_delta_points']
    joint=p[prefix+'learned_minus_joint_recompile_512']['per_dataset_delta_points']
    headers=['Dataset','Pilot: learned--current','Pilot: learned--joint']
    maps=[current,joint]
    if variant is not None:
        v=variant['factorial_contrasts']
        maps += [v[prefix+'net_A11_minus_A00']['per_dataset_delta_points'],
                 v[prefix+'interaction_A11_minus_A10_minus_A01_plus_A00']['per_dataset_delta_points']]
        headers += [r'Variant net $A11-A00$',r'Variant interaction']
    need(all(set(values)==set(DATASET_LABELS) for values in maps),'Per-dataset effect grid is incomplete')
    rows=[[label]+[number(values[dataset],signed=True) for values in maps] for dataset,label in DATASET_LABELS.items()]
    caption=(r'Class-sorted fourth-arrival effects for all eight development datasets, in AUC points. '
             r'Pilot columns average seeds 41--43.')
    if variant is not None:caption+=r' Variant columns use seed 41 only; no cross-protocol fit pairing is used.'
    return table(caption,'tab:learned-pilot-per-dataset',headers,rows,wide=True)


def timing_table(report,kind):
    means=report['_means'];variant=kind=='variant'
    base,learned=('A00','A11') if variant else ('current_root_512','learned_root_512')
    rows=[]
    for endpoint,label in zip(ENDPOINTS,ENDPOINT_LABELS):
        o,s=endpoint;b=means[(*endpoint,base)];l=means[(*endpoint,learned)];j=means[(*endpoint,'joint_recompile_512')]
        root_timer='rebuild_seconds' if s=='fourth_arrival' else 'removal_seconds'
        ratio=(report['root_timing_ratios'][f'{o}/{s}/A11'] if variant else report['timing_ratios'][f'{o}/{s}'])
        serving=lambda row:number(row['batch1_seconds']*1000)+' / '+number(row['batch1000_seconds']*1000)
        rows.append([label,serving(b),serving(l),
            number(b[root_timer]*1000)+' / '+number(l[root_timer]*1000),number(j['joint_compile_seconds']),
            number(ratio['median_paired_ratio']*100,3)])
    name='Composition variant' if variant else 'Learned-merger pilot'
    roles='A00 / A11' if variant else 'current / learned'
    caption=(name+r': warm raw-query serving and complete root work. Serving entries are mean milliseconds for batches 1 / 1000; root-work entries are mean milliseconds for '+roles+
        r'. Arrival uses rebuild and removal uses delete-through-ready. Joint cost is mean complete fresh compilation seconds. The last column is the median of paired '+
        ('A11' if variant else 'learned')+r'-root-work / joint-cost ratios, in percent, computed before aggregation. Root work excludes leaf fitting.')
    return table(caption,'tab:'+('composition-variant' if variant else 'learned-pilot')+'-timing',
        ['Endpoint',('A00' if variant else 'Current')+' query ms',('A11' if variant else 'Learned')+' query ms',
         'Root work ms','Joint fit s',r'Median ratio (\%)'],rows,wide=True)


def memory_table(report,kind):
    variant=kind=='variant';means=report['_means']
    arms=('A00','A10','A11','joint_recompile_512','ordinary_union','mapped_union') if variant else PRIMARY_ARMS
    # Each cell carries both quantities; actual resident checkpoint copies are
    # never silently amortized over the dataset or a collection of task objects.
    rows=[]
    for arm in arms:
        row=[ARM_LABELS[arm]]
        for endpoint in ENDPOINTS:
            values=means[(*endpoint,arm)]
            row.append(number(values['retained_task_bytes']/1e6)+' / '+number(values['task_plus_resident_merger_bytes']/1e6))
        rows.append(row)
    caption=(('Composition variant' if variant else 'Learned-merger pilot')+
        r': mean retained state in decimal MB ($10^6$ bytes). Each cell is logical task state / task plus its resident serving-merger copy. The shared prediction backbone is excluded. Raw rows, encoded context and preprocessing follow the declared per-arm state accounting; leaf unions have larger serving budgets.')
    if variant:
        shared=means[('iid','fourth_arrival','A10')]['leaf_compile_shared_merger_bytes']/1e6
        caption+=r' Mapped compilation additionally requires '+number(shared)+r' MB of shared compiler tensors; A10 and mapped-union serving discard that compiler.'
    return table(caption,'tab:'+('composition-variant' if variant else 'learned-pilot')+'-memory',
        ['Arm',*ENDPOINT_LABELS],rows,wide=True)


def variant_compile_table(report):
    means=report['_means'];rows=[]
    for endpoint,label in zip(ENDPOINTS,ENDPOINT_LABELS):
        o,s=endpoint;ordinary=means[(*endpoint,'A00')];mapped=means[(*endpoint,'A11')]
        ratio=report['leaf_compilation_ratios'][f'{o}/{s}']
        rows.append([label,number(ordinary['ordinary_leaf_compile_seconds']),number(mapped['mapped_leaf_compile_seconds']),
            number(ratio['median_paired_ratio'],3),r'$['+number(ratio['ci95_low_ratio'],3)+','+number(ratio['ci95_high_ratio'],3)+']$'])
    return table(r'Complete local compilation cost for the variant: means of all four historical ordinary or mapped leaf-fit times (seconds), and median paired mapped/ordinary ratio with its 95\% dataset-bootstrap interval. Both states report the same original four-leaf cost; removal does not recompile survivors. Timers include encoding, own-shard teacher inference, optimization and final mapped-context materialization. Equal slot counts and steps do not imply equal training compute.',
        'tab:composition-variant-compile',['Endpoint','Ordinary s','Mapped s','Median ratio',r'95\% interval'],rows)


def render(primary,variant=None):
    output=primary_tables(primary)+timing_table(primary,'primary')+memory_table(primary,'primary')
    if variant is not None:
        output+=variant_tables(variant)+timing_table(variant,'variant')+variant_compile_table(variant)+memory_table(variant,'variant')
    output+=per_dataset_table(primary,variant)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary-summary',type=Path,default=PILOT/'evaluation/analysis/summary.json')
    parser.add_argument('--variant-summary',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'paper/learned_merge_tables.tex')
    parser.add_argument('--manifest',type=Path,default=PILOT/'learned_merge_tables_manifest.json')
    args=parser.parse_args()
    primary,source=load_report(args.primary_summary,'primary');sources=[source]
    variant=None
    if args.variant_summary is not None:
        variant,source=load_report(args.variant_summary,'variant');sources.append(source)
    header=['% Generated by generate_learned_pilot_tables.py; edit the generator, not these values.',
            '% Generator SHA256: '+sha(Path(__file__))]
    for source in sources:
        summary_path=Path(source['summary'])
        try:portable_summary=summary_path.relative_to(ROOT).as_posix()
        except ValueError:portable_summary=summary_path.name
        header += ['% '+source['kind']+' summary: '+portable_summary,
                   '% '+source['kind']+' summary SHA256: '+source['source_sha256'][source['summary']],
                   '% '+source['kind']+' protocol ID: '+source['protocol_id']]
    content='\n'.join(header)+'\n'+render(primary,variant)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    temp=args.output.with_suffix(args.output.suffix+'.tmp');temp.write_text(content);temp.replace(args.output)
    manifest={'status':'complete','generator':str(Path(__file__).resolve()),'generator_sha256':sha(Path(__file__)),
        'sources':sources,'composition_included':variant is not None,
        'composition_omission_reason':None if variant is not None else 'No completed audited composition summary was explicitly supplied.',
        'output':str(args.output.resolve()),'output_sha256':sha(args.output),
        'tables':content.count('\\begin{table}'),'memory_units':'decimal MB, 10^6 bytes',
        'averaging':'AUC, latencies, absolute costs and memory: dataset means (pilot seeds averaged first). Cost ratios: median of paired conditions.',
        'partial_or_smoke_values_included':False}
    args.manifest.parent.mkdir(parents=True,exist_ok=True)
    temp=args.manifest.with_suffix(args.manifest.suffix+'.tmp');temp.write_text(json.dumps(manifest,indent=2)+'\n');temp.replace(args.manifest)
    print(json.dumps({'status':'complete','output':str(args.output),'tables':manifest['tables'],
                      'composition_included':manifest['composition_included'],'manifest':str(args.manifest)},indent=2))


if __name__=='__main__':main()
