#!/usr/bin/env python3
"""Audit the locked one-seed anchored-leaf factorial diagnostic, on CPU only.

Scientific summaries require the complete declared grid and a separate fresh
process export/reconstruction certificate. This module never fits or infers a
model. Existing pilot analyses and raw ledgers are not modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ARMS = ('A00','A01','A10','A11','selected_rows_512','joint_recompile_512',
        'ordinary_union','mapped_union')
STATES = ('fourth_arrival','after_removal')
N_BOOTSTRAP = 10000
BOOTSTRAP_SEED = 2027
MERGER_PRECISION = 'cuda_bfloat16_rebuild_cpu_full_precision_v1'
FACTORIAL = {
    'merger_on_ordinary_A01_minus_A00': {'A01':1,'A00':-1},
    'merger_on_mapped_A11_minus_A10': {'A11':1,'A10':-1},
    'leaf_at_current_A10_minus_A00': {'A10':1,'A00':-1},
    'leaf_at_learned_A11_minus_A01': {'A11':1,'A01':-1},
    'interaction_A11_minus_A10_minus_A01_plus_A00': {'A11':1,'A10':-1,'A01':-1,'A00':1},
    'net_A11_minus_A00': {'A11':1,'A00':-1},
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def need(condition, message):
    if not condition:
        raise ValueError(message)


def absolute(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT/path


def atomic_json(value, path):
    path = Path(path)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temp.replace(path)


def summarize_contrast(values, names):
    values = np.asarray(values,dtype=float)
    need(values.shape == (len(names),) and len(names)>0 and np.isfinite(values).all(),
         'Invalid dataset contrast vector')
    if len(names)>1:
        draws=np.random.default_rng(BOOTSTRAP_SEED).integers(0,len(names),(N_BOOTSTRAP,len(names)))
        low,high=map(float,np.quantile(values[draws].mean(1),[.025,.975])*100)
    else:
        low=high=None
    return {'mean_delta_points':float(values.mean()*100),'ci95_low_points':low,
            'ci95_high_points':high,'datasets':len(names),'wins':int((values>1e-12).sum()),
            'ties':int((np.abs(values)<=1e-12).sum()),'losses':int((values < -1e-12).sum()),
            'per_dataset_delta_points':dict(zip(names,map(float,values*100)))}


def summarize_ratio(ratio, names, seeds):
    index=pd.MultiIndex.from_product([names,seeds],names=['dataset','seed'])
    ratio=ratio.reindex(index)
    need(np.isfinite(ratio).all() and (ratio>0).all(), 'Missing or invalid paired timing ratio')
    matrix=ratio.to_numpy().reshape(len(names),len(seeds))
    if len(names)>1:
        draws=np.random.default_rng(BOOTSTRAP_SEED).integers(0,len(names),(N_BOOTSTRAP,len(names)))
        low,high=map(float,np.quantile(np.median(matrix[draws].reshape(N_BOOTSTRAP,-1),axis=1),[.025,.975]))
    else:
        low=high=None
    return {'median_paired_ratio':float(np.median(matrix)),'mean_paired_ratio':float(matrix.mean()),
            'ci95_low_ratio':low,'ci95_high_ratio':high,'max_paired_ratio':float(matrix.max()),
            'p95_paired_ratio':float(np.quantile(matrix,.95)),'datasets':len(names),
            'paired_conditions':matrix.size,
            'per_dataset_mean_ratio':dict(zip(names,map(float,matrix.mean(1)))),
            'bootstrap_unit':'dataset; retain all declared seed ratios before median'},ratio


def analyze(protocol,frame,audited):
    names=sorted(protocol['datasets']);seeds=sorted(protocol['seeds'])
    dataset_means=frame.groupby(['dataset','order','state','arm'],as_index=False).mean(numeric_only=True)
    arm_means=dataset_means.groupby(['order','state','arm'],as_index=False).mean(numeric_only=True)
    effects={}; references={}; timings={}; compilation={}; serving={}; timing_rows=[];effect_rows=[]
    for order in sorted(protocol['orders']):
        for state in STATES:
            subset=frame[(frame.order==order)&(frame.state==state)]
            pivot=subset.pivot(index=['dataset','seed'],columns='arm',values='auc')
            per_dataset=pivot.groupby('dataset').mean().reindex(names)
            for label,coefficients in FACTORIAL.items():
                values=sum(coef*per_dataset[arm] for arm,coef in coefficients.items())
                effects[f'{order}/{state}/{label}']=summarize_contrast(values,names)
                effect_rows.extend({'dataset':d,'order':order,'state':state,'contrast':label,
                                   'delta_auc_points':float(value*100)} for d,value in values.items())
            for arm in ARMS:
                if arm=='A11':continue
                references[f'{order}/{state}/A11_minus_{arm}']=summarize_contrast(
                    per_dataset.A11-per_dataset[arm],names)
            joint=subset[subset.arm=='joint_recompile_512'].set_index(['dataset','seed'])
            timer='rebuild_seconds' if state=='fourth_arrival' else 'removal_seconds'
            for arm in ('A00','A01','A10','A11'):
                rows=subset[subset.arm==arm].set_index(['dataset','seed'])
                summary,ratios=summarize_ratio(rows[timer]/joint.joint_compile_seconds,names,seeds)
                summary.update(timer=timer,numerator_arm=arm,denominator='fresh complete joint compilation')
                timings[f'{order}/{state}/{arm}']=summary
                for (dataset,seed),value in ratios.items():
                    timing_rows.append({'dataset':dataset,'seed':seed,'order':order,'state':state,
                                        'arm':arm,'ratio_kind':'root_work_to_joint_compile','timer':timer,
                                        'ratio':float(value)})
            for numerator,denominator in [('A01','A00'),('A10','A00'),('A11','A00'),
                                           ('A11','joint_recompile_512'),('A11','selected_rows_512'),
                                           ('A11','ordinary_union'),('A11','mapped_union')]:
                nrows=subset[subset.arm==numerator].set_index(['dataset','seed'])
                drows=subset[subset.arm==denominator].set_index(['dataset','seed'])
                for latency in ('batch1_seconds','batch1000_seconds'):
                    summary,ratios=summarize_ratio(nrows[latency]/drows[latency],names,seeds)
                    summary.update(numerator_arm=numerator,denominator_arm=denominator,timer=latency,
                                   query_scope='warm raw-query serving, including encoding')
                    serving[f'{order}/{state}/{numerator}_over_{denominator}/{latency}']=summary
                    for (dataset,seed),value in ratios.items():
                        timing_rows.append({'dataset':dataset,'seed':seed,'order':order,'state':state,
                            'arm':numerator+'_over_'+denominator,'ratio_kind':'raw_query_serving',
                            'timer':latency,'ratio':float(value)})
            ordinary=subset[subset.arm=='A00'].set_index(['dataset','seed'])
            mapped=subset[subset.arm=='A11'].set_index(['dataset','seed'])
            # Both states retain the original cost of compiling all four leaves.
            # Removal does not refit surviving leaves; these are historical costs.
            summary,ratios=summarize_ratio(mapped.leaf_compile_seconds/ordinary.leaf_compile_seconds,names,seeds)
            summary.update(numerator_arm='mapped leaves',denominator='ordinary leaves',
                           timer='sum of all four complete historical leaf compilations')
            compilation[f'{order}/{state}']=summary
            for (dataset,seed),value in ratios.items():
                timing_rows.append({'dataset':dataset,'seed':seed,'order':order,'state':state,
                                    'arm':'mapped_over_ordinary','ratio_kind':'complete_leaf_compilation',
                                    'timer':'leaf_compile_seconds','ratio':float(value)})
    gates={'applicable':not protocol['smoke'],'mandatory_integrity_passed':True,
           'nonzero_blend':protocol['beta']>0,
           'trained_checkpoint':protocol['selection_record']['step']>0}
    if not protocol['smoke']:
        effect=lambda o,t,name:effects[f'{o}/{t}/{name}']
        net=lambda o,t:effect(o,t,'net_A11_minus_A00')
        arrival=net('classsorted','fourth_arrival')
        gates.update(
            classsorted_arrival_net_mean_at_least_one_point=arrival['mean_delta_points']>=1.,
            classsorted_arrival_net_ci_lower_positive=arrival['ci95_low_points']>0.,
            classsorted_arrival_mean_interaction_positive=effect('classsorted','fourth_arrival',
                'interaction_A11_minus_A10_minus_A01_plus_A00')['mean_delta_points']>0.,
            iid_arrival_net_noninferiority=net('iid','fourth_arrival')['ci95_low_points']> -1.,
            iid_removal_net_noninferiority=net('iid','after_removal')['ci95_low_points']> -1.,
            classsorted_removal_net_mean_nonnegative=net('classsorted','after_removal')['mean_delta_points']>=0.)
        gates['timing_by_order_state']={f'{o}/{t}':timings[f'{o}/{t}/A11']['median_paired_ratio']<=.1
                                      for o in sorted(protocol['orders']) for t in STATES}
        gates['all_timing_medians_at_most_ten_percent']=all(gates['timing_by_order_state'].values())
        gates['screening_passed']=all(v for k,v in gates.items() if k not in ['applicable','timing_by_order_state'])
    else:
        gates.update(screening_passed=False,reason='A smoke run cannot advance the scientific diagnostic.')
    report={'status':'complete','protocol_id':protocol['protocol_id'],'smoke':protocol['smoke'],
            'protocol':protocol,'audit':audited,'screening':gates,'factorial_contrasts':effects,
            'reference_contrasts':references,'root_timing_ratios':timings,'leaf_compilation_ratios':compilation,
            'serving_latency_ratios':serving,
            'arm_means':arm_means.replace({np.nan:None}).to_dict(orient='records'),
            'bootstrap':{'unit':'dataset','resamples':N_BOOTSTRAP,'seed':BOOTSTRAP_SEED,
                         'interval':'95% percentile; unadjusted across declared contrasts',
                         'seeds':seeds,'datasets':len(names),'quality_seed_averaging':'within dataset'},
            'scope':'Eight previously inspected development tasks, one optimization seed. Dataset resampling does not establish optimization repeatability. Passing permits only the locked seeds42/43 extension, before any natural-group confirmation.',
            'timing_scope':'Root rebuild/removal includes complete root work through warm ready state and excludes leaf fitting. Complete ordinary and mapped four-leaf historical compilation is reported separately on both states; removal does not refit survivors. Matching slots and steps does not match training compute.',
            'memory_scope':'Logical task state and logical shared checkpoint are distinct from actual task-plus-resident-merger state; shared prediction backbone is excluded. Union contexts use a larger serving budget.'}
    return report,dataset_means,pd.DataFrame(timing_rows),pd.DataFrame(effect_rows)


SCREENING = {'classsorted_arrival_net_min_gain_points':1.,
    'classsorted_arrival_net_ci_lower_above':0.,
    'classsorted_arrival_interaction_mean_above':0.,
    'iid_net_ci_lower_margin_points':-1.,
    'classsorted_removal_net_min_gain_points':0.,
    'median_root_work_to_joint_compile_max_ratio':.1,
    'nonzero_blend_required':True,'positive_training_step_required':True}
DATASETS = ('APSFailure','Amazon_employee_access','Bank_Customer_Churn','Diabetes130US',
            'E-CommereShippingData','GiveMeSomeCredit',
            'HR_Analytics_Job_Change_of_Data_Scientis','NATICUSdroid')
PAIRED_FIELDS = ('encoded_pool_sha256','initial_tokens_sha256','initial_labels_sha256',
    'teacher_fold_output_sha256','first_context_sha256','initial_indices_sha256',
    'oof_half_sha256','minibatch_prefix_sha256')


def check_hash_mapping(mapping):
    need(isinstance(mapping,dict) and bool(mapping),'Empty source provenance')
    for filename,expected in mapping.items():
        need(sha(absolute(filename))==expected,'Frozen file changed: '+filename)


def validate_grid(protocol,frame,completion):
    need(protocol['version']=='paired_anchored_leaf_factorial_v1','Unexpected variant protocol version')
    need(tuple(protocol['arms'])==ARMS and tuple(protocol['states'])==STATES,'Variant arm/state scope changed')
    need(protocol['screening']==SCREENING,'Screening rules differ from the frozen protocol')
    need(protocol['merger_precision']==MERGER_PRECISION,'Variant precision differs from training')
    need(protocol['levels']==[128,256,512] and protocol['steps']==100 and protocol['lr']==.03
         and protocol['kl_weight']==1. and protocol['calibration_rows']==512
         and protocol['calibration_seed']==2027 and protocol['shards']==4 and protocol['test_cap']==2000,
         'Frozen local recipe changed')
    names=protocol['datasets'];seeds=protocol['seeds'];orders=protocol['orders']
    if protocol['smoke']:
        need(names==[DATASETS[0]] and seeds==[41] and orders==['iid'],'Unexpected smoke cohort')
    else:
        need(tuple(names)==DATASETS and seeds==[41] and orders==['iid','classsorted'],
             'Stage-one scope must be the exact locked eight datasets and seed41')
    conditions={(d,s,o) for d in names for s in seeds for o in orders}
    cells={(d,s,o,t,a) for d,s,o in conditions for t in STATES for a in ARMS}
    keys=['dataset','seed','order','state','arm']
    need(len(frame)==len(cells) and not frame.duplicated(keys).any()
         and set(frame[keys].itertuples(index=False,name=None))==cells,
         'Metric grid is missing, duplicated, or unexpected')
    need(set(frame.protocol_id)=={protocol['protocol_id']} and set(frame.fold)=={0},'Mixed protocol or fold')
    need(protocol['expected_conditions']==len(conditions) and protocol['expected_rows']==len(cells)
         and protocol['expected_exports']==len(conditions)*2 and protocol['expected_source_leaves']==len(conditions)*8,
         'Declared grid counts are inconsistent')
    need(completion['status']=='complete' and completion['complete'] is True and completion['errors']==0
         and completion['protocol_id']==protocol['protocol_id'] and completion['conditions']==len(conditions)
         and completion['rows']==len(cells),'Experiment completion/grid is not clean')
    nonnegative=['auc','accuracy','log_loss','retained_task_bytes','retained_raw_bytes',
        'serving_context_bytes','shared_merger_bytes','resident_merger_instance_bytes',
        'task_plus_resident_merger_bytes','leaf_compile_shared_merger_bytes']
    positive=['batch1_seconds','batch1000_seconds','ordinary_leaf_compile_seconds',
              'mapped_leaf_compile_seconds','n_classes','n_test','n_retained_rows','n_leaves','k']
    for field in nonnegative+positive:
        need(np.isfinite(frame[field]).all() and (frame[field]>=0).all(),'Invalid metric/accounting: '+field)
    for field in positive:
        need((frame[field]>0).all(),'Invalid positive value: '+field)
    need((frame.auc<=1).all() and (frame.accuracy<=1).all(),'Out-of-range performance metric')
    for field in ['n_classes','n_test','n_retained_rows','n_leaves','k','auc_classes_evaluable']:
        need(np.isfinite(frame[field]).all() and (frame[field]==frame[field].astype(int)).all(),
             'Noninteger size/class metadata: '+field)
    need(((frame.n_classes>=2)&(frame.n_classes<=10)).all()
         and ((frame.auc_classes_evaluable>=1)&(frame.auc_classes_evaluable<=frame.n_classes)).all(),
         'Invalid fixed/evaluable class vocabulary')
    need((frame.loc[frame.state=='fourth_arrival','n_leaves']==4).all()
         and (frame.loc[frame.state=='after_removal','n_leaves']==3).all(),'Survivor count changed')
    for arm in ARMS:
        rows=frame[frame.arm==arm]
        expected=rows.n_leaves*512 if arm.endswith('_union') else 512
        need((rows.k==expected).all(),'Serving context budget changed: '+arm)
    need(np.array_equal(frame.task_plus_resident_merger_bytes,
                        frame.retained_task_bytes+frame.resident_merger_instance_bytes),
         'Task-plus-resident-merger accounting does not add up')
    need(np.array_equal(frame.shared_merger_bytes,frame.resident_merger_instance_bytes),
         'Logical shared/resident task-instance merger accounting differs from declared one-copy scope')
    learned=frame.arm.isin(['A01','A11']);mapped=frame.arm.isin(['A10','A11','mapped_union'])
    need((frame.loc[learned,'shared_merger_bytes']>0).all()
         and (frame.loc[~learned,'shared_merger_bytes']==0).all(),
         'Serving merger state charged to incorrect arms')
    need((frame.loc[mapped,'leaf_compile_shared_merger_bytes']>0).all()
         and (frame.loc[~mapped,'leaf_compile_shared_merger_bytes']==0).all(),
         'Compilation-only shared merger state charged to incorrect leaf recipes')
    need((frame.loc[frame.arm.isin(['A00','A01','A10','A11','ordinary_union','mapped_union']),
                    'retained_raw_bytes']==0).all(),'Compressed serving arms retain raw target rows')
    for arm in ('A00','A01','A10','A11'):
        rows=frame[frame.arm==arm]
        need(np.isfinite(rows.rebuild_seconds).all() and (rows.rebuild_seconds>0).all(),'Invalid complete root timer')
        removed=rows[rows.state=='after_removal']
        need(np.isfinite(removed.removal_seconds).all() and (removed.removal_seconds>0).all(),
             'Invalid complete removal timer')
    joint=frame[frame.arm=='joint_recompile_512']
    need(np.isfinite(joint.joint_compile_seconds).all() and (joint.joint_compile_seconds>0).all(),
         'Invalid fresh joint compilation timer')
    return conditions


def audit_timer(timing,value,repeats,label):
    samples=np.asarray(timing['samples_seconds'],dtype=float)
    need(samples.shape==(repeats,) and np.isfinite(samples).all() and (samples>0).all(),
         'Invalid timer samples: '+label)
    median=float(np.median(samples))
    need(abs(median-timing['median_seconds'])<=1e-12 and abs(median-value)<=1e-12,
         'Timer samples/median/CSV disagree: '+label)


def audit_fit_records(record,table,protocol):
    fits=record['fit_records'];ids=[f'batch-{i}' for i in range(4)]
    need(len(fits)==4 and [f['leaf_id'] for f in fits]==ids,'Incorrect paired leaf-fit grid')
    need(record['all_paired_inputs_exact'] is True and record['shared_weights_unchanged'] is True
         and record['source_leaves_unchanged'] is True,'Paired compilation integrity failed')
    need(record['source_leaf_fingerprints_before']==record['source_leaf_fingerprints_after']
         and record['shared_state_before']==record['shared_state_after'],'Leaf/shared-state fingerprints changed')
    for family in ('ordinary','mapped'):
        need(set(record['source_leaf_fingerprints_before'][family])==set(ids),'Leaf fingerprint grid differs')
    totals={'ordinary':0.,'mapped':0.}
    for i,fit in enumerate(fits):
        need(fit['compile_seed']==record['seed']*10000+i and fit['n_rows']>=2,'Local compile seed/row scope differs')
        need(sum(fit['class_counts'].values())==fit['n_rows'],'Shard class counts differ from rows')
        paired=fit['paired_audit']
        need(paired['all_paired_inputs_exact'] is True and tuple(paired['matched_fields'])==PAIRED_FIELDS,
             'Paired local-input audit missing or incomplete')
        for field in PAIRED_FIELDS:
            need(paired['ordinary'][field]==paired['mapped'][field],'Actual paired local input differs: '+field)
        for family in ('ordinary','mapped'):
            audit=paired[family];stats=fit[family+'_compile']
            need(audit['actual_local_inputs_match_plan'] is True and audit['initial_context_exact'] is True,
                 'Actual teacher/minibatch/initialization plan differs')
            need(set(audit['gradient_checks'])=={'context','variables'},'Incomplete gradient diagnostic')
            for gradient in audit['gradient_checks'].values():
                need(gradient['count']==100 and gradient['all_finite'] is True
                     and 0<gradient['nonzero_count']<=100 and np.isfinite(gradient['norm_min'])
                     and np.isfinite(gradient['norm_max']) and 0<=gradient['norm_min']<=gradient['norm_max']
                     and gradient['norm_max']>0,'Invalid actual local gradient diagnostic')
            for timer in ('encoding_seconds','teacher_seconds','optimize_seconds','compile_seconds'):
                need(np.isfinite(stats[timer]) and stats[timer]>0,'Invalid complete leaf-fit timer')
            totals[family]+=stats['compile_seconds']
        mapped=fit['mapped_compile']
        need(mapped['composition_beta']==protocol['beta'] and mapped['initial_output_exact'] is True
             and mapped['compiler_forward_calls']==101 and mapped['shared_compiler_frozen'] is True
             and mapped['anchor_stored'] is False and mapped['ephemeral_anchor_bytes']>0
             and mapped['trainable_slot_values']==mapped['stored_slot_values'],
             'Mapped leaf violated frozen, initial-identity, materialization or storage contract')
    for family,total in totals.items():
        need(abs(total-record['leaf_compile_totals'][family])<=1e-9,'Leaf compile total differs from four fits')
        need(np.allclose(table[family+'_leaf_compile_seconds'],total,atol=1e-9,rtol=1e-12),
             'Historical four-leaf compile total differs across state/arm rows')
        arms=['A00','A01','ordinary_union'] if family=='ordinary' else ['A10','A11','mapped_union']
        need(np.allclose(table.loc[table.arm.isin(arms),'leaf_compile_seconds'],total,atol=1e-9,rtol=1e-12),
             'Arm leaf compilation total uses the wrong recipe')


def audit_probabilities(path,table):
    from sklearn.metrics import accuracy_score,log_loss,roc_auc_score
    maximum=0.
    with np.load(path,allow_pickle=False) as archive:
        need(set(archive.files)=={'y_test'}|{f'{s}__{a}' for s in STATES for a in ARMS},
             'Probability archive does not contain the exact state/arm grid')
        y=archive['y_test']
        need(y.ndim==1 and np.isfinite(y).all() and np.array_equal(y,y.astype(np.int64)),
             'Saved query labels are invalid')
        for row in table.itertuples(index=False):
            p=archive[f'{row.state}__{row.arm}']
            need(p.dtype==np.float32 and p.shape==(row.n_test,row.n_classes) and len(y)==row.n_test,
                 'Saved score probability dtype/shape differs from FP32 production convention')
            need(np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
                 and np.allclose(p.sum(1),1.,atol=1e-6,rtol=0), 'Invalid saved score probabilities')
            need(((y>=0)&(y<row.n_classes)).all(),'Query label outside fixed global vocabulary')
            aucs=[]
            for c in range(row.n_classes):
                binary=y==c
                if binary.any() and (~binary).any():aucs.append(roc_auc_score(binary,p[:,c]))
            need(len(aucs)==row.auc_classes_evaluable and len(aucs)>0,'AUC evaluable-class scope differs')
            replay={'auc':float(np.mean(aucs)),'accuracy':float(accuracy_score(y,p.argmax(1))),
                    'log_loss':float(log_loss(y,p,labels=np.arange(row.n_classes)))}
            error=max(abs(value-getattr(row,field)) for field,value in replay.items())
            maximum=max(maximum,error)
            need(error<=1e-12,'Saved probability metric replay differs from result ledger')
    return maximum


def audit(directory):
    protocol_path=directory/'protocol.json';result_path=directory/'results.csv';completion_path=directory/'completion.json'
    need(all(p.exists() for p in (protocol_path,result_path,completion_path)),'Variant outputs are incomplete')
    protocol=json.loads(protocol_path.read_text());completion=json.loads(completion_path.read_text())
    pid=protocol['protocol_id'];body={k:v for k,v in protocol.items() if k!='protocol_id'}
    need(hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()[:16]==pid,
         'Protocol ID differs from complete frozen metadata')
    need(completion['results_sha256']==sha(result_path),'Result ledger changed after completion')
    frame=pd.read_csv(result_path);conditions=validate_grid(protocol,frame,completion)
    check_hash_mapping(protocol['source_sha256'])
    need('learned_deployment_memory_bf16_revision.py' in protocol['source_sha256']
         and 'compile_composition_leaf_revision.py' in protocol['source_sha256'],
         'Frozen composition or BF16 runtime source is absent')
    for path_field,hash_field in [('checkpoint','checkpoint_sha256'),('selection','selection_sha256'),
                                 ('locked_protocol_path','locked_protocol_sha256'),
                                 ('checkpoint_manifest_path','checkpoint_manifest_sha256')]:
        need(sha(absolute(protocol[path_field]))==protocol[hash_field],'Changed source binding: '+path_field)
    need(absolute(protocol['locked_protocol_path']).read_text()==protocol['locked_protocol_text'],
         'Locked protocol text differs from its frozen contents')
    selection=json.loads(absolute(protocol['selection']).read_text())
    need(selection==protocol['selection_record'] and selection['checkpoint_sha256']==protocol['checkpoint_sha256']
         and selection['beta']==protocol['beta'] and selection['step']>0 and selection['identity_selected'] is False,
         'Synthetic checkpoint selection identity differs')
    training_dir=absolute(protocol['selection']).parent
    training_protocol=json.loads((training_dir/'training_protocol.json').read_text())
    training_completion=json.loads((training_dir/'training_completion.json').read_text())
    need(sha(training_dir/'training_protocol.json')==protocol['training_protocol_sha256']
         and sha(training_dir/'training_completion.json')==protocol['training_completion_sha256'],
         'Synthetic training provenance changed')
    need(training_protocol['protocol_id']==selection['protocol_id'] and training_protocol['config']['smoke'] is False
         and training_completion['complete'] is True
         and training_completion['selected_checkpoint_sha256']==protocol['checkpoint_sha256'],
         'Synthetic training/selection completion differs')
    check_hash_mapping(training_protocol['source_sha256'])
    manifest=json.loads(absolute(protocol['checkpoint_manifest_path']).read_text())
    check_hash_mapping(manifest['library_sources'])
    backbone=[v for v in manifest['checkpoints'] if Path(v['workspace_path']).name=='tabdpt1_2.safetensors']
    need(len(backbone)==1 and backbone[0]['sha256']==protocol['backbone_sha256']
         and sha(absolute(backbone[0]['workspace_path']))==protocol['backbone_sha256'],
         'Frozen prediction backbone differs')
    source_directory=absolute(protocol['original_split_source_directory'])
    need(source_directory.resolve()==absolute(protocol['source_directory']).resolve(),'Original source directories differ')
    need(set(protocol['original_evidence_sha256'])=={'protocol.json','summary.json','fresh_process_verification.jsonl'},
         'Original evidence certificate scope is incomplete')
    for name,expected in protocol['original_evidence_sha256'].items():
        need(sha(source_directory/name)==expected,'Original complete evidence changed: '+name)
    original_protocol=json.loads((source_directory/'protocol.json').read_text())
    original_summary=json.loads((source_directory/'summary.json').read_text())
    original_checks=[json.loads(line) for line in (source_directory/'fresh_process_verification.jsonl').read_text().splitlines() if line.strip()]
    original_keys={f'{d}--s{s}--{o}' for d in DATASETS for s in [41,42,43] for o in ['iid','classsorted']}
    need(set(original_protocol['datasets'])==set(DATASETS) and len(original_protocol['datasets'])==8
         and original_protocol['seeds']==[41,42,43] and set(original_protocol['orders'])=={'iid','classsorted'}
         and original_protocol['smoke'] is False and original_summary['protocol_id']==original_protocol['protocol_id']
         and original_summary['protocol_complete'] is True and original_summary['fresh_process_verification_complete'] is True
         and original_summary['observed_conditions']==48 and original_summary['observed_rows']==240
         and len(original_checks)==48 and {r['condition_key'] for r in original_checks}==original_keys
         and all(r['passed'] is True and r['protocol_id']==original_protocol['protocol_id'] for r in original_checks),
         'Original source lacks its complete48-condition certificate')
    for name in ['protocol','expected_grid','run_manifest','runtime_manifest']:
        need(completion[name+'_sha256']==sha(directory/(name+'.json')),'Stale completion manifest binding: '+name)
    grid=json.loads((directory/'expected_grid.json').read_text())
    grid_cells={(r['condition_key'],r['state'],r['arm']) for r in grid['cells']}
    expected_grid={(f'{d}--s{s}--{o}',state,arm) for d,s,o in conditions for state in STATES for arm in ARMS}
    need(grid['protocol_id']==pid and len(grid['conditions'])==len(conditions)
         and set(grid['conditions'])=={f'{d}--s{s}--{o}' for d,s,o in conditions}
         and len(grid['cells'])==len(expected_grid) and grid_cells==expected_grid,'Expected-cell manifest differs')
    run=json.loads((directory/'run_manifest.json').read_text())
    runtime=json.loads((directory/'runtime_manifest.json').read_text())
    need(run['protocol_id']==pid and run['protocol_sha256']==sha(protocol_path)
         and run['expected_grid_sha256']==sha(directory/'expected_grid.json')
         and run['checkpoint_sha256']==protocol['checkpoint_sha256'] and run['source_sha256']==protocol['source_sha256']
         and run['expected_conditions']==len(conditions) and run['expected_rows']==len(frame)
         and run['stage']=='initial_seed41','Run manifest differs from locked initial stage')
    need(runtime['protocol_id']==pid and runtime['backbone_sha256']==protocol['backbone_sha256']
         and sha(absolute(runtime['backbone_path']))==protocol['backbone_sha256']
         and runtime['loader']=='TabDPTClassifier(model_weight_path=manifest.workspace_path)',
         'Loaded runtime identity differs from declared checkpoint')
    expected_keys={f'{d}--s{s}--{o}' for d,s,o in conditions}
    need(set(protocol['original_split_manifests'])==expected_keys,'Original split-manifest scope differs')
    keys=['dataset','seed','order','state','arm'];records={};checks={};max_score_error=0.;probability_paths=[]
    for d,s,o in sorted(conditions):
        key=f'{d}--s{s}--{o}';condition_path=directory/'conditions'/f'{key}.json'
        record=json.loads(condition_path.read_text())
        need(record['complete'] is True and record['protocol_id']==pid and record['condition_key']==key
             and (record['dataset'],record['seed'],record['order'])==(d,s,o),'Condition identity/completeness differs')
        recorded=pd.DataFrame(record['rows']).sort_values(keys).reset_index(drop=True)
        table=frame[(frame.dataset==d)&(frame.seed==s)&(frame.order==o)].sort_values(keys).reset_index(drop=True)
        need(set(recorded.columns)==set(table.columns) and len(recorded)==len(STATES)*len(ARMS),
             'Condition/result schema or cell count differs')
        for field in table.columns:
            a,b=recorded[field],table[field]
            if pd.api.types.is_numeric_dtype(b):
                need(np.allclose(pd.to_numeric(a,errors='coerce'),b,atol=1e-12,rtol=1e-12,equal_nan=True),
                     'Condition/result numeric disagreement: '+key+'/'+field)
            else:
                need(a.fillna('').astype(str).tolist()==b.fillna('').astype(str).tolist(),
                     'Condition/result text disagreement: '+key+'/'+field)
        audit_fit_records(record,table,protocol)
        need(record['shared_state_before']['backbone']==runtime['model_state_sha256'],
             'Condition actually used a different backbone state')
        original_path=source_directory/'conditions'/f'{key}.json'
        need(sha(original_path)==protocol['original_split_manifests'][key],'Original split source changed')
        original=json.loads(original_path.read_text())
        need(original['condition_complete'] is True and original['condition_key']==key
             and record['calibration_sha256']==original['rows'][0]['calibration_sha256'],
             'Fixed calibration/original split identity differs')
        original_leaves={r['leaf_id']:r for r in original['leaves']}
        for fit in record['fit_records']:
            need(fit['split_sha256']==original_leaves[fit['leaf_id']]['split_sha256'],
                 'Fresh paired leaf used a different original shard')
        for path_field,hash_field in [('source_artifact','source_sha256'),('probability_artifact','probability_sha256')]:
            need(sha(absolute(record[path_field]))==record[hash_field],'Changed condition artifact: '+path_field)
        probability_path=absolute(record['probability_artifact'])
        max_score_error=max(max_score_error,audit_probabilities(probability_path,table))
        probability_paths.append(str(probability_path))
        need(len(record['checks'])==2 and {c['state'] for c in record['checks']}==set(STATES),
             'Incomplete state export checks')
        for check in record['checks']:
            state=check['state'];expected_ids=['batch-0','batch-1','batch-2','batch-3'] if state=='fourth_arrival' else ['batch-1','batch-2','batch-3']
            need(check['expected_leaf_ids']==expected_ids,'Exported survivor IDs differ')
            for path_field,hash_field in [('artifact','artifact_sha256'),('probe','probe_sha256')]:
                need(sha(absolute(check[path_field]))==check[hash_field],'Changed exported artifact/probe')
            for flag in ['fresh_survivor_reconstruction_exact','prefix_slices_exact','removed_leaf_absent_from_lineage']:
                need(check[flag] is True,'Failed structural export invariant: '+flag)
            need(set(check['reload_errors'])=={'128','256','512'}
                 and all(np.isfinite(v) and 0<=v<=1e-6 for v in check['reload_errors'].values()),
                 'Same-process exported-prefix inference failed')
            for family in ('ordinary','mapped'):
                wanted={k:record['source_leaf_fingerprints_before'][family][k] for k in expected_ids}
                need(check['leaf_fingerprints'][family]==wanted,'Root does not use the same paired source leaves')
            state_rows=table[table.state==state].set_index('arm')
            need(set(check['root_rebuild_timings'])=={'A00','A01','A10','A11'},'Missing factorial root timings')
            need(set(check['removal_timings'])==({'A00','A01','A10','A11'} if state=='after_removal' else set()),
                 'Removal timer scope differs')
            for arm,timing in check['root_rebuild_timings'].items():
                audit_timer(timing,state_rows.loc[arm,'rebuild_seconds'],protocol['timing_repeats'],'rebuild/'+arm)
            for arm,timing in check['removal_timings'].items():
                audit_timer(timing,state_rows.loc[arm,'removal_seconds'],protocol['timing_repeats'],'removal/'+arm)
            need(abs(check['joint_compile']['compile_seconds']-state_rows.loc['joint_recompile_512','joint_compile_seconds'])<=1e-12,
                 'Joint complete compile timer differs')
            accounting=check['A11_state_accounting']
            need(accounting['retained_tensor_and_preprocessing_bytes']==state_rows.loc['A11','retained_task_bytes']
                 and accounting['shared_merger_tensor_bytes']==state_rows.loc['A11','shared_merger_bytes'],
                 'Exported learned-state accounting differs from result ledger')
            checks[(d,s,o,state)]=check
        records[(d,s,o)]=record
    fresh=audit_fresh(directory,protocol,conditions,records,checks)
    return protocol,frame,{'experiment_protocol_sha256':sha(protocol_path),'results_sha256':sha(result_path),
        'conditions':len(conditions),'metric_cells':len(frame),'fresh_artifacts':len(conditions)*2,
        'source_leaf_pairs':len(conditions)*4,'max_saved_probability_metric_error':max_score_error,
        'fresh_verification':fresh,'probability_artifacts':probability_paths,
        'analyzer_sha256':sha(Path(__file__))}


def interval(low,high,precision=3,signed=False):
    if low is None or high is None:return 'not estimated (one dataset)'
    spec=('+' if signed else '')+'.'+str(precision)+'f'
    return '['+format(low,spec)+', '+format(high,spec)+']'


def markdown(report):
    if report['status']!='complete':
        return '# Anchored-leaf composition audit\n\nNo scientific summary is released: '+report['reason']+'\n'
    outcome='PASS — extend only the same locked recipe to seeds 42/43' if report['screening']['screening_passed'] else 'DOES NOT PASS'
    lines=['# Anchored-leaf composition diagnostic','',
        f"Complete audit: {report['audit']['conditions']} paired conditions, {report['audit']['metric_cells']} metric cells, "
        f"{report['audit']['fresh_artifacts']} fresh-process export checks.",
        'This is a single-seed development diagnostic on eight previously inspected datasets. Dataset intervals do not establish optimization repeatability. No acceptance guarantee follows.','',
        '**Screening outcome: '+outcome+'**'+(' (smoke only)' if report['smoke'] else '')+'.','',
        'A00 = ordinary leaves/current selection; A01 = ordinary leaves/learned merger; A10 = anchored-map leaves/current selection; A11 = anchored-map leaves/learned merger.','',
        '| Order | State | Contrast | Mean AUC points |95% dataset interval | Positive / datasets |',
        '|---|---|---|---:|---|---:|']
    for key,value in report['factorial_contrasts'].items():
        o,s,label=key.split('/')
        lines.append(f"| {o} | {s} | {label} | {value['mean_delta_points']:+.3f} | {interval(value['ci95_low_points'],value['ci95_high_points'],signed=True)} | {value['wins']}/{value['datasets']} |")
    lines+=['','The interaction screen concerns the mean class-sorted fourth-arrival interaction only. All other interactions are descriptive; the positive-interaction screen is additional to the net-effect and cost screens.','',
        '| Order / state | Median paired A11 root-work / fresh joint cost |95% dataset interval | Maximum ratio |',
        '|---|---:|---|---:|']
    for key,value in report['root_timing_ratios'].items():
        if key.endswith('/A11'):
            lines.append(f"| {'/'.join(key.split('/')[:2])} | {value['median_paired_ratio']:.5f} | {interval(value['ci95_low_ratio'],value['ci95_high_ratio'],precision=5)} | {value['max_paired_ratio']:.5f} |")
    lines+=['','| Order / state | Median mapped / ordinary leaf compile cost |95% dataset interval | Maximum ratio |',
        '|---|---:|---|---:|']
    for key,value in report['leaf_compilation_ratios'].items():
        lines.append(f"| {key} | {value['median_paired_ratio']:.3f} | {interval(value['ci95_low_ratio'],value['ci95_high_ratio'])} | {value['max_paired_ratio']:.3f} |")
    lines+=['','Leaf costs are complete historical totals for all four fitted leaves, repeated on both states; removal does not recompile surviving leaves. Root rebuild/removal is measured through warm ready state and excludes local fitting. Equal 512-slot size and 100 optimization steps do not imply equal training compute.','',
        '| Order | State | Arm | Mean AUC | Batch1 ms | Batch1000 ms | Logical task MiB | Shared serving merger MiB | Task + resident merger MiB | Compile-only shared merger MiB |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in report['arm_means']:
        lines.append(f"| {row['order']} | {row['state']} | {row['arm']} | {row['auc']:.5f} | {row['batch1_seconds']*1e3:.3f} | {row['batch1000_seconds']*1e3:.3f} | {row['retained_task_bytes']/2**20:.3f} | {row['shared_merger_bytes']/2**20:.3f} | {row['task_plus_resident_merger_bytes']/2**20:.3f} | {row['leaf_compile_shared_merger_bytes']/2**20:.3f} |")
    lines+=['','The shared prediction backbone is excluded. Logical shared checkpoint size is distinct from one compiler copy resident in each learned-memory instance. A10 and mapped_union need the compiler during fitting but discard it from their serving state. Union contexts contain 2048 slots at arrival and 1536 after removal, and are unequal-budget diagnostics.','',
        '| Screening gate | Passed |','|---|---|']
    for key,value in report['screening'].items():
        if isinstance(value,bool):lines.append(f'| {key} | {value} |')
    lines+=['','Artifacts and analysis:','',
        f"- Locked protocol: [COMPOSITION_VARIANT_PROTOCOL.md]({report['protocol']['locked_protocol_path']})",
        f"- Frozen run metadata: [protocol.json]({report['input_directory']}/protocol.json)",
        f"- Original result ledger: [results.csv]({report['input_directory']}/results.csv)",
        f"- Paired local fits and complete timing samples: [conditions]({report['input_directory']}/conditions/)",
        f"- Ordinary/mapped serving leaves: [sources]({report['input_directory']}/sources/)",
        f"- Exported A11 states: [artifacts]({report['input_directory']}/artifacts/)",
        f"- Full FP32 scoring probabilities: [probabilities]({report['input_directory']}/probabilities/)",
        f"- Mandatory fresh-process checks: [fresh_process_verification.jsonl]({report['input_directory']}/fresh_process_verification.jsonl)",
        '- Complete machine report and comparison intervals: [summary.json](summary.json)',
        '- Per-dataset arm means and accounting: [per_dataset.csv](per_dataset.csv)',
        '- Per-dataset factorial contrasts: [per_dataset_contrasts.csv](per_dataset_contrasts.csv)',
        '- Every paired root, compile and serving ratio: [paired_timing_ratios.csv](paired_timing_ratios.csv)',
        f"- CPU-only analysis source: [analyze_composition_variant_revision.py]({ROOT/'analyze_composition_variant_revision.py'})",'']
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args();directory=args.input_dir.resolve();output=(args.output_dir or directory/'analysis').resolve()
    output.mkdir(parents=True,exist_ok=True)
    try:
        protocol,frame,audited=audit(directory)
        report,per_dataset,timing,effects=analyze(protocol,frame,audited)
        report['input_directory']=str(directory)
        per_dataset.to_csv(output/'per_dataset.csv',index=False)
        timing.to_csv(output/'paired_timing_ratios.csv',index=False)
        effects.to_csv(output/'per_dataset_contrasts.csv',index=False)
    except (ValueError,KeyError,FileNotFoundError,AssertionError,pd.errors.EmptyDataError) as exc:
        report={'status':'incomplete','reason':str(exc),'analyzer_sha256':sha(Path(__file__)),
                'input_directory':str(directory)}
    atomic_json(report,output/'summary.json')
    (output/'COMPOSITION_VARIANT_RESULTS.md').write_text(markdown(report))
    print(json.dumps({'status':report['status'],'output_directory':str(output),
        'screening':report.get('screening'),'reason':report.get('reason')},indent=2))
    return 0 if report['status']=='complete' else 2


def audit_fresh(directory,protocol,conditions,condition_records,state_checks):
    paths=[directory/'fresh_process_protocol.json',directory/'fresh_process_verification.jsonl',
           directory/'fresh_process_completion.json']
    need(all(p.exists() for p in paths),'Fresh-process composition verification is pending')
    fresh=json.loads(paths[0].read_text());completion=json.loads(paths[2].read_text())
    records=[json.loads(line) for line in paths[1].read_text().splitlines() if line.strip()]
    pid=protocol['protocol_id'];expected={(d,s,o,t) for d,s,o in conditions for t in STATES}
    need(fresh['version']=='anchored_composition_artifact_verification_v1'
         and fresh['protocol_id']==pid and fresh['experiment_protocol_id']==pid,
         'Fresh verifier refers to a different experiment/version')
    need(fresh['smoke']==protocol['smoke'] and fresh['datasets']==protocol['datasets']
         and fresh['seeds']==protocol['seeds'] and fresh['orders']==protocol['orders']
         and fresh['states']==list(STATES) and fresh['expected_conditions']==len(conditions)
         and fresh['expected_artifacts']==len(expected) and fresh['expected_source_leaves']==len(conditions)*8,
         'Fresh verifier declared a different cohort or state scope')
    need(fresh['prefixes']==[128,256,512] and fresh['tolerance']==1e-6
         and completion['tolerance']==1e-6,'Fresh verification prefix/tolerance changed')
    need(fresh['merger_precision']==MERGER_PRECISION and completion['merger_precision']==MERGER_PRECISION,
         'Fresh verification precision differs from the BF16 trained recipe')
    need(absolute(fresh['source_directory']).resolve()==absolute(protocol['source_directory']).resolve()
         and absolute(fresh['paired_source_directory']).resolve()==(directory/'sources').resolve(),
         'Fresh verifier used a different original or paired source directory')
    need(fresh['checkpoint_sha256']==protocol['checkpoint_sha256']
         and fresh['backbone_sha256']==protocol['backbone_sha256'],'Fresh shared checkpoint identities differ')
    for field,path in [('experiment_protocol_sha256',directory/'protocol.json'),
                       ('results_sha256',directory/'results.csv'),('expected_grid_sha256',directory/'expected_grid.json')]:
        need(fresh[field]==sha(path) and completion[field]==sha(path),'Stale fresh certification: '+field)
    need(completion['checks_jsonl_sha256']==sha(paths[1]) and completion['verification_protocol_sha256']==sha(paths[0]),
         'Fresh completion no longer matches its ledger/protocol')
    check_hash_mapping(fresh['source_sha256'])
    need('verify_composition_variant_revision.py' in fresh['source_sha256']
         and 'learned_deployment_memory_bf16_revision.py' in fresh['source_sha256'],
         'Fresh verifier/wrapper source is missing from certificate')
    need(completion['status']=='complete' and completion['protocol_id']==pid
         and completion['all_passed'] is True and completion['exact_condition_state_grid'] is True
         and completion['expected_conditions']==len(conditions) and completion['expected_artifacts']==len(expected)
         and completion['verified_artifacts']==len(expected) and completion['smoke']==protocol['smoke'],
         'Fresh verification is incomplete or failed')
    for item in (fresh,completion):
        need(item['loaded_training_dataset'] is False and item['heldout_probe_only'] is True,
             'Fresh verification accessed a target-task training dataset')
    keys=[(r['dataset'],r['seed'],r['order'],r['state']) for r in records]
    need(len(keys)==len(expected) and set(keys)==expected,'Fresh ledger contains missing/duplicate/unexpected states')
    for result in records:
        identity=(result['dataset'],result['seed'],result['order']);state=result['state']
        key=f'{identity[0]}--s{identity[1]}--{identity[2]}'
        record=condition_records[identity];check=state_checks[(*identity,state)]
        need(result['condition_key']==key and result['protocol_id']==pid
             and result['merger_precision']==MERGER_PRECISION and result['passed'] is True,
             'Fresh record identity, precision or pass flag differs')
        need(result['checkpoint_sha256']==protocol['checkpoint_sha256']
             and result['backbone_sha256']==protocol['backbone_sha256']
             and result['condition_manifest_sha256']==sha(directory/'conditions'/f'{key}.json'),
             'Fresh condition/shared-model identity differs')
        need(result['artifact_sha256']==check['artifact_sha256']
             and absolute(result['artifact']).resolve()==absolute(check['artifact']).resolve()
             and result['probe_sha256']==check['probe_sha256']
             and result['source_artifact_sha256']==record['source_sha256']
             and absolute(result['source_artifact']).resolve()==absolute(record['source_artifact']).resolve(),
             'Fresh artifact, held-out probe or paired source differs')
        need(result['expected_leaf_ids']==check['expected_leaf_ids']
             and result['surviving_leaf_ids']==check['expected_leaf_ids']
             and result['source_leaf_ids']==['batch-0','batch-1','batch-2','batch-3']
             and result['ordinary_source_leaf_fingerprints']==record['source_leaf_fingerprints_before']['ordinary']
             and result['mapped_source_leaf_fingerprints']==record['source_leaf_fingerprints_before']['mapped']
             and result['leaf_fingerprints']==check['leaf_fingerprints']['mapped'],
             'Fresh ordinary/mapped paired leaf identities differ')
        flags=['paired_source_labels_rows_seeds_exact','source_leaf_fingerprints_match',
            'calibration_encoder_identity_exact','serialized_root_exact','reverse_survivor_reconstruction_exact',
            'blend_zero_identity_exact','paired_source_leaves_unchanged','leaves_unchanged','merger_unchanged',
            'ephemeral_leaf_state_absent','fresh_process','heldout_probe_only']
        need(all(result[flag] is True for flag in flags),'A mandatory fresh structural invariant failed')
        need(result['loaded_training_dataset'] is False and result['heldout_probe_rows']>0,
             'Fresh probe scope is invalid')
        need(result['removal_check_applicable']==(state=='after_removal')
             and (state!='after_removal' or result['deleted_batch0_absent'] is True),
             'Fresh removal scope/absence check failed')
        errors=[]
        for field in ['prefix_errors','fresh_survivor_prefix_errors']:
            need(set(result[field])=={'128','256','512'},'Fresh prefix grid differs')
            errors.extend(result[field].values())
        need(all(np.isfinite(value) and 0<=value<=1e-6 for value in errors)
             and np.isfinite(result['max_logprob_error'])
             and abs(max(errors)-result['max_logprob_error'])<=1e-15,'Fresh per-prefix/max inference errors disagree')
    need(abs(max(r['max_logprob_error'] for r in records)-completion['max_logprob_error'])<=1e-15,
         'Fresh completion maximum does not match the complete ledger')
    return completion


if __name__=='__main__':raise SystemExit(main())
